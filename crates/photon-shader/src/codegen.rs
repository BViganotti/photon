//! Code generation from the typed shader AST to the Photon GPU ISA.
//!
//! Values live in vec4 registers. Scalars use lane `x`; vectors use their
//! leading lanes; matrices occupy one register per column. Expressions are
//! evaluated into temporaries from a 32-register pool. User functions are
//! inlined (recursion is rejected by the checker), with a return register and
//! an end label.
//!
//! The generated program has a single `end`, stores declared varyings, and
//! stores `gl_Position` or `gl_FragColor` as slot 0.

use std::collections::BTreeMap;

use photon_gpu::{Instr, Lit, Op, Program, Src, Stage, Swizzle, REG_COUNT};

const MASK_X: u8 = 0b0001;
const MASK_Y: u8 = 0b0010;
const MASK_XY: u8 = MASK_X | MASK_Y;
const MASK_XYZ: u8 = MASK_XY | 0b0100;
const MASK_ALL: u8 = 0b1111;

use crate::ast::{BinOp, Expr, ExprKind, Function, Stmt, StmtKind, Type, UnOp};
use crate::error::{SResult, ShaderError};
use crate::types::Analyzed;

/// Maximum generated instructions.
pub const MAX_INSTRUCTIONS: usize = 100_000;
/// Maximum inlining depth.
pub const MAX_INLINE_DEPTH: usize = 16;

/// Maps for a single stage: uniform slots, sampler units, varying slots and
/// attribute slots. The linker builds these after linking both stages.
#[derive(Clone, Debug, Default)]
pub struct StageLayout {
    /// Uniform name → vec4 slot.
    pub uniform_slots: BTreeMap<String, usize>,
    /// Sampler uniform name → texture unit.
    pub sampler_indices: BTreeMap<String, u16>,
    /// Varying name → input/output slot.
    pub varying_slots: BTreeMap<String, u16>,
    /// Attribute name → vertex fetch slot.
    pub attribute_slots: BTreeMap<String, u16>,
}

impl StageLayout {
    /// A local layout derived from one analyzed stage (used by tests and the
    /// reference interpreter).
    pub fn auto(analyzed: &Analyzed) -> Self {
        let mut layout = StageLayout::default();
        for uniform in &analyzed.uniforms {
            layout
                .uniform_slots
                .insert(uniform.name.clone(), uniform.slot);
        }
        for (index, name) in analyzed.samplers.iter().enumerate() {
            layout.sampler_indices.insert(name.clone(), index as u16);
        }
        for varying in &analyzed.varyings {
            // Slot 0 carries gl_Position in the vertex stage and gl_FragColor in
            // the fragment stage; varying data starts at slot 1.
            layout
                .varying_slots
                .insert(varying.name.clone(), varying.index as u16 + 1);
        }
        for attribute in &analyzed.attributes {
            layout
                .attribute_slots
                .insert(attribute.name.clone(), attribute.slot as u16);
        }
        layout
    }
}

/// Generate a GPU program for an analyzed stage.
pub fn generate(analyzed: &Analyzed, layout: &StageLayout) -> SResult<Program> {
    let mut gen = Gen {
        analyzed,
        layout,
        stage: analyzed.stage,
        instrs: Vec::new(),
        labels: Vec::new(),
        pending: Vec::new(),
        used: [false; REG_COUNT],
        scopes: Vec::new(),
        functions: &analyzed.ast.functions,
        return_label: None,
        return_regs: [0u8; 4],
        return_ty: Type::Void,
        loops: Vec::new(),
        main_end: 0,
        inline_depth: 0,
        output_reg: 0,
        varying_regs: Vec::new(),
        attribute_regs: Vec::new(),
        frag_coord_reg: None,
        const_depth: 0,
    };
    gen.compile_program()
}

#[derive(Clone, Copy)]
struct Binding {
    ty: Type,
    regs: [u8; 4],
    count: u8,
}

impl Binding {
    fn new(ty: Type, regs: [u8; 4], count: u8) -> Self {
        Self { ty, regs, count }
    }
}

struct Scope {
    vars: BTreeMap<String, Binding>,
    locals: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Val {
    regs: [u8; 4],
    count: u8,
    ty: Type,
    owned: bool,
}

impl Val {
    fn void() -> Self {
        Self {
            regs: [0; 4],
            count: 0,
            ty: Type::Void,
            owned: false,
        }
    }
}

struct LoopLabels {
    continue_label: usize,
    break_label: usize,
}

struct Gen<'a> {
    analyzed: &'a Analyzed,
    layout: &'a StageLayout,
    stage: Stage,
    instrs: Vec<Instr>,
    labels: Vec<Option<usize>>,
    pending: Vec<(usize, usize)>,
    used: [bool; REG_COUNT],
    scopes: Vec<Scope>,
    functions: &'a [Function],
    return_label: Option<usize>,
    return_regs: [u8; 4],
    return_ty: Type,
    loops: Vec<LoopLabels>,
    main_end: usize,
    inline_depth: usize,
    output_reg: u8,
    varying_regs: Vec<(String, Type, u8, u16)>,
    attribute_regs: Vec<(String, Type, u8, u16)>,
    frag_coord_reg: Option<u8>,
    const_depth: usize,
}

impl<'a> Gen<'a> {
    fn err(&self, span: crate::ast::Span, message: impl Into<String>) -> ShaderError {
        ShaderError::new(self.stage, span.line, span.col, message)
    }

    fn emit(&mut self, instr: Instr, span: crate::ast::Span) -> SResult<usize> {
        if self.instrs.len() >= MAX_INSTRUCTIONS {
            return Err(self.err(span, "generated shader is too large"));
        }
        self.instrs.push(instr);
        Ok(self.instrs.len() - 1)
    }

    fn new_label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }

    fn place(&mut self, label: usize) {
        self.labels[label] = Some(self.instrs.len());
    }

    fn jump(&mut self, op: Op, cond: Option<Src>, label: usize, span: crate::ast::Span) -> SResult<()> {
        let mut instr = Instr::new(op);
        if let Some(cond) = cond {
            instr = instr.a(cond);
        }
        let idx = self.emit(instr, span)?;
        self.pending.push((idx, label));
        Ok(())
    }

    fn alloc(&mut self) -> Option<u8> {
        for i in 0..REG_COUNT {
            if !self.used[i] {
                self.used[i] = true;
                return Some(i as u8);
            }
        }
        None
    }

    fn alloc_n(&mut self, n: usize) -> Option<[u8; 4]> {
        let mut regs = [0u8; 4];
        for slot in regs.iter_mut().take(n) {
            *slot = self.alloc()?;
        }
        Some(regs)
    }

    fn free(&mut self, reg: u8) {
        if (reg as usize) < REG_COUNT {
            self.used[reg as usize] = false;
        }
    }

    fn alloc_val(&mut self, ty: Type, span: crate::ast::Span) -> SResult<Val> {
        let count = val_count(ty);
        let regs = self
            .alloc_n(count)
            .ok_or_else(|| self.err(span, "out of GPU registers; simplify the shader"))?;
        Ok(Val {
            regs,
            count: count as u8,
            ty,
            owned: true,
        })
    }

    fn release(&mut self, val: Val) {
        if val.owned {
            for &reg in val.regs.iter().take(val.count as usize) {
                self.free(reg);
            }
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(Scope {
            vars: BTreeMap::new(),
            locals: Vec::new(),
        });
    }

    fn pop_scope(&mut self) {
        if let Some(scope) = self.scopes.pop() {
            for reg in scope.locals {
                self.free(reg);
            }
        }
    }

    fn declare(&mut self, name: &str, ty: Type, span: crate::ast::Span) -> SResult<Binding> {
        let count = val_count(ty);
        let regs = self
            .alloc_n(count)
            .ok_or_else(|| self.err(span, "out of GPU registers for local variables"))?;
        // Registers are recycled between scopes; zero them so every declared
        // local has deterministic contents even without an initializer.
        for &reg in regs.iter().take(count) {
            self.emit(
                Instr::new(Op::Ldi).dst(reg, MASK_ALL).lit(Lit::Imm(0.0)),
                span,
            )?;
        }
        let binding = Binding::new(ty, regs, count as u8);
        let scope = self.scopes.last_mut().expect("scope");
        scope.vars.insert(name.to_string(), binding);
        scope.locals.extend(regs.iter().take(count));
        Ok(binding)
    }

    fn lookup_local(&self, name: &str) -> Option<Binding> {
        for scope in self.scopes.iter().rev() {
            if let Some(binding) = scope.vars.get(name) {
                return Some(*binding);
            }
        }
        None
    }

    fn compile_program(&mut self) -> SResult<Program> {
        self.push_scope();
        self.main_end = self.new_label();

        // One register for gl_Position or gl_FragColor, initialized to zero so
        // partial swizzle writes are deterministic.
        self.output_reg = self
            .alloc()
            .ok_or_else(|| self.err(default_span(), "out of registers for shader output"))?;
        self.emit(
            Instr::new(Op::Ldi)
                .dst(self.output_reg, MASK_ALL)
                .lit(Lit::Imm(0.0)),
            default_span(),
        )?;

        // Load attributes (vertex) or varyings and gl_FragCoord (fragment).
        let attributes = self.analyzed.attributes.clone();
        for attribute in &attributes {
            let slot = *self
                .layout
                .attribute_slots
                .get(&attribute.name)
                .ok_or_else(|| {
                    self.err(
                        default_span(),
                        format!("no vertex slot assigned to attribute `{}`", attribute.name),
                    )
                })?;
            let reg = self.alloc().ok_or_else(|| {
                self.err(default_span(), "out of registers for vertex attributes")
            })?;
            self.emit(
                Instr::new(Op::LdIn).dst(reg, MASK_ALL).lit(Lit::Slot(slot)),
                default_span(),
            )?;
            self.attribute_regs.push((
                attribute.name.clone(),
                attribute.ty,
                reg,
                slot,
            ));
        }

        let varyings = self.analyzed.varyings.clone();
        if self.stage == Stage::Fragment {
            for varying in &varyings {
                let slot = *self
                    .layout
                    .varying_slots
                    .get(&varying.name)
                    .ok_or_else(|| {
                        self.err(
                            default_span(),
                            format!("no input slot assigned to varying `{}`", varying.name),
                        )
                    })?;
                let reg = self.alloc().ok_or_else(|| {
                    self.err(default_span(), "out of registers for varyings")
                })?;
                self.emit(
                    Instr::new(Op::LdIn).dst(reg, MASK_ALL).lit(Lit::Slot(slot)),
                    default_span(),
                )?;
                self.varying_regs
                    .push((varying.name.clone(), varying.ty, reg, slot));
            }
            let reg = self
                .alloc()
                .ok_or_else(|| self.err(default_span(), "out of registers for gl_FragCoord"))?;
            self.emit(
                Instr::new(Op::LdIn).dst(reg, MASK_ALL).lit(Lit::Slot(15)),
                default_span(),
            )?;
            self.frag_coord_reg = Some(reg);
        } else {
            // Vertex varyings are output registers, initialized to zero.
            for varying in &varyings {
                let slot = *self
                    .layout
                    .varying_slots
                    .get(&varying.name)
                    .ok_or_else(|| {
                        self.err(
                            default_span(),
                            format!("no output slot assigned to varying `{}`", varying.name),
                        )
                    })?;
                let reg = self.alloc().ok_or_else(|| {
                    self.err(default_span(), "out of registers for varyings")
                })?;
                self.emit(
                    Instr::new(Op::Ldi).dst(reg, MASK_ALL).lit(Lit::Imm(0.0)),
                    default_span(),
                )?;
                self.varying_regs
                    .push((varying.name.clone(), varying.ty, reg, slot));
            }
        }

        // Compile main.
        let main = self
            .functions
            .iter()
            .find(|f| f.name == "main")
            .cloned()
            .ok_or_else(|| self.err(default_span(), "missing main function"))?;
        self.return_label = Some(self.main_end);
        self.return_ty = Type::Void;
        self.compile_stmt(&main.body)?;

        self.place(self.main_end);
        if self.stage == Stage::Vertex {
            self.emit(
                Instr::new(Op::StOut)
                    .a(Src::reg(self.output_reg))
                    .lit(Lit::Slot(0)),
                default_span(),
            )?;
            for (_, _, reg, slot) in self.varying_regs.clone() {
                self.emit(
                    Instr::new(Op::StOut).a(Src::reg(reg)).lit(Lit::Slot(slot)),
                    default_span(),
                )?;
            }
        } else {
            self.emit(
                Instr::new(Op::StOut)
                    .a(Src::reg(self.output_reg))
                    .lit(Lit::Slot(0)),
                default_span(),
            )?;
        }
        self.emit(Instr::new(Op::End), default_span())?;

        // Patch branch targets.
        for (instr_index, label) in self.pending.clone() {
            let target = self.labels[label].ok_or_else(|| {
                self.err(default_span(), "internal: unplaced code label")
            })?;
            self.instrs[instr_index].lit = Lit::Target(target as u32);
        }
        self.pop_scope();

        let program = Program {
            stage: self.stage,
            name: if self.stage == Stage::Vertex {
                "vertex_main".to_string()
            } else {
                "fragment_main".to_string()
            },
            instructions: std::mem::take(&mut self.instrs),
            source: String::new(),
        };
        program
            .validate()
            .map_err(|e| self.err(default_span(), format!("invalid generated code: {e}")))?;
        Ok(program)
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> SResult<()> {
        match &stmt.kind {
            StmtKind::Empty => Ok(()),
            StmtKind::Decl { ty, name, init } => {
                let binding = self.declare(name, *ty, stmt.span)?;
                if let Some(init) = init {
                    let value = self.compile_expr(init)?;
                    let dst = Val {
                        regs: binding.regs,
                        count: binding.count,
                        ty: binding.ty,
                        owned: false,
                    };
                    self.copy_value(&dst, &value)?;
                    self.release(value);
                }
                Ok(())
            }
            StmtKind::Expr(expr) => {
                let value = self.compile_expr(expr)?;
                self.release(value);
                Ok(())
            }
            StmtKind::Block(body) => {
                self.push_scope();
                for stmt in body {
                    if let Err(e) = self.compile_stmt(stmt) {
                        self.pop_scope();
                        return Err(e);
                    }
                }
                self.pop_scope();
                Ok(())
            }
            StmtKind::If {
                cond,
                then,
                otherwise,
            } => {
                let c = self.compile_expr(cond)?;
                let else_label = self.new_label();
                let end_label = self.new_label();
                self.jump(Op::Jz, Some(Src::swz(c.regs[0], [0, 0, 0, 0])), else_label, cond.span)?;
                self.release(c);
                self.compile_stmt(then)?;
                self.jump(Op::Jmp, None, end_label, stmt.span)?;
                self.place(else_label);
                if let Some(otherwise) = otherwise {
                    self.compile_stmt(otherwise)?;
                }
                self.place(end_label);
                Ok(())
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                self.push_scope();
                if let Some(init) = init {
                    self.compile_stmt(init)?;
                }
                let cond_label = self.new_label();
                let step_label = self.new_label();
                let end_label = self.new_label();
                self.place(cond_label);
                if let Some(cond) = cond {
                    let c = self.compile_expr(cond)?;
                    self.jump(
                        Op::Jz,
                        Some(Src::swz(c.regs[0], [0, 0, 0, 0])),
                        end_label,
                        cond.span,
                    )?;
                    self.release(c);
                }
                self.loops.push(LoopLabels {
                    continue_label: step_label,
                    break_label: end_label,
                });
                let body_result = self.compile_stmt(body);
                self.loops.pop();
                body_result?;
                self.place(step_label);
                if let Some(step) = step {
                    let v = self.compile_expr(step)?;
                    self.release(v);
                }
                self.jump(Op::Jmp, None, cond_label, stmt.span)?;
                self.place(end_label);
                self.pop_scope();
                Ok(())
            }
            StmtKind::While { cond, body } => {
                let cond_label = self.new_label();
                let end_label = self.new_label();
                self.place(cond_label);
                let c = self.compile_expr(cond)?;
                self.jump(
                    Op::Jz,
                    Some(Src::swz(c.regs[0], [0, 0, 0, 0])),
                    end_label,
                    cond.span,
                )?;
                self.release(c);
                self.loops.push(LoopLabels {
                    continue_label: cond_label,
                    break_label: end_label,
                });
                let body_result = self.compile_stmt(body);
                self.loops.pop();
                body_result?;
                self.jump(Op::Jmp, None, cond_label, stmt.span)?;
                self.place(end_label);
                Ok(())
            }
            StmtKind::Return(value) => {
                if let Some(value) = value {
                    let v = self.compile_expr(value)?;
                    let dst = Val {
                        regs: self.return_regs,
                        count: val_count(self.return_ty) as u8,
                        ty: self.return_ty,
                        owned: false,
                    };
                    self.copy_value(&dst, &v)?;
                    self.release(v);
                }
                let label = self
                    .return_label
                    .ok_or_else(|| self.err(stmt.span, "return outside a function"))?;
                self.jump(Op::Jmp, None, label, stmt.span)?;
                Ok(())
            }
            StmtKind::Discard => {
                self.emit(Instr::new(Op::Discard), stmt.span)?;
                Ok(())
            }
            StmtKind::Break => {
                let label = self
                    .loops
                    .last()
                    .map(|l| l.break_label)
                    .ok_or_else(|| self.err(stmt.span, "break outside a loop"))?;
                self.jump(Op::Jmp, None, label, stmt.span)
            }
            StmtKind::Continue => {
                let label = self
                    .loops
                    .last()
                    .map(|l| l.continue_label)
                    .ok_or_else(|| self.err(stmt.span, "continue outside a loop"))?;
                self.jump(Op::Jmp, None, label, stmt.span)
            }
        }
    }

    fn compile_expr(&mut self, expr: &Expr) -> SResult<Val> {
        let ty = self.analyzed.type_of(expr);
        match &expr.kind {
            ExprKind::FloatLit(v) => {
                let val = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(val.regs[0], mask_for(ty))
                        .lit(Lit::Imm(*v)),
                    expr.span,
                )?;
                Ok(val)
            }
            ExprKind::IntLit(v) => {
                let val = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(val.regs[0], mask_for(ty))
                        .lit(Lit::Imm(*v as f32)),
                    expr.span,
                )?;
                Ok(val)
            }
            ExprKind::BoolLit(v) => {
                let val = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(val.regs[0], MASK_X)
                        .lit(Lit::Imm(if *v { 1.0 } else { 0.0 })),
                    expr.span,
                )?;
                Ok(val)
            }
            ExprKind::Ident(name) => self.compile_ident(name, expr),
            ExprKind::Field(base, field) => {
                let base_val = self.compile_expr(base)?;
                let lanes = field_lanes(field).ok_or_else(|| {
                    self.err(expr.span, format!("invalid swizzle `.{field}`"))
                })?;
                let result = self.alloc_val(ty, expr.span)?;
                let mut swizzle = [0u8; 4];
                for (i, lane) in lanes.iter().enumerate() {
                    swizzle[i] = *lane as u8;
                }
                self.emit(
                    Instr::new(Op::Mov)
                        .dst(result.regs[0], mask_for(ty))
                        .a(Src {
                            reg: base_val.regs[0],
                            swizzle: Swizzle(swizzle),
                            negate: false,
                            abs: false,
                        }),
                    expr.span,
                )?;
                self.release(base_val);
                Ok(result)
            }
            ExprKind::Index(base, index) => {
                let base_val = self.compile_expr(base)?;
                let idx = const_index(index).ok_or_else(|| {
                    self.err(index.span, "index must be a constant integer literal")
                })?;
                let result = self.alloc_val(ty, expr.span)?;
                match self.analyzed.type_of(base).matrix_size() {
                    Some(n) => {
                        if idx >= n {
                            return Err(self.err(index.span, "matrix column out of range"));
                        }
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[0], mask_for(ty))
                                .a(Src::reg(base_val.regs[idx])),
                            expr.span,
                        )?;
                    }
                    None => {
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[0], MASK_X)
                                .a(Src::swz(base_val.regs[0], [idx as u8; 4])),
                            expr.span,
                        )?;
                    }
                }
                self.release(base_val);
                Ok(result)
            }
            ExprKind::Unary(op, inner) => {
                let value = self.compile_expr(inner)?;
                let result = self.alloc_val(ty, expr.span)?;
                match op {
                    UnOp::Neg => {
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[0], mask_for(ty))
                                .a(Src::reg(value.regs[0]).neg()),
                            expr.span,
                        )?;
                    }
                    UnOp::Not => {
                        self.emit(
                            Instr::new(Op::Not)
                                .dst(result.regs[0], MASK_X)
                                .a(Src::reg(value.regs[0])),
                            expr.span,
                        )?;
                    }
                }
                self.release(value);
                Ok(result)
            }
            ExprKind::Binary(op, a, b) => self.compile_binary(*op, a, b, expr),
            ExprKind::Assign(lhs, rhs) => {
                let value = self.compile_expr(rhs)?;
                self.store_lvalue(lhs, &value)?;
                self.release(value);
                self.read_lvalue(lhs)
            }
            ExprKind::Ternary(cond, then, otherwise) => {
                let c = self.compile_expr(cond)?;
                let else_label = self.new_label();
                let end_label = self.new_label();
                self.jump(
                    Op::Jz,
                    Some(Src::swz(c.regs[0], [0, 0, 0, 0])),
                    else_label,
                    cond.span,
                )?;
                self.release(c);
                let result = self.alloc_val(ty, expr.span)?;
                let first = self.compile_expr(then)?;
                self.copy_value(&result, &first)?;
                self.release(first);
                self.jump(Op::Jmp, None, end_label, expr.span)?;
                self.place(else_label);
                let second = self.compile_expr(otherwise)?;
                self.copy_value(&result, &second)?;
                self.release(second);
                self.place(end_label);
                Ok(result)
            }
            ExprKind::Call(name, args) => self.compile_call(name, args, expr),
            ExprKind::Constructor(target, args) => self.compile_constructor(*target, args, expr),
        }
    }

    fn compile_ident(&mut self, name: &str, expr: &Expr) -> SResult<Val> {
        if let Some(binding) = self.lookup_local(name) {
            return Ok(Val {
                regs: binding.regs,
                count: binding.count,
                ty: binding.ty,
                owned: false,
            });
        }
        if let Some(global) = self.analyzed.globals.get(name).cloned() {
            match global.qualifier {
                crate::ast::Qualifier::Const => {
                    self.const_depth += 1;
                    if self.const_depth > 32 {
                        return Err(self.err(expr.span, "constant expansion is too deep"));
                    }
                    let init = global.init.ok_or_else(|| {
                        self.err(expr.span, format!("const `{name}` has no initializer"))
                    })?;
                    let value = self.compile_expr(&init);
                    self.const_depth -= 1;
                    return value;
                }
                crate::ast::Qualifier::Uniform => {
                    if global.ty == Type::Sampler2D {
                        return Err(self.err(
                            expr.span,
                            "a sampler can only be used as the first argument of texture()",
                        ));
                    }
                    let slot = *self
                        .layout
                        .uniform_slots
                        .get(name)
                        .ok_or_else(|| self.err(expr.span, format!("no slot for uniform `{name}`")))?;
                    return self.load_uniform(global.ty, slot, expr.span);
                }
                crate::ast::Qualifier::Attribute => {
                    if let Some((_, ty, reg, _)) =
                        self.attribute_regs.iter().find(|(n, _, _, _)| n == name)
                    {
                        return Ok(Val {
                            regs: [*reg, 0, 0, 0],
                            count: 1,
                            ty: *ty,
                            owned: false,
                        });
                    }
                    return Err(self.err(expr.span, format!("attribute `{name}` is not bound")));
                }
                crate::ast::Qualifier::Varying => {
                    if let Some((_, ty, reg, _)) =
                        self.varying_regs.iter().find(|(n, _, _, _)| n == name)
                    {
                        return Ok(Val {
                            regs: [*reg, 0, 0, 0],
                            count: 1,
                            ty: *ty,
                            owned: false,
                        });
                    }
                    return Err(self.err(expr.span, format!("varying `{name}` is not bound")));
                }
            }
        }
        match (self.stage, name) {
            (Stage::Vertex, "gl_Position") | (Stage::Fragment, "gl_FragColor") => Ok(Val {
                regs: [self.output_reg, 0, 0, 0],
                count: 1,
                ty: Type::Vec4,
                owned: false,
            }),
            (Stage::Fragment, "gl_FragCoord") => {
                let reg = self
                    .frag_coord_reg
                    .ok_or_else(|| self.err(expr.span, "gl_FragCoord is not bound"))?;
                Ok(Val {
                    regs: [reg, 0, 0, 0],
                    count: 1,
                    ty: Type::Vec4,
                    owned: false,
                })
            }
            _ => Err(self.err(expr.span, format!("unknown variable `{name}`"))),
        }
    }

    fn load_uniform(&mut self, ty: Type, slot: usize, span: crate::ast::Span) -> SResult<Val> {
        let count = val_count(ty);
        let result = self.alloc_val(ty, span)?;
        for i in 0..count {
            self.emit(
                Instr::new(Op::LdUnif)
                    .dst(result.regs[i], MASK_ALL)
                    .lit(Lit::Slot((slot + i) as u16)),
                span,
            )?;
        }
        Ok(result)
    }

    fn compile_binary(
        &mut self,
        op: BinOp,
        a: &Expr,
        b: &Expr,
        expr: &Expr,
    ) -> SResult<Val> {
        if op == BinOp::And || op == BinOp::Or {
            return self.compile_short_circuit(op, a, b, expr);
        }
        let at = self.analyzed.type_of(a);
        let bt = self.analyzed.type_of(b);
        let ty = self.analyzed.type_of(expr);
        if at.matrix_size().is_some() || bt.matrix_size().is_some() {
            return self.compile_matrix_op(op, a, b, at, bt, ty, expr);
        }
        let left = self.compile_expr(a)?;
        let right = self.compile_expr(b)?;
        let result = self.alloc_val(ty, expr.span)?;
        let gpu_op = match op {
            BinOp::Add => Op::Add,
            BinOp::Sub => Op::Sub,
            BinOp::Mul => Op::Mul,
            BinOp::Div => Op::Div,
            BinOp::Lt => Op::Lt,
            BinOp::Le => Op::Le,
            BinOp::Gt => Op::Gt,
            BinOp::Ge => Op::Ge,
            BinOp::Eq => Op::Eq,
            BinOp::Ne => Op::Ne,
            BinOp::And | BinOp::Or => unreachable!(),
        };
        let mask = if ty == Type::Bool { MASK_X } else { mask_for(ty) };
        let a_src = broadcast_src(left, ty);
        let b_src = broadcast_src(right, ty);
        self.emit(
            Instr::new(gpu_op)
                .dst(result.regs[0], mask)
                .a(a_src)
                .b(b_src),
            expr.span,
        )?;
        self.release(left);
        self.release(right);
        Ok(result)
    }

    fn compile_short_circuit(
        &mut self,
        op: BinOp,
        a: &Expr,
        b: &Expr,
        expr: &Expr,
    ) -> SResult<Val> {
        let result = self.alloc_val(Type::Bool, expr.span)?;
        let short_label = self.new_label();
        let end_label = self.new_label();
        let av = self.compile_expr(a)?;
        if op == BinOp::And {
            self.jump(
                Op::Jz,
                Some(Src::swz(av.regs[0], [0, 0, 0, 0])),
                short_label,
                a.span,
            )?;
        } else {
            self.jump(
                Op::Jnz,
                Some(Src::swz(av.regs[0], [0, 0, 0, 0])),
                short_label,
                a.span,
            )?;
        }
        self.release(av);
        let bv = self.compile_expr(b)?;
        self.emit(
            Instr::new(Op::Mov)
                .dst(result.regs[0], MASK_X)
                .a(Src::swz(bv.regs[0], [0, 0, 0, 0])),
            b.span,
        )?;
        self.release(bv);
        self.jump(Op::Jmp, None, end_label, expr.span)?;
        self.place(short_label);
        let short_value = if op == BinOp::And { 0.0 } else { 1.0 };
        self.emit(
            Instr::new(Op::Ldi)
                .dst(result.regs[0], MASK_X)
                .lit(Lit::Imm(short_value)),
            expr.span,
        )?;
        self.place(end_label);
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_matrix_op(
        &mut self,
        op: BinOp,
        a: &Expr,
        b: &Expr,
        at: Type,
        bt: Type,
        ty: Type,
        expr: &Expr,
    ) -> SResult<Val> {
        let n = at
            .matrix_size()
            .or_else(|| bt.matrix_size())
            .unwrap_or(1);
        // matrix * vector
        if at.matrix_size().is_some() && bt.matrix_size().is_none() && bt.lanes() == n && op == BinOp::Mul {
            let mat = self.compile_expr(a)?;
            let vec = self.compile_expr(b)?;
            let result = self.alloc_val(ty, expr.span)?;
            self.emit(
                Instr::new(Op::Mul)
                    .dst(result.regs[0], mask_lanes(n))
                    .a(Src::reg(mat.regs[0]))
                    .b(Src::swz(vec.regs[0], [0, 0, 0, 0])),
                expr.span,
            )?;
            for i in 1..n {
                self.emit(
                    Instr::new(Op::Mad)
                        .dst(result.regs[0], mask_lanes(n))
                        .a(Src::reg(mat.regs[i]))
                        .b(Src::swz(vec.regs[0], [i as u8; 4]))
                        .c(Src::reg(result.regs[0])),
                    expr.span,
                )?;
            }
            self.release(mat);
            self.release(vec);
            return Ok(result);
        }
        // matrix * matrix
        if at.matrix_size().is_some() && bt.matrix_size().is_some() && op == BinOp::Mul {
            let mat_a = self.compile_expr(a)?;
            let mat_b = self.compile_expr(b)?;
            let result = self.alloc_val(ty, expr.span)?;
            for j in 0..n {
                let tmp = self.alloc_val(Type::vector(n).unwrap(), expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(tmp.regs[0], mask_lanes(n))
                        .a(Src::reg(mat_a.regs[0]))
                        .b(Src::swz(mat_b.regs[j], [0, 0, 0, 0])),
                    expr.span,
                )?;
                for i in 1..n {
                    self.emit(
                        Instr::new(Op::Mad)
                            .dst(tmp.regs[0], mask_lanes(n))
                            .a(Src::reg(mat_a.regs[i]))
                            .b(Src::swz(mat_b.regs[j], [i as u8; 4]))
                            .c(Src::reg(tmp.regs[0])),
                        expr.span,
                    )?;
                }
                self.emit(
                    Instr::new(Op::Mov)
                        .dst(result.regs[j], mask_lanes(n))
                        .a(Src::reg(tmp.regs[0])),
                    expr.span,
                )?;
                self.release(tmp);
            }
            self.release(mat_a);
            self.release(mat_b);
            return Ok(result);
        }
        // matrix ± matrix, matrix * scalar, scalar * matrix
        let left = self.compile_expr(a)?;
        let right = self.compile_expr(b)?;
        let result = self.alloc_val(ty, expr.span)?;
        match op {
            BinOp::Add | BinOp::Sub => {
                let gpu_op = if op == BinOp::Add { Op::Add } else { Op::Sub };
                for i in 0..n {
                    self.emit(
                        Instr::new(gpu_op)
                            .dst(result.regs[i], mask_lanes(n))
                            .a(Src::reg(left.regs[i]))
                            .b(Src::reg(right.regs[i])),
                        expr.span,
                    )?;
                }
            }
            BinOp::Mul => {
                let scalar_is_left = at.matrix_size().is_none();
                let matrix = if scalar_is_left { right } else { left };
                let scalar = if scalar_is_left { left } else { right };
                for i in 0..n {
                    self.emit(
                        Instr::new(Op::Mul)
                            .dst(result.regs[i], mask_lanes(n))
                            .a(Src::reg(matrix.regs[i]))
                            .b(Src::swz(scalar.regs[0], [0, 0, 0, 0])),
                        expr.span,
                    )?;
                }
            }
            _ => {
                return Err(self.err(
                    expr.span,
                    format!("matrix operator {} is not supported", op.symbol()),
                ));
            }
        }
        self.release(left);
        self.release(right);
        Ok(result)
    }

    fn compile_call(&mut self, name: &str, args: &[Expr], expr: &Expr) -> SResult<Val> {
        if let Some(function) = self.functions.iter().find(|f| f.name == name).cloned() {
            return self.inline_function(&function, args, expr);
        }
        match name {
            "texture" | "textureLod" => self.compile_texture(name, args, expr),
            "dot" => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let result = self.alloc_val(Type::Float, expr.span)?;
                let op = match a.ty.lanes() {
                    2 => Op::Dot2,
                    3 => Op::Dot3,
                    4 => Op::Dot4,
                    _ => return Err(self.err(expr.span, "dot requires a vector")),
                };
                self.emit(
                    Instr::new(op)
                        .dst(result.regs[0], MASK_X)
                        .a(Src::reg(a.regs[0]))
                        .b(Src::reg(b.regs[0])),
                    expr.span,
                )?;
                self.release(a);
                self.release(b);
                Ok(result)
            }
            "cross" => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let result = self.alloc_val(Type::Vec3, expr.span)?;
                self.emit(
                    Instr::new(Op::Cross)
                        .dst(result.regs[0], MASK_XYZ)
                        .a(Src::reg(a.regs[0]))
                        .b(Src::reg(b.regs[0])),
                    expr.span,
                )?;
                self.release(a);
                self.release(b);
                Ok(result)
            }
            "length" => {
                let v = self.compile_expr(&args[0])?;
                let d = self.dot_self(&v, expr.span)?;
                let result = self.unary_op(Op::Sqrt, d, Type::Float, expr.span)?;
                self.release(d);
                self.release(v);
                Ok(result)
            }
            "normalize" => {
                let v = self.compile_expr(&args[0])?;
                let d = self.dot_self(&v, expr.span)?;
                let inv = self.unary_op(Op::Rsq, d, Type::Float, expr.span)?;
                let result = self.alloc_val(v.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(result.regs[0], mask_for(v.ty))
                        .a(Src::reg(v.regs[0]))
                        .b(Src::swz(inv.regs[0], [0, 0, 0, 0])),
                    expr.span,
                )?;
                self.release(d);
                self.release(inv);
                self.release(v);
                Ok(result)
            }
            "distance" => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let diff = self.alloc_val(a.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(diff.regs[0], mask_for(a.ty))
                        .a(Src::reg(a.regs[0]))
                        .b(Src::reg(b.regs[0])),
                    expr.span,
                )?;
                let d = self.dot_self(&diff, expr.span)?;
                let result = self.unary_op(Op::Sqrt, d, Type::Float, expr.span)?;
                self.release(diff);
                self.release(d);
                self.release(a);
                self.release(b);
                Ok(result)
            }
            "mix" => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let t = self.compile_expr(&args[2])?;
                let diff = self.alloc_val(a.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(diff.regs[0], mask_for(a.ty))
                        .a(Src::reg(b.regs[0]))
                        .b(Src::reg(a.regs[0])),
                    expr.span,
                )?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(diff.regs[0], mask_for(a.ty))
                        .a(Src::reg(diff.regs[0]))
                        .b(broadcast_src(t, a.ty)),
                    expr.span,
                )?;
                let result = self.alloc_val(a.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Add)
                        .dst(result.regs[0], mask_for(a.ty))
                        .a(Src::reg(a.regs[0]))
                        .b(Src::reg(diff.regs[0])),
                    expr.span,
                )?;
                self.release(a);
                self.release(b);
                self.release(t);
                self.release(diff);
                Ok(result)
            }
            "clamp" => {
                let x = self.compile_expr(&args[0])?;
                let lo = self.compile_expr(&args[1])?;
                let hi = self.compile_expr(&args[2])?;
                let tmp = self.alloc_val(x.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Max)
                        .dst(tmp.regs[0], mask_for(x.ty))
                        .a(Src::reg(x.regs[0]))
                        .b(broadcast_src(lo, x.ty)),
                    expr.span,
                )?;
                let result = self.alloc_val(x.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Min)
                        .dst(result.regs[0], mask_for(x.ty))
                        .a(Src::reg(tmp.regs[0]))
                        .b(broadcast_src(hi, x.ty)),
                    expr.span,
                )?;
                self.release(x);
                self.release(lo);
                self.release(hi);
                self.release(tmp);
                Ok(result)
            }
            "min" | "max" => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let ty = self.analyzed.type_of(expr);
                let result = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(if name == "min" { Op::Min } else { Op::Max })
                        .dst(result.regs[0], mask_for(ty))
                        .a(broadcast_src(a, ty))
                        .b(broadcast_src(b, ty)),
                    expr.span,
                )?;
                self.release(a);
                self.release(b);
                Ok(result)
            }
            "abs" | "floor" | "fract" | "sin" | "cos" | "sqrt" | "inversesqrt"
            | "exp" | "log" | "sign" => {
                let x = self.compile_expr(&args[0])?;
                let result = match name {
                    "abs" => self.unary_op(Op::Abs, x, x.ty, expr.span)?,
                    "floor" => self.unary_op(Op::Floor, x, x.ty, expr.span)?,
                    "fract" => self.unary_op(Op::Frac, x, x.ty, expr.span)?,
                    "sin" => self.unary_op(Op::Sin, x, x.ty, expr.span)?,
                    "cos" => self.unary_op(Op::Cos, x, x.ty, expr.span)?,
                    "sqrt" => self.unary_op(Op::Sqrt, x, x.ty, expr.span)?,
                    "inversesqrt" => self.unary_op(Op::Rsq, x, x.ty, expr.span)?,
                    "exp" => {
                        let scale = self.alloc_val(Type::Float, expr.span)?;
                        self.emit(
                            Instr::new(Op::Ldi)
                                .dst(scale.regs[0], MASK_X)
                                .lit(Lit::Imm(std::f32::consts::LOG2_E)),
                            expr.span,
                        )?;
                        let m = self.alloc_val(x.ty, expr.span)?;
                        self.emit(
                            Instr::new(Op::Mul)
                                .dst(m.regs[0], mask_for(x.ty))
                                .a(Src::reg(x.regs[0]))
                                .b(broadcast_src(scale, x.ty)),
                            expr.span,
                        )?;
                        let r = self.unary_op(Op::Exp2, m, x.ty, expr.span)?;
                        self.release(scale);
                        self.release(m);
                        r
                    }
                    "log" => {
                        let l = self.unary_op(Op::Log2, x, x.ty, expr.span)?;
                        let scale = self.alloc_val(Type::Float, expr.span)?;
                        self.emit(
                            Instr::new(Op::Ldi)
                                .dst(scale.regs[0], MASK_X)
                                .lit(Lit::Imm(std::f32::consts::LN_2)),
                            expr.span,
                        )?;
                        let r = self.alloc_val(x.ty, expr.span)?;
                        self.emit(
                            Instr::new(Op::Mul)
                                .dst(r.regs[0], mask_for(x.ty))
                                .a(Src::reg(l.regs[0]))
                                .b(broadcast_src(scale, x.ty)),
                            expr.span,
                        )?;
                        self.release(l);
                        self.release(scale);
                        r
                    }
                    "sign" => {
                        let gt = self.alloc_val(x.ty, expr.span)?;
                        let lt = self.alloc_val(x.ty, expr.span)?;
                        let zero = self.alloc_val(x.ty, expr.span)?;
                        self.emit(
                            Instr::new(Op::Ldi)
                                .dst(zero.regs[0], mask_for(x.ty))
                                .lit(Lit::Imm(0.0)),
                            expr.span,
                        )?;
                        self.emit(
                            Instr::new(Op::Gt)
                                .dst(gt.regs[0], mask_for(x.ty))
                                .a(Src::reg(x.regs[0]))
                                .b(Src::reg(zero.regs[0])),
                            expr.span,
                        )?;
                        self.emit(
                            Instr::new(Op::Lt)
                                .dst(lt.regs[0], mask_for(x.ty))
                                .a(Src::reg(x.regs[0]))
                                .b(Src::reg(zero.regs[0])),
                            expr.span,
                        )?;
                        let r = self.alloc_val(x.ty, expr.span)?;
                        self.emit(
                            Instr::new(Op::Sub)
                                .dst(r.regs[0], mask_for(x.ty))
                                .a(Src::reg(gt.regs[0]))
                                .b(Src::reg(lt.regs[0])),
                            expr.span,
                        )?;
                        self.release(gt);
                        self.release(lt);
                        self.release(zero);
                        r
                    }
                    _ => unreachable!(),
                };
                self.release(x);
                Ok(result)
            }
            "tan" => {
                let x = self.compile_expr(&args[0])?;
                let s = self.unary_op(Op::Sin, x, x.ty, expr.span)?;
                let c = self.unary_op(Op::Cos, x, x.ty, expr.span)?;
                let r = self.alloc_val(x.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Div)
                        .dst(r.regs[0], mask_for(x.ty))
                        .a(Src::reg(s.regs[0]))
                        .b(Src::reg(c.regs[0])),
                    expr.span,
                )?;
                self.release(s);
                self.release(c);
                self.release(x);
                Ok(r)
            }
            "pow" => {
                let a = self.compile_expr(&args[0])?;
                let b = self.compile_expr(&args[1])?;
                let ty = self.analyzed.type_of(expr);
                let result = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Pow)
                        .dst(result.regs[0], mask_for(ty))
                        .a(broadcast_src(a, ty))
                        .b(broadcast_src(b, ty)),
                    expr.span,
                )?;
                self.release(a);
                self.release(b);
                Ok(result)
            }
            "mod" => {
                let x = self.compile_expr(&args[0])?;
                let y = self.compile_expr(&args[1])?;
                let ty = self.analyzed.type_of(expr);
                let q = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Div)
                        .dst(q.regs[0], mask_for(ty))
                        .a(broadcast_src(x, ty))
                        .b(broadcast_src(y, ty)),
                    expr.span,
                )?;
                let f = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Floor)
                        .dst(f.regs[0], mask_for(ty))
                        .a(Src::reg(q.regs[0])),
                    expr.span,
                )?;
                let p = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(p.regs[0], mask_for(ty))
                        .a(Src::reg(f.regs[0]))
                        .b(broadcast_src(y, ty)),
                    expr.span,
                )?;
                let r = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(r.regs[0], mask_for(ty))
                        .a(broadcast_src(x, ty))
                        .b(Src::reg(p.regs[0])),
                    expr.span,
                )?;
                self.release(x);
                self.release(y);
                self.release(q);
                self.release(f);
                self.release(p);
                Ok(r)
            }
            "step" => {
                let edge = self.compile_expr(&args[0])?;
                let x = self.compile_expr(&args[1])?;
                let result = self.alloc_val(x.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Ge)
                        .dst(result.regs[0], mask_for(x.ty))
                        .a(broadcast_src(x, x.ty))
                        .b(broadcast_src(edge, x.ty)),
                    expr.span,
                )?;
                self.release(edge);
                self.release(x);
                Ok(result)
            }
            "smoothstep" => {
                let e0 = self.compile_expr(&args[0])?;
                let e1 = self.compile_expr(&args[1])?;
                let x = self.compile_expr(&args[2])?;
                let ty = self.analyzed.type_of(expr);
                let denom = self.alloc_val(Type::Float, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(denom.regs[0], MASK_X)
                        .a(Src::reg(e1.regs[0]))
                        .b(Src::reg(e0.regs[0])),
                    expr.span,
                )?;
                let t = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(t.regs[0], mask_for(ty))
                        .a(broadcast_src(x, ty))
                        .b(broadcast_src(e0, ty)),
                    expr.span,
                )?;
                self.emit(
                    Instr::new(Op::Div)
                        .dst(t.regs[0], mask_for(ty))
                        .a(Src::reg(t.regs[0]))
                        .b(broadcast_src(denom, ty)),
                    expr.span,
                )?;
                let lo = self.alloc_val(ty, expr.span)?;
                let hi = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(lo.regs[0], mask_for(ty))
                        .lit(Lit::Imm(0.0)),
                    expr.span,
                )?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(hi.regs[0], mask_for(ty))
                        .lit(Lit::Imm(1.0)),
                    expr.span,
                )?;
                self.emit(
                    Instr::new(Op::Max)
                        .dst(t.regs[0], mask_for(ty))
                        .a(Src::reg(t.regs[0]))
                        .b(Src::reg(lo.regs[0])),
                    expr.span,
                )?;
                self.emit(
                    Instr::new(Op::Min)
                        .dst(t.regs[0], mask_for(ty))
                        .a(Src::reg(t.regs[0]))
                        .b(Src::reg(hi.regs[0])),
                    expr.span,
                )?;
                // t*t*(3-2t)
                let t2 = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(t2.regs[0], mask_for(ty))
                        .a(Src::reg(t.regs[0]))
                        .b(Src::reg(t.regs[0])),
                    expr.span,
                )?;
                let three = self.alloc_val(ty, expr.span)?;
                let two = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(three.regs[0], mask_for(ty))
                        .lit(Lit::Imm(3.0)),
                    expr.span,
                )?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(two.regs[0], mask_for(ty))
                        .lit(Lit::Imm(2.0)),
                    expr.span,
                )?;
                let t3 = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(t3.regs[0], mask_for(ty))
                        .a(Src::reg(two.regs[0]))
                        .b(Src::reg(t.regs[0])),
                    expr.span,
                )?;
                let s = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(s.regs[0], mask_for(ty))
                        .a(Src::reg(three.regs[0]))
                        .b(Src::reg(t3.regs[0])),
                    expr.span,
                )?;
                let r = self.alloc_val(ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(r.regs[0], mask_for(ty))
                        .a(Src::reg(t2.regs[0]))
                        .b(Src::reg(s.regs[0])),
                    expr.span,
                )?;
                self.release(e0);
                self.release(e1);
                self.release(x);
                self.release(denom);
                self.release(t);
                self.release(t2);
                self.release(three);
                self.release(two);
                self.release(t3);
                self.release(s);
                Ok(r)
            }
            "reflect" => {
                let i = self.compile_expr(&args[0])?;
                let n = self.compile_expr(&args[1])?;
                let d = self.dot_mixed(&i, &n, expr.span)?;
                let two = self.alloc_val(Type::Float, expr.span)?;
                self.emit(
                    Instr::new(Op::Ldi)
                        .dst(two.regs[0], MASK_X)
                        .lit(Lit::Imm(2.0)),
                    expr.span,
                )?;
                let scale = self.alloc_val(Type::Float, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(scale.regs[0], MASK_X)
                        .a(Src::reg(d.regs[0]))
                        .b(Src::reg(two.regs[0])),
                    expr.span,
                )?;
                let offset = self.alloc_val(i.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Mul)
                        .dst(offset.regs[0], mask_for(i.ty))
                        .a(Src::reg(n.regs[0]))
                        .b(Src::swz(scale.regs[0], [0, 0, 0, 0])),
                    expr.span,
                )?;
                let r = self.alloc_val(i.ty, expr.span)?;
                self.emit(
                    Instr::new(Op::Sub)
                        .dst(r.regs[0], mask_for(i.ty))
                        .a(Src::reg(i.regs[0]))
                        .b(Src::reg(offset.regs[0])),
                    expr.span,
                )?;
                self.release(i);
                self.release(n);
                self.release(d);
                self.release(two);
                self.release(scale);
                self.release(offset);
                Ok(r)
            }
            _ => Err(self.err(expr.span, format!("unknown builtin `{name}`"))),
        }
    }

    fn dot_self(&mut self, v: &Val, span: crate::ast::Span) -> SResult<Val> {
        self.dot_mixed(v, v, span)
    }

    fn dot_mixed(&mut self, a: &Val, b: &Val, span: crate::ast::Span) -> SResult<Val> {
        let result = self.alloc_val(Type::Float, span)?;
        let op = match a.ty.lanes() {
            2 => Op::Dot2,
            3 => Op::Dot3,
            4 => Op::Dot4,
            _ => return Err(self.err(span, "dot requires a vector")),
        };
        self.emit(
            Instr::new(op)
                .dst(result.regs[0], MASK_X)
                .a(Src::reg(a.regs[0]))
                .b(Src::reg(b.regs[0])),
            span,
        )?;
        Ok(result)
    }

    fn unary_op(
        &mut self,
        op: Op,
        value: Val,
        ty: Type,
        span: crate::ast::Span,
    ) -> SResult<Val> {
        let result = self.alloc_val(ty, span)?;
        self.emit(
            Instr::new(op)
                .dst(result.regs[0], mask_for(ty))
                .a(Src::reg(value.regs[0])),
            span,
        )?;
        Ok(result)
    }

    fn compile_texture(&mut self, name: &str, args: &[Expr], expr: &Expr) -> SResult<Val> {
        let sampler = match &args[0].kind {
            ExprKind::Ident(s) => *self
                .layout
                .sampler_indices
                .get(s)
                .ok_or_else(|| self.err(args[0].span, format!("no texture unit for `{s}`")))?,
            _ => {
                return Err(self.err(
                    args[0].span,
                    "sampler must be a uniform sampler2D identifier",
                ))
            }
        };
        let uv = self.compile_expr(&args[1])?;
        let coord = self.alloc_val(Type::Vec4, expr.span)?;
        self.emit(
            Instr::new(Op::Mov)
                .dst(coord.regs[0], MASK_XY)
                .a(Src::reg(uv.regs[0])),
            expr.span,
        )?;
        let op = if name == "textureLod" {
            let lod = self.compile_expr(&args[2])?;
            self.emit(
                Instr::new(Op::Mov)
                    .dst(coord.regs[0], 0b0100)
                    .a(Src::swz(lod.regs[0], [0, 0, 0, 0])),
                expr.span,
            )?;
            self.release(lod);
            Op::TexLod
        } else {
            Op::Tex
        };
        let result = self.alloc_val(Type::Vec4, expr.span)?;
        self.emit(
            Instr::new(op)
                .dst(result.regs[0], MASK_ALL)
                .a(Src::reg(coord.regs[0]))
                .lit(Lit::Tex(sampler)),
            expr.span,
        )?;
        self.release(uv);
        self.release(coord);
        Ok(result)
    }

    fn compile_constructor(
        &mut self,
        target: Type,
        args: &[Expr],
        expr: &Expr,
    ) -> SResult<Val> {
        match target {
            Type::Float | Type::Int | Type::Bool => {
                let value = self.compile_expr(&args[0])?;
                let result = self.alloc_val(target, expr.span)?;
                match target {
                    Type::Float | Type::Int => {
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[0], MASK_X)
                                .a(Src::reg(value.regs[0])),
                            expr.span,
                        )?;
                    }
                    Type::Bool => {
                        if value.ty == Type::Bool {
                            self.emit(
                                Instr::new(Op::Mov)
                                    .dst(result.regs[0], MASK_X)
                                    .a(Src::reg(value.regs[0])),
                                expr.span,
                            )?;
                        } else {
                            let zero = self.alloc_val(Type::Float, expr.span)?;
                            self.emit(
                                Instr::new(Op::Ldi)
                                    .dst(zero.regs[0], MASK_X)
                                    .lit(Lit::Imm(0.0)),
                                expr.span,
                            )?;
                            self.emit(
                                Instr::new(Op::Ne)
                                    .dst(result.regs[0], MASK_X)
                                    .a(Src::reg(value.regs[0]))
                                    .b(Src::reg(zero.regs[0])),
                                expr.span,
                            )?;
                            self.release(zero);
                        }
                    }
                    _ => unreachable!(),
                }
                self.release(value);
                Ok(result)
            }
            Type::Vec2 | Type::Vec3 | Type::Vec4 => {
                let result = self.alloc_val(target, expr.span)?;
                let width = target.lanes();
                if args.len() == 1 {
                    let value = self.compile_expr(&args[0])?;
                    if value.ty.lanes() == 1 {
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[0], mask_for(target))
                                .a(Src::swz(value.regs[0], [0, 0, 0, 0])),
                            expr.span,
                        )?;
                    } else {
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[0], mask_for(target))
                                .a(Src::reg(value.regs[0])),
                            expr.span,
                        )?;
                    }
                    self.release(value);
                } else {
                    let mut lane = 0usize;
                    for arg in args {
                        let value = self.compile_expr(arg)?;
                        for src_lane in 0..value.ty.lanes() {
                            if lane >= width {
                                self.release(value);
                                return Err(self.err(expr.span, "too many constructor components"));
                            }
                            self.emit(
                                Instr::new(Op::Mov)
                                    .dst(result.regs[0], 1 << lane)
                                    .a(Src::swz(value.regs[0], [src_lane as u8; 4])),
                                expr.span,
                            )?;
                            lane += 1;
                        }
                        self.release(value);
                    }
                    if lane != width {
                        return Err(self.err(expr.span, "not enough constructor components"));
                    }
                }
                Ok(result)
            }
            Type::Mat2 | Type::Mat3 | Type::Mat4 => {
                let n = target.matrix_size().unwrap();
                let result = self.alloc_val(target, expr.span)?;
                if args.len() == 1 {
                    let value = self.compile_expr(&args[0])?;
                    if value.ty.matrix_size().is_some() {
                        self.copy_value(&result, &value)?;
                    } else {
                        // scalar diagonal
                        for i in 0..n {
                            self.emit(
                                Instr::new(Op::Ldi)
                                    .dst(result.regs[i], MASK_ALL)
                                    .lit(Lit::Imm(0.0)),
                                expr.span,
                            )?;
                            self.emit(
                                Instr::new(Op::Mov)
                                    .dst(result.regs[i], 1 << i)
                                    .a(Src::swz(value.regs[0], [0, 0, 0, 0])),
                                expr.span,
                            )?;
                        }
                    }
                    self.release(value);
                } else if args.len() == n
                    && args
                        .iter()
                        .all(|a| self.analyzed.type_of(a) == Type::vector(n).unwrap())
                {
                    for (i, arg) in args.iter().enumerate() {
                        let value = self.compile_expr(arg)?;
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[i], mask_lanes(n))
                                .a(Src::reg(value.regs[0])),
                            expr.span,
                        )?;
                        self.release(value);
                    }
                } else {
                    let mut flat = 0usize;
                    for arg in args {
                        let value = self.compile_expr(arg)?;
                        let col = flat / n;
                        let lane = flat % n;
                        self.emit(
                            Instr::new(Op::Mov)
                                .dst(result.regs[col], 1 << lane)
                                .a(Src::swz(value.regs[0], [0, 0, 0, 0])),
                            expr.span,
                        )?;
                        self.release(value);
                        flat += 1;
                    }
                    if flat != n * n {
                        return Err(self.err(expr.span, "matrix constructor has wrong arity"));
                    }
                }
                Ok(result)
            }
            Type::Void | Type::Sampler2D => Err(self.err(expr.span, "invalid constructor")),
        }
    }

    fn inline_function(
        &mut self,
        function: &Function,
        args: &[Expr],
        expr: &Expr,
    ) -> SResult<Val> {
        if self.inline_depth >= MAX_INLINE_DEPTH {
            return Err(self.err(expr.span, "function inlining is too deep"));
        }
        self.inline_depth += 1;

        // Evaluate arguments before pushing the callee scope.
        let mut arg_vals = Vec::with_capacity(args.len());
        for arg in args {
            arg_vals.push(self.compile_expr(arg)?);
        }

        let return_ty = function.return_type;
        let return_count = val_count(return_ty);
        let return_regs = if return_count > 0 {
            let regs = self.alloc_n(return_count).ok_or_else(|| {
                self.err(expr.span, "out of registers for a function return value")
            })?;
            if return_ty.is_float_based() || return_ty == Type::Int || return_ty == Type::Bool {
                for i in 0..return_count {
                    self.emit(
                        Instr::new(Op::Ldi)
                            .dst(regs[i], MASK_ALL)
                            .lit(Lit::Imm(0.0)),
                        expr.span,
                    )?;
                }
            }
            regs
        } else {
            [0u8; 4]
        };

        self.push_scope();
        for (param, value) in function.params.iter().zip(arg_vals.iter()) {
            let binding = self.declare(&param.name, param.ty, param.span)?;
            let dst = Val {
                regs: binding.regs,
                count: binding.count,
                ty: binding.ty,
                owned: false,
            };
            self.copy_value(&dst, value)?;
        }
        for value in arg_vals {
            self.release(value);
        }

        let end_label = self.new_label();
        let previous_label = self.return_label;
        let previous_regs = self.return_regs;
        let previous_ty = self.return_ty;
        self.return_label = Some(end_label);
        self.return_regs = return_regs;
        self.return_ty = return_ty;

        let body_result = self.compile_stmt(&function.body);

        self.return_label = previous_label;
        self.return_regs = previous_regs;
        self.return_ty = previous_ty;
        self.place(end_label);
        self.pop_scope();
        self.inline_depth -= 1;
        body_result?;

        if return_count == 0 {
            Ok(Val::void())
        } else {
            Ok(Val {
                regs: return_regs,
                count: return_count as u8,
                ty: return_ty,
                owned: true,
            })
        }
    }

    fn copy_value(&mut self, dst: &Val, src: &Val) -> SResult<()> {
        if dst.ty.matrix_size().is_some() {
            let n = dst.ty.matrix_size().unwrap();
            for i in 0..n {
                self.emit(
                    Instr::new(Op::Mov)
                        .dst(dst.regs[i], mask_lanes(n))
                        .a(Src::reg(src.regs[i])),
                    default_span(),
                )?;
            }
            return Ok(());
        }
        if dst.ty == Type::Void {
            return Ok(());
        }
        let mask = mask_for(dst.ty);
        if src.ty.lanes() == 1 && dst.ty.lanes() > 1 {
            self.emit(
                Instr::new(Op::Mov)
                    .dst(dst.regs[0], mask)
                    .a(Src::swz(src.regs[0], [0, 0, 0, 0])),
                default_span(),
            )?;
        } else {
            self.emit(
                Instr::new(Op::Mov)
                    .dst(dst.regs[0], mask)
                    .a(Src::reg(src.regs[0])),
                default_span(),
            )?;
        }
        Ok(())
    }

    fn resolve_lvalue(&mut self, expr: &Expr) -> SResult<Lvalue> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(binding) = self.lookup_local(name) {
                    return Ok(Lvalue {
                        regs: binding.regs,
                        ty: binding.ty,
                        lanes: [0, 1, 2, 3],
                        mask: mask_for(binding.ty),
                    });
                }
                if let Some(global) = self.analyzed.globals.get(name).cloned() {
                    if global.qualifier == crate::ast::Qualifier::Varying
                        && self.stage == Stage::Vertex
                    {
                        if let Some((_, ty, reg, _)) =
                            self.varying_regs.iter().find(|(n, _, _, _)| n == name)
                        {
                            return Ok(Lvalue {
                                regs: [*reg, 0, 0, 0],
                                ty: *ty,
                                lanes: [0, 1, 2, 3],
                                mask: mask_for(*ty),
                            });
                        }
                    }
                }
                match (self.stage, name.as_str()) {
                    (Stage::Vertex, "gl_Position") | (Stage::Fragment, "gl_FragColor") => {
                        Ok(Lvalue {
                            regs: [self.output_reg, 0, 0, 0],
                            ty: Type::Vec4,
                            lanes: [0, 1, 2, 3],
                            mask: MASK_ALL,
                        })
                    }
                    _ => Err(self.err(
                        expr.span,
                        format!("`{name}` is not an assignable variable in this stage"),
                    )),
                }
            }
            ExprKind::Field(base, field) => {
                let base_lv = self.resolve_lvalue(base)?;
                let lanes = field_lanes(field).ok_or_else(|| {
                    self.err(expr.span, format!("invalid swizzle `.{field}`"))
                })?;
                let ty = swizzle_result_type(base_lv.ty, lanes.len())
                    .ok_or_else(|| self.err(expr.span, "invalid swizzle assignment"))?;
                let mut physical = [0usize; 4];
                let mut mask = 0u8;
                for (i, lane) in lanes.iter().enumerate() {
                    // Chained swizzles index through the previous lane map.
                    let p = base_lv.lanes[*lane];
                    physical[i] = p;
                    mask |= 1 << p;
                }
                Ok(Lvalue {
                    regs: base_lv.regs,
                    ty,
                    lanes: physical,
                    mask,
                })
            }
            ExprKind::Index(base, index) => {
                let base_lv = self.resolve_lvalue(base)?;
                let idx = const_index(index).ok_or_else(|| {
                    self.err(index.span, "index must be a constant integer literal")
                })?;
                if let Some(n) = base_lv.ty.matrix_size() {
                    if idx >= n {
                        return Err(self.err(index.span, "matrix column out of range"));
                    }
                    Ok(Lvalue {
                        regs: [base_lv.regs[idx], 0, 0, 0],
                        ty: Type::vector(n).unwrap(),
                        lanes: [0, 1, 2, 3],
                        mask: mask_lanes(n),
                    })
                } else {
                    if idx >= base_lv.ty.lanes() {
                        return Err(self.err(index.span, "index out of range"));
                    }
                    let physical = base_lv.lanes[idx];
                    Ok(Lvalue {
                        regs: [base_lv.regs[0], 0, 0, 0],
                        ty: Type::Float,
                        lanes: [physical, 0, 0, 0],
                        mask: 1 << physical,
                    })
                }
            }
            _ => Err(self.err(expr.span, "left side is not assignable")),
        }
    }

    fn store_lvalue(&mut self, expr: &Expr, value: &Val) -> SResult<()> {
        let lv = self.resolve_lvalue(expr)?;
        if lv.ty.matrix_size().is_some() {
            let n = lv.ty.matrix_size().unwrap_or(0);
            for i in 0..n {
                self.emit(
                    Instr::new(Op::Mov)
                        .dst(lv.regs[i], mask_lanes(n))
                        .a(Src::reg(value.regs[i])),
                    expr.span,
                )?;
            }
            return Ok(());
        }
        // For each destination lane, pick the value lane that stores into it.
        let mut swizzle = [0u8; 4];
        for value_lane in 0..lv.ty.lanes() {
            let dest_lane = lv.lanes[value_lane];
            swizzle[dest_lane] = if value.ty.lanes() == 1 {
                0
            } else {
                value_lane as u8
            };
        }
        self.emit(
            Instr::new(Op::Mov)
                .dst(lv.regs[0], lv.mask)
                .a(Src::swz(value.regs[0], swizzle)),
            expr.span,
        )?;
        Ok(())
    }

    fn read_lvalue(&mut self, expr: &Expr) -> SResult<Val> {
        let lv = self.resolve_lvalue(expr)?;
        let result = self.alloc_val(lv.ty, expr.span)?;
        if lv.ty.matrix_size().is_some() {
            let n = lv.ty.matrix_size().unwrap_or(0);
            for i in 0..n {
                self.emit(
                    Instr::new(Op::Mov)
                        .dst(result.regs[i], mask_lanes(n))
                        .a(Src::reg(lv.regs[i])),
                    expr.span,
                )?;
            }
        } else {
            self.emit(
                Instr::new(Op::Mov)
                    .dst(result.regs[0], mask_for(lv.ty))
                    .a(Src::swz(
                        lv.regs[0],
                        [
                            lv.lanes[0] as u8,
                            lv.lanes[1] as u8,
                            lv.lanes[2] as u8,
                            lv.lanes[3] as u8,
                        ],
                    )),
                expr.span,
            )?;
        }
        Ok(result)
    }
}

struct Lvalue {
    regs: [u8; 4],
    ty: Type,
    /// For each lane of the value (in order), the physical register lane.
    lanes: [usize; 4],
    /// Destination lane mask for writes into `regs[0]`.
    mask: u8,
}

fn swizzle_result_type(base: Type, len: usize) -> Option<Type> {
    if base.lanes() < 2 {
        return None;
    }
    match len {
        1 => Some(Type::Float),
        2 => Some(Type::Vec2),
        3 => Some(Type::Vec3),
        4 => Some(Type::Vec4),
        _ => None,
    }
}

fn val_count(ty: Type) -> usize {
    ty.matrix_size().unwrap_or(if ty == Type::Void { 0 } else { 1 })
}

fn mask_for(ty: Type) -> u8 {
    if ty == Type::Bool {
        return MASK_X;
    }
    match ty.lanes() {
        1 => MASK_X,
        2 => MASK_XY,
        3 => MASK_XYZ,
        4 => MASK_ALL,
        _ => MASK_X,
    }
}

fn mask_lanes(n: usize) -> u8 {
    match n {
        1 => MASK_X,
        2 => MASK_XY,
        3 => MASK_XYZ,
        4 => MASK_ALL,
        _ => MASK_ALL,
    }
}

fn broadcast_src(val: Val, target: Type) -> Src {
    if target.lanes() > 1 && val.ty.lanes() == 1 {
        Src::swz(val.regs[0], [0, 0, 0, 0])
    } else if target.lanes() == 1 {
        Src::swz(val.regs[0], [0, 0, 0, 0])
    } else {
        Src::reg(val.regs[0])
    }
}

fn field_lanes(field: &str) -> Option<Vec<usize>> {
    if field.is_empty() || field.len() > 4 {
        return None;
    }
    let mut lanes = Vec::new();
    for c in field.chars() {
        lanes.push(match c {
            'x' | 'r' | 's' => 0,
            'y' | 'g' | 't' => 1,
            'z' | 'b' | 'p' => 2,
            'w' | 'a' | 'q' => 3,
            _ => return None,
        });
    }
    Some(lanes)
}

fn const_index(expr: &Expr) -> Option<usize> {
    match &expr.kind {
        ExprKind::IntLit(v) if *v >= 0 => Some(*v as usize),
        _ => None,
    }
}

fn default_span() -> crate::ast::Span {
    // Generated prologue instructions are attributed to line 1. Diagnostics
    // that matter to users carry the originating expression span.
    crate::ast::Span { line: 1, col: 1 }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;
    use crate::types::analyze;
    use photon_gpu::{execute, Execution, Inputs, Limits, NoTextures, TextureSource};
    use photon_math::Vec4;

    fn build(stage: Stage, src: &str) -> (Analyzed, StageLayout, Program) {
        let analyzed = analyze(parse(stage, src).unwrap()).unwrap();
        let layout = StageLayout::auto(&analyzed);
        let program = generate(&analyzed, &layout).unwrap();
        (analyzed, layout, program)
    }

    fn run(
        program: &Program,
        values: &[Vec4],
        uniforms: &[Vec4],
        textures: &dyn TextureSource,
    ) -> Execution {
        let inputs = Inputs {
            values,
            uniforms,
            textures,
        };
        execute(program, &inputs, Limits::default()).unwrap()
    }

    struct TestTexture;

    impl TextureSource for TestTexture {
        fn sample(&self, _sampler: u16, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
            match lod {
                Some(level) => [level, u, v, 1.0],
                None => [u, v, 0.5, 1.0],
            }
        }
    }

    #[test]
    fn vertex_transform_and_varying() {
        let src = r#"
            attribute vec3 a_position;
            attribute vec2 a_uv;
            uniform mat4 u_mvp;
            varying vec2 v_uv;
            void main() {
                v_uv = a_uv;
                gl_Position = u_mvp * vec4(a_position, 1.0);
            }
        "#;
        let (_, layout, program) = build(Stage::Vertex, src);
        assert_eq!(layout.varying_slots["v_uv"], 1);
        let mut values = vec![Vec4::ZERO; 16];
        values[0] = Vec4::new(1.0, 2.0, 3.0, 0.0);
        values[2] = Vec4::new(0.25, 0.75, 0.0, 0.0);
        let uniforms = vec![
            Vec4::new(2.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 3.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 4.0, 0.0),
            Vec4::new(5.0, 6.0, 7.0, 1.0),
        ];
        let out = run(&program, &values, &uniforms, &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(7.0, 12.0, 19.0, 1.0)));
        assert_eq!(out.output(1), Some(Vec4::new(0.25, 0.75, 0.0, 0.0)));
    }

    #[test]
    fn fragment_texture_and_swizzle_arithmetic() {
        let src = r#"
            uniform sampler2D u_tex;
            uniform vec4 u_tint;
            varying vec2 v_uv;
            void main() {
                vec4 t = texture(u_tex, v_uv);
                gl_FragColor = vec4(t.rgb * u_tint.rgb, t.a);
            }
        "#;
        let (_, layout, program) = build(Stage::Fragment, src);
        let slot = layout.varying_slots["v_uv"];
        let mut values = vec![Vec4::ZERO; 16];
        values[slot as usize] = Vec4::new(0.25, 0.5, 0.0, 0.0);
        values[15] = Vec4::new(3.5, 4.5, 0.0, 1.0);
        let uniforms = vec![Vec4::new(1.0, 0.5, 2.0, 0.0)];
        let out = run(&program, &values, &uniforms, &TestTexture);
        assert_eq!(out.texture_samples, 1);
        let color = out.output(0).unwrap();
        assert_eq!(color, Vec4::new(0.25, 0.25, 1.0, 1.0));
    }

    #[test]
    fn loops_and_function_inlining() {
        let src = r#"
            float shade(float x) { return x * x + 1.0; }
            void main() {
                float s = 0.0;
                for (int i = 0; i < 4; i++) { s += shade(float(i)); }
                if (gl_FragCoord.x > 10.0) { s += 100.0; } else { s *= 0.5; }
                gl_FragColor = vec4(s, s, s, 1.0);
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let mut values = vec![Vec4::ZERO; 16];
        values[15] = Vec4::new(20.0, 0.0, 0.0, 1.0);
        let out = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(118.0, 118.0, 118.0, 1.0)));

        values[15] = Vec4::new(0.0, 0.0, 0.0, 1.0);
        let out = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(9.0, 9.0, 9.0, 1.0)));
    }

    #[test]
    fn swizzle_assignments_and_chained_reads() {
        let src = r#"
            void main() {
                vec4 c = vec4(0.0);
                c.yz = vec2(2.0, 3.0);
                c.x = c.z;
                vec2 d = vec4(1.0, 2.0, 3.0, 4.0).wzyx.xy;
                gl_FragColor = vec4(c.xyz + vec3(d, 0.0), c.w);
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let values = vec![Vec4::ZERO; 16];
        let out = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(7.0, 5.0, 3.0, 0.0)));
    }

    #[test]
    fn matrix_chain() {
        let src = r#"
            void main() {
                mat2 a = mat2(vec2(1.0, 2.0), vec2(3.0, 4.0));
                mat2 b = mat2(vec2(5.0, 6.0), vec2(7.0, 8.0));
                vec2 v = a * b * vec2(1.0, 1.0);
                gl_FragColor = vec4(v, 0.0, 1.0);
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let values = vec![Vec4::ZERO; 16];
        let out = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(54.0, 80.0, 0.0, 1.0)));
    }

    #[test]
    fn fragment_discard() {
        let src = r#"
            void main() {
                if (gl_FragCoord.x < 0.5) { discard; }
                gl_FragColor = vec4(1.0);
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let mut values = vec![Vec4::ZERO; 16];
        values[15] = Vec4::new(0.0, 0.0, 0.0, 1.0);
        let out = run(&program, &values, &[], &NoTextures);
        assert!(out.discarded);
        values[15] = Vec4::new(1.0, 0.0, 0.0, 1.0);
        let out = run(&program, &values, &[], &NoTextures);
        assert!(!out.discarded);
        assert_eq!(out.output(0), Some(Vec4::new(1.0, 1.0, 1.0, 1.0)));
    }

    #[test]
    fn texture_lod_uses_z_lane() {
        let src = r#"
            uniform sampler2D u_tex;
            varying vec2 v_uv;
            void main() {
                gl_FragColor = textureLod(u_tex, v_uv, 2.5);
            }
        "#;
        let (_, layout, program) = build(Stage::Fragment, src);
        let slot = layout.varying_slots["v_uv"];
        let mut values = vec![Vec4::ZERO; 16];
        values[slot as usize] = Vec4::new(0.25, 0.75, 0.0, 0.0);
        let out = run(&program, &values, &[], &TestTexture);
        assert_eq!(out.output(0), Some(Vec4::new(2.5, 0.25, 0.75, 1.0)));
    }

    #[test]
    fn builtin_math_values() {
        let src = r#"
            void main() {
                vec3 a = vec3(3.0, 0.0, 4.0);
                float len = length(a);
                vec3 n = normalize(a);
                float d = dot(n, vec3(0.0, 0.0, 1.0));
                gl_FragColor = vec4(len, d, clamp(5.0, 0.0, 2.0), step(0.5, 0.25));
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let values = vec![Vec4::ZERO; 16];
        let out = run(&program, &values, &[], &NoTextures);
        let color = out.output(0).unwrap();
        assert!((color.x - 5.0).abs() < 1e-6);
        assert!((color.y - 0.8).abs() < 1e-5);
        assert_eq!(color.z, 2.0);
        assert_eq!(color.w, 0.0);
    }

    #[test]
    fn uninitialized_locals_are_deterministic_zero() {
        let src = r#"
            void main() {
                float x;
                vec4 c;
                {
                    vec3 reused;
                    reused = vec3(9.0);
                    x = reused.x;
                }
                gl_FragColor = c + vec4(x);
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let values = vec![Vec4::ZERO; 16];
        let out = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(9.0, 9.0, 9.0, 9.0)));
        let out2 = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), out2.output(0));
    }

    #[test]
    fn swizzle_assignment_permutation() {
        let src = r#"
            void main() {
                vec4 c = vec4(1.0, 2.0, 3.0, 4.0);
                c.xy = c.yx;
                gl_FragColor = c;
            }
        "#;
        let (_, _, program) = build(Stage::Fragment, src);
        let values = vec![Vec4::ZERO; 16];
        let out = run(&program, &values, &[], &NoTextures);
        assert_eq!(out.output(0), Some(Vec4::new(2.0, 1.0, 3.0, 4.0)));
    }
}
