//! Shader semantic analysis and type checking.
//!
//! The checker builds global metadata (uniform slots, samplers, attributes,
//! varyings), annotates every expression with its type, validates lvalues and
//! control flow, enforces stage restrictions, rejects recursion, and records the
//! outputs each stage must write.
//!
//! It is deliberately strict: implicit conversions are limited to int→float.

use std::collections::{BTreeMap, BTreeSet};

use photon_gpu::Stage;

use crate::ast::{
    BinOp, Expr, ExprKind, Function, GlobalDecl, ProgramAst, Qualifier, Span, Stmt, StmtKind, Type,
    UnOp,
};
use crate::error::{SResult, ShaderError};

/// Maximum functions per stage.
pub const MAX_FUNCTIONS: usize = 32;
/// Maximum parameters per function.
pub const MAX_PARAMS: usize = 8;
/// Maximum varyings.
pub const MAX_VARYINGS: usize = 8;
/// Maximum samplers.
pub const MAX_SAMPLERS: usize = 16;
/// Maximum uniform vec4 slots per stage.
pub const MAX_UNIFORM_SLOTS: usize = 64;
/// Maximum checked expression/statement nodes.
pub const MAX_NODES: usize = 200_000;

/// Fixed attribute layout. Photon's vertex format is fixed on purpose.
pub const ATTRIBUTES: [(&str, Type, u8); 4] = [
    ("a_position", Type::Vec3, 0),
    ("a_normal", Type::Vec3, 1),
    ("a_uv", Type::Vec2, 2),
    ("a_color", Type::Vec4, 3),
];

/// Metadata for one uniform.
#[derive(Clone, Debug, PartialEq)]
pub struct UniformMeta {
    /// Source name.
    pub name: String,
    /// Declared type.
    pub ty: Type,
    /// Stage-local vec4 slot.
    pub slot: usize,
}

/// Metadata for one varying.
#[derive(Clone, Debug, PartialEq)]
pub struct VaryingMeta {
    /// Source name.
    pub name: String,
    /// Declared type.
    pub ty: Type,
    /// Declaration index.
    pub index: usize,
}

/// Metadata for one attribute.
#[derive(Clone, Debug, PartialEq)]
pub struct AttributeMeta {
    /// Source name.
    pub name: String,
    /// Declared type.
    pub ty: Type,
    /// Vertex fetch slot.
    pub slot: u8,
}

/// A global declaration plus resolved layout.
#[derive(Clone, Debug)]
pub struct GlobalInfo {
    pub qualifier: Qualifier,
    pub ty: Type,
    pub name: String,
    pub init: Option<Expr>,
    pub span: Span,
    pub decl_index: usize,
    pub attribute_slot: Option<u8>,
    pub varying_index: Option<usize>,
    pub sampler_index: Option<u16>,
    pub uniform_slot: Option<usize>,
}

/// A type-checked shader.
#[derive(Clone, Debug)]
pub struct Analyzed {
    /// Stage.
    pub stage: Stage,
    /// Parsed source.
    pub ast: ProgramAst,
    /// Globals by name.
    pub globals: BTreeMap<String, GlobalInfo>,
    /// Uniforms in declaration order.
    pub uniforms: Vec<UniformMeta>,
    /// Varyings in declaration order.
    pub varyings: Vec<VaryingMeta>,
    /// Attributes in declaration order.
    pub attributes: Vec<AttributeMeta>,
    /// Sampler uniform names in declaration order.
    pub samplers: Vec<String>,
    /// Annotated expression types.
    pub expr_types: BTreeMap<u32, Type>,
    /// Number of checked nodes.
    pub node_count: usize,
}

impl Analyzed {
    /// Type recorded for an expression.
    pub fn type_of(&self, expr: &Expr) -> Type {
        self.expr_types
            .get(&expr.id)
            .copied()
            .unwrap_or(Type::Void)
    }

    /// Stage-local uniform slot for a name.
    pub fn uniform_slot(&self, name: &str) -> Option<usize> {
        self.uniforms
            .iter()
            .find(|u| u.name == name)
            .map(|u| u.slot)
    }

    /// Sampler index for a uniform name.
    pub fn sampler_index(&self, name: &str) -> Option<u16> {
        self.globals
            .get(name)
            .and_then(|g| g.sampler_index)
    }

    /// Whether this stage declares the varying.
    pub fn varying(&self, name: &str) -> Option<&VaryingMeta> {
        self.varyings.iter().find(|v| v.name == name)
    }
}

#[derive(Clone, Debug)]
struct FunctionSig {
    return_type: Type,
    params: Vec<Type>,
}

struct Checker {
    stage: Stage,
    globals: BTreeMap<String, GlobalInfo>,
    functions: BTreeMap<String, FunctionSig>,
    expr_types: BTreeMap<u32, Type>,
    scopes: Vec<BTreeMap<String, Type>>,
    loop_depth: usize,
    current_return: Type,
    current_function: String,
    node_count: usize,
    calls: Vec<(String, String, Span)>,
    checking_const: Option<usize>,
}

/// Analyze a parsed shader.
pub fn analyze(ast: ProgramAst) -> SResult<Analyzed> {
    let stage = ast.stage;
    let mut checker = Checker {
        stage,
        globals: BTreeMap::new(),
        functions: BTreeMap::new(),
        expr_types: BTreeMap::new(),
        scopes: Vec::new(),
        loop_depth: 0,
        current_return: Type::Void,
        current_function: String::new(),
        node_count: 0,
        calls: Vec::new(),
        checking_const: None,
    };
    checker.register_globals(&ast.globals)?;
    checker.register_functions(&ast.functions)?;

    // Constant initializers are checked in declaration order so forward
    // references and non-constant dependencies are rejected.
    for (index, global) in ast.globals.iter().enumerate() {
        if global.qualifier == Qualifier::Const {
            let init = global.init.clone().ok_or_else(|| {
                checker.err(global.span, format!("const `{}` requires an initializer", global.name))
            })?;
            checker.checking_const = Some(index);
            let ty = checker.check_expr(&init)?;
            checker.checking_const = None;
            if !assignable(ty, global.ty) {
                return Err(checker.err(
                    global.span,
                    format!(
                        "const `{}` is declared {}, but its initializer is {}",
                        global.name, global.ty, ty
                    ),
                ));
            }
        }
    }

    for function in ast.functions.iter() {
        checker.check_function(function)?;
    }
    checker.check_recursion()?;
    checker.check_outputs(&ast.functions)?;

    let mut uniforms = Vec::new();
    let mut varyings = Vec::new();
    let mut attributes = Vec::new();
    let mut samplers = Vec::new();
    let mut ordered: Vec<_> = checker.globals.values().cloned().collect();
    ordered.sort_by_key(|g| g.decl_index);
    for global in &ordered {
        match global.qualifier {
            Qualifier::Uniform => {
                if global.ty == Type::Sampler2D {
                    samplers.push(global.name.clone());
                } else if let Some(slot) = global.uniform_slot {
                    uniforms.push(UniformMeta {
                        name: global.name.clone(),
                        ty: global.ty,
                        slot,
                    });
                }
            }
            Qualifier::Varying => {
                if let Some(index) = global.varying_index {
                    varyings.push(VaryingMeta {
                        name: global.name.clone(),
                        ty: global.ty,
                        index,
                    });
                }
            }
            Qualifier::Attribute => {
                if let Some(slot) = global.attribute_slot {
                    attributes.push(AttributeMeta {
                        name: global.name.clone(),
                        ty: global.ty,
                        slot,
                    });
                }
            }
            Qualifier::Const => {}
        }
    }

    Ok(Analyzed {
        stage,
        ast,
        globals: checker.globals,
        uniforms,
        varyings,
        attributes,
        samplers,
        expr_types: checker.expr_types,
        node_count: checker.node_count,
    })
}

impl Checker {
    fn err(&self, span: Span, message: impl Into<String>) -> ShaderError {
        ShaderError::new(self.stage, span.line, span.col, message)
    }

    fn bump(&mut self, span: Span) -> SResult<()> {
        self.node_count += 1;
        if self.node_count > MAX_NODES {
            return Err(self.err(span, "shader is too complex"));
        }
        Ok(())
    }

    fn register_globals(&mut self, globals: &[GlobalDecl]) -> SResult<()> {
        let mut varyings = 0usize;
        let mut samplers = 0u16;
        let mut uniform_slots = 0usize;
        let mut attributes = 0usize;
        for (index, global) in globals.iter().enumerate() {
            if self.globals.contains_key(&global.name) {
                return Err(self.err(
                    global.span,
                    format!("duplicate global `{}`", global.name),
                ));
            }
            if global.ty == Type::Void {
                return Err(self.err(global.span, "a global cannot have type void"));
            }
            if let Some(init) = &global.init {
                if global.qualifier != Qualifier::Const {
                    return Err(self.err(
                        init.span,
                        format!(
                            "{} `{}` cannot have an initializer",
                            global.qualifier.name(),
                            global.name
                        ),
                    ));
                }
            }
            let mut info = GlobalInfo {
                qualifier: global.qualifier,
                ty: global.ty,
                name: global.name.clone(),
                init: global.init.clone(),
                span: global.span,
                decl_index: index,
                attribute_slot: None,
                varying_index: None,
                sampler_index: None,
                uniform_slot: None,
            };
            match global.qualifier {
                Qualifier::Const => {
                    if global.ty == Type::Sampler2D {
                        return Err(self.err(global.span, "const samplers are not supported"));
                    }
                }
                Qualifier::Uniform => {
                    if global.ty == Type::Sampler2D {
                        if samplers as usize >= MAX_SAMPLERS {
                            return Err(self.err(
                                global.span,
                                format!("at most {MAX_SAMPLERS} samplers are supported"),
                            ));
                        }
                        info.sampler_index = Some(samplers);
                        samplers += 1;
                    } else {
                        let columns = uniform_columns(global.ty).ok_or_else(|| {
                            self.err(
                                global.span,
                                format!("{} is not a valid uniform type", global.ty),
                            )
                        })?;
                        if uniform_slots + columns > MAX_UNIFORM_SLOTS {
                            return Err(self.err(
                                global.span,
                                format!(
                                    "uniform block exceeds {MAX_UNIFORM_SLOTS} vec4 slots"
                                ),
                            ));
                        }
                        info.uniform_slot = Some(uniform_slots);
                        uniform_slots += columns;
                    }
                }
                Qualifier::Attribute => {
                    if self.stage != Stage::Vertex {
                        return Err(self.err(
                            global.span,
                            "attributes are only available in vertex shaders",
                        ));
                    }
                    let (_, expected_ty, slot) = ATTRIBUTES
                        .iter()
                        .find(|(name, _, _)| *name == global.name)
                        .ok_or_else(|| {
                            self.err(
                                global.span,
                                format!(
                                    "unknown attribute `{}`; use a_position, a_normal, a_uv or a_color",
                                    global.name
                                ),
                            )
                        })?;
                    if global.ty != *expected_ty {
                        return Err(self.err(
                            global.span,
                            format!(
                                "attribute `{}` must be {} ({} given)",
                                global.name, expected_ty, global.ty
                            ),
                        ));
                    }
                    info.attribute_slot = Some(*slot);
                    attributes += 1;
                }
                Qualifier::Varying => {
                    if !matches!(
                        global.ty,
                        Type::Float | Type::Vec2 | Type::Vec3 | Type::Vec4
                    ) {
                        return Err(self.err(
                            global.span,
                            "varyings must be float, vec2, vec3 or vec4",
                        ));
                    }
                    if varyings >= MAX_VARYINGS {
                        return Err(self.err(
                            global.span,
                            format!("at most {MAX_VARYINGS} varyings are supported"),
                        ));
                    }
                    info.varying_index = Some(varyings);
                    varyings += 1;
                }
            }
            self.globals.insert(global.name.clone(), info);
        }
        if attributes > ATTRIBUTES.len() {
            return Err(self.err(
                Span { line: 1, col: 1 },
                "too many attributes",
            ));
        }
        Ok(())
    }

    fn register_functions(&mut self, functions: &[Function]) -> SResult<()> {
        if functions.len() > MAX_FUNCTIONS {
            return Err(self.err(
                Span { line: 1, col: 1 },
                format!("at most {MAX_FUNCTIONS} functions are supported"),
            ));
        }
        for function in functions {
            if is_builtin_name(&function.name) {
                return Err(self.err(
                    function.span,
                    format!("function `{}` shadows a builtin", function.name),
                ));
            }
            if function.name == "main" {
                if function.return_type != Type::Void || !function.params.is_empty() {
                    return Err(self.err(
                        function.span,
                        "main must be declared `void main()`",
                    ));
                }
            }
            if function.params.len() > MAX_PARAMS {
                return Err(self.err(
                    function.span,
                    format!("at most {MAX_PARAMS} parameters are supported"),
                ));
            }
            let mut names = BTreeSet::new();
            for param in &function.params {
                if param.ty == Type::Void {
                    return Err(self.err(param.span, "a parameter cannot have type void"));
                }
                if param.ty == Type::Sampler2D {
                    return Err(self.err(
                        param.span,
                        "sampler parameters are not supported; sample a uniform directly",
                    ));
                }
                if !names.insert(param.name.clone()) {
                    return Err(self.err(
                        param.span,
                        format!("duplicate parameter `{}`", param.name),
                    ));
                }
            }
            if function.return_type == Type::Sampler2D {
                return Err(self.err(
                    function.span,
                    "functions cannot return sampler2D",
                ));
            }
            if self.functions.contains_key(&function.name) {
                return Err(self.err(
                    function.span,
                    format!("duplicate function `{}`", function.name),
                ));
            }
            self.functions.insert(
                function.name.clone(),
                FunctionSig {
                    return_type: function.return_type,
                    params: function.params.iter().map(|p| p.ty).collect(),
                },
            );
        }
        if !self.functions.contains_key("main") {
            return Err(self.err(Span { line: 1, col: 1 }, "missing `void main()`"));
        }
        Ok(())
    }

    fn check_function(&mut self, function: &Function) -> SResult<()> {
        self.current_function = function.name.clone();
        self.current_return = function.return_type;
        self.scopes.clear();
        self.scopes.push(BTreeMap::new());
        for param in &function.params {
            self.scopes[0].insert(param.name.clone(), param.ty);
        }
        self.check_stmt(&function.body)?;
        if function.return_type != Type::Void && !always_returns(&function.body) {
            return Err(self.err(
                function.span,
                format!(
                    "function `{}` may not return a {} on all paths",
                    function.name, function.return_type
                ),
            ));
        }
        self.scopes.clear();
        Ok(())
    }

    fn check_outputs(&self, functions: &[Function]) -> SResult<()> {
        let mut written = BTreeSet::new();
        for function in functions {
            collect_assignments(&function.body, &mut written);
        }
        match self.stage {
            Stage::Vertex => {
                if !written.contains("gl_Position") {
                    return Err(self.err(
                        Span { line: 1, col: 1 },
                        "vertex shader never writes gl_Position",
                    ));
                }
            }
            Stage::Fragment => {
                if !written.contains("gl_FragColor") {
                    return Err(self.err(
                        Span { line: 1, col: 1 },
                        "fragment shader never writes gl_FragColor",
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_recursion(&self) -> SResult<()> {
        let mut graph: BTreeMap<String, Vec<(String, Span)>> = BTreeMap::new();
        for (from, to, span) in &self.calls {
            if self.functions.contains_key(to) {
                graph.entry(from.clone()).or_default().push((to.clone(), *span));
            }
        }
        let mut visiting = BTreeSet::new();
        let mut done = BTreeSet::new();
        fn dfs(
            checker: &Checker,
            node: &str,
            graph: &BTreeMap<String, Vec<(String, Span)>>,
            visiting: &mut BTreeSet<String>,
            done: &mut BTreeSet<String>,
        ) -> SResult<()> {
            if done.contains(node) {
                return Ok(());
            }
            visiting.insert(node.to_string());
            if let Some(edges) = graph.get(node) {
                for (to, span) in edges {
                    if visiting.contains(to) {
                        return Err(checker.err(
                            *span,
                            format!("recursion detected: `{node}` calls `{to}`"),
                        ));
                    }
                    dfs(checker, to, graph, visiting, done)?;
                }
            }
            visiting.remove(node);
            done.insert(node.to_string());
            Ok(())
        }
        for name in self.functions.keys() {
            if !done.contains(name) {
                dfs(self, name, &graph, &mut visiting, &mut done)?;
            }
        }
        Ok(())
    }

    fn lookup_var(&mut self, name: &str, span: Span) -> SResult<VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(ty) = scope.get(name) {
                return Ok(VarInfo { ty: *ty });
            }
        }
        if let Some(global) = self.globals.get(name).cloned() {
            if let Some(current) = self.checking_const {
                if global.qualifier != Qualifier::Const || global.decl_index >= current {
                    return Err(self.err(
                        span,
                        format!(
                            "const initializer cannot depend on `{name}`; only earlier constants are allowed"
                        ),
                    ));
                }
            }
            return Ok(VarInfo { ty: global.ty });
        }
        if self.checking_const.is_some() {
            if name.starts_with("gl_") {
                return Err(self.err(span, "const initializers cannot use builtins"));
            }
            return Err(self.err(span, format!("unknown constant `{name}`")));
        }
        match (self.stage, name) {
            (Stage::Vertex, "gl_Position") => Ok(VarInfo { ty: Type::Vec4 }),
            (Stage::Fragment, "gl_FragColor") => Ok(VarInfo { ty: Type::Vec4 }),
            (Stage::Fragment, "gl_FragCoord") => Ok(VarInfo { ty: Type::Vec4 }),
            (Stage::Vertex, "gl_FragColor") | (Stage::Vertex, "gl_FragCoord") => {
                Err(self.err(span, format!("`{name}` is not available in a vertex shader")))
            }
            (Stage::Fragment, "gl_Position") => {
                Err(self.err(span, "`gl_Position` is not available in a fragment shader"))
            }
            _ => Err(self.err(span, format!("unknown variable `{name}`"))),
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> SResult<()> {
        self.bump(stmt.span)?;
        match &stmt.kind {
            StmtKind::Empty => Ok(()),
            StmtKind::Decl { ty, name, init } => {
                if *ty == Type::Void {
                    return Err(self.err(stmt.span, "a variable cannot have type void"));
                }
                if *ty == Type::Sampler2D {
                    return Err(self.err(
                        stmt.span,
                        "local sampler variables are not supported",
                    ));
                }
                if let Some(init) = init {
                    let init_ty = self.check_expr(init)?;
                    if !assignable(init_ty, *ty) {
                        return Err(self.err(
                            init.span,
                            format!("cannot initialize {ty} with {init_ty}"),
                        ));
                    }
                }
                let scope = self.scopes.last_mut().expect("scope stack");
                if scope.contains_key(name) {
                    return Err(self.err(
                        stmt.span,
                        format!("duplicate local variable `{name}`"),
                    ));
                }
                scope.insert(name.clone(), *ty);
                Ok(())
            }
            StmtKind::Expr(expr) => {
                self.check_expr(expr)?;
                Ok(())
            }
            StmtKind::Block(body) => {
                self.scopes.push(BTreeMap::new());
                for stmt in body {
                    if let Err(e) = self.check_stmt(stmt) {
                        self.scopes.pop();
                        return Err(e);
                    }
                }
                self.scopes.pop();
                Ok(())
            }
            StmtKind::If {
                cond,
                then,
                otherwise,
            } => {
                let ty = self.check_expr(cond)?;
                if ty != Type::Bool {
                    return Err(self.err(cond.span, format!("if condition must be bool, not {ty}")));
                }
                self.check_stmt(then)?;
                if let Some(otherwise) = otherwise {
                    self.check_stmt(otherwise)?;
                }
                Ok(())
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                self.scopes.push(BTreeMap::new());
                let result = (|| {
                    if let Some(init) = init {
                        self.check_stmt(init)?;
                    }
                    if let Some(cond) = cond {
                        let ty = self.check_expr(cond)?;
                        if ty != Type::Bool {
                            return Err(self.err(
                                cond.span,
                                format!("for condition must be bool, not {ty}"),
                            ));
                        }
                    }
                    if let Some(step) = step {
                        self.check_expr(step)?;
                    }
                    self.loop_depth += 1;
                    let body_result = self.check_stmt(body);
                    self.loop_depth -= 1;
                    body_result
                })();
                self.scopes.pop();
                result
            }
            StmtKind::While { cond, body } => {
                let ty = self.check_expr(cond)?;
                if ty != Type::Bool {
                    return Err(self.err(
                        cond.span,
                        format!("while condition must be bool, not {ty}"),
                    ));
                }
                self.loop_depth += 1;
                let result = self.check_stmt(body);
                self.loop_depth -= 1;
                result
            }
            StmtKind::Return(value) => {
                match (self.current_return, value) {
                    (Type::Void, Some(expr)) => {
                        return Err(self.err(
                            expr.span,
                            "void function cannot return a value",
                        ));
                    }
                    (Type::Void, None) => Ok(()),
                    (ret, Some(expr)) => {
                        let ty = self.check_expr(expr)?;
                        if !assignable(ty, ret) {
                            return Err(self.err(
                                expr.span,
                                format!(
                                    "function returns {ret}, but this return value is {ty}"
                                ),
                            ));
                        }
                        Ok(())
                    }
                    (ret, None) => Err(self.err(
                        stmt.span,
                        format!("function must return a value of type {ret}"),
                    )),
                }
            }
            StmtKind::Discard => {
                if self.stage != Stage::Fragment {
                    return Err(self.err(stmt.span, "discard is only valid in a fragment shader"));
                }
                Ok(())
            }
            StmtKind::Break => {
                if self.loop_depth == 0 {
                    Err(self.err(stmt.span, "break is only valid inside a loop"))
                } else {
                    Ok(())
                }
            }
            StmtKind::Continue => {
                if self.loop_depth == 0 {
                    Err(self.err(stmt.span, "continue is only valid inside a loop"))
                } else {
                    Ok(())
                }
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> SResult<Type> {
        self.bump(expr.span)?;
        let ty = match &expr.kind {
            ExprKind::FloatLit(_) => Type::Float,
            ExprKind::IntLit(_) => Type::Int,
            ExprKind::BoolLit(_) => Type::Bool,
            ExprKind::Ident(name) => {
                let info = self.lookup_var(name, expr.span)?;
                info.ty
            }
            ExprKind::Field(base, field) => {
                let base_ty = self.check_expr(base)?;
                swizzle_type(base_ty, field)
                    .ok_or_else(|| self.err(expr.span, format!("cannot swizzle {base_ty} with `.{field}`")))?
            }
            ExprKind::Index(base, index) => {
                let base_ty = self.check_expr(base)?;
                let index_value = const_index(index).ok_or_else(|| {
                    self.err(
                        index.span,
                        "indices must be constant non-negative integer literals",
                    )
                })?;
                match base_ty {
                    Type::Vec2 | Type::Vec3 | Type::Vec4 => {
                        if index_value >= base_ty.lanes() {
                            return Err(self.err(
                                index.span,
                                format!("index {index_value} is out of range for {base_ty}"),
                            ));
                        }
                        Type::Float
                    }
                    Type::Mat2 | Type::Mat3 | Type::Mat4 => {
                        let n = base_ty.matrix_size().unwrap();
                        if index_value >= n {
                            return Err(self.err(
                                index.span,
                                format!("column {index_value} is out of range for {base_ty}"),
                            ));
                        }
                        Type::vector(n).unwrap()
                    }
                    _ => {
                        return Err(self.err(
                            expr.span,
                            format!("cannot index {base_ty}"),
                        ));
                    }
                }
            }
            ExprKind::Unary(op, inner) => {
                let ty = self.check_expr(inner)?;
                match op {
                    UnOp::Not => {
                        if ty != Type::Bool {
                            return Err(self.err(
                                expr.span,
                                format!("operator ! expects bool, not {ty}"),
                            ));
                        }
                        Type::Bool
                    }
                    UnOp::Neg => {
                        if !(ty.is_numeric() || ty.matrix_size().is_some()) {
                            return Err(self.err(
                                expr.span,
                                format!("unary - expects a number, not {ty}"),
                            ));
                        }
                        ty
                    }
                }
            }
            ExprKind::Binary(op, a, b) => {
                let at = self.check_expr(a)?;
                let bt = self.check_expr(b)?;
                self.binary_type(*op, at, bt, expr.span, a.span)?
            }
            ExprKind::Assign(lhs, rhs) => {
                let lt = self.check_expr(lhs)?;
                let rt = self.check_expr(rhs)?;
                self.check_lvalue(lhs)?;
                if !lvalue_writable(self, lhs)? {
                    return Err(self.err(lhs.span, "left side of assignment is read-only"));
                }
                if !assignable_with_broadcast(rt, lt, is_swizzle_assign(lhs)) {
                    return Err(self.err(
                        rhs.span,
                        format!("cannot assign {rt} to {lt}"),
                    ));
                }
                if let ExprKind::Field(_, swz) = &lhs.kind {
                    let mut seen = [false; 4];
                    for c in swz.chars() {
                        if let Some(lane) = swizzle_lane(c) {
                            if seen[lane as usize] {
                                return Err(self.err(
                                    lhs.span,
                                    "duplicate components in assignment swizzle",
                                ));
                            }
                            seen[lane as usize] = true;
                        }
                    }
                }
                lt
            }
            ExprKind::Ternary(cond, a, b) => {
                let ct = self.check_expr(cond)?;
                if ct != Type::Bool {
                    return Err(self.err(
                        cond.span,
                        format!("ternary condition must be bool, not {ct}"),
                    ));
                }
                let at = self.check_expr(a)?;
                let bt = self.check_expr(b)?;
                common_type(at, bt).ok_or_else(|| {
                    self.err(
                        expr.span,
                        format!("ternary branches have incompatible types {at} and {bt}"),
                    )
                })?
            }
            ExprKind::Constructor(ty, args) => self.constructor_type(*ty, args, expr.span)?,
            ExprKind::Call(name, args) => self.call_type(name, args, expr.span)?,
        };
        self.expr_types.insert(expr.id, ty);
        Ok(ty)
    }

    fn binary_type(
        &self,
        op: BinOp,
        a: Type,
        b: Type,
        span: Span,
        rhs_span: Span,
    ) -> SResult<Type> {
        use BinOp::*;
        match op {
            And | Or => {
                if a != Type::Bool || b != Type::Bool {
                    return Err(self.err(
                        span,
                        format!("operator {} expects bool operands, not {a} and {b}", op.symbol()),
                    ));
                }
                Ok(Type::Bool)
            }
            Lt | Le | Gt | Ge => {
                if !a.is_numeric() || !b.is_numeric() || a.lanes() != b.lanes() {
                    return Err(self.err(
                        span,
                        format!(
                            "operator {} expects matching scalar numbers, not {a} and {b}",
                            op.symbol()
                        ),
                    ));
                }
                if a.lanes() != 1 || b.lanes() != 1 {
                    return Err(self.err(
                        span,
                        "vector comparisons are not supported; compare a dot product or component",
                    ));
                }
                Ok(Type::Bool)
            }
            Eq | Ne => {
                if a != b {
                    return Err(self.err(
                        span,
                        format!("operator {} expects matching types, not {a} and {b}", op.symbol()),
                    ));
                }
                if !(a.is_numeric() || a == Type::Bool) || a.lanes() != 1 {
                    return Err(self.err(
                        span,
                        "equality is only supported for scalar values",
                    ));
                }
                Ok(Type::Bool)
            }
            Add | Sub | Mul | Div => self.arithmetic_type(op, a, b, span, rhs_span),
        }
    }

    fn arithmetic_type(
        &self,
        op: BinOp,
        a: Type,
        b: Type,
        span: Span,
        _rhs_span: Span,
    ) -> SResult<Type> {
        use BinOp::*;
        let am = a.matrix_size();
        let bm = b.matrix_size();
        if am.is_some() || bm.is_some() {
            match (am, bm, op) {
                (Some(n), Some(m), Add | Sub) if n == m => Ok(a),
                (Some(n), Some(m), Mul) if n == m => Ok(a),
                (Some(n), None, Mul) if b.lanes() == n => Type::vector(n).ok_or_else(|| {
                    self.err(span, "unsupported matrix dimension")
                }),
                (Some(_), None, Div | Add | Sub) if b.lanes() == 1 && b.is_numeric() => {
                    Err(self.err(
                        span,
                        format!("operator {} is not defined for matrix and scalar", op.symbol()),
                    ))
                }
                (Some(_), None, Mul) if b.lanes() == 1 && b.is_numeric() => Ok(a),
                (None, Some(_), Mul) if a.lanes() == 1 && a.is_numeric() => Ok(b),
                (Some(_), None, Mul) if b.lanes() == 1 => Ok(a),
                (None, Some(_), Div) if a.lanes() == 1 && a.is_numeric() => {
                    Err(self.err(span, "division by a matrix is not supported"))
                }
                (None, Some(_), Mul) if a.lanes() == 1 && a.is_numeric() => Ok(b),
                (None, Some(_), Mul) => Err(self.err(
                    span,
                    "vector*matrix is not supported; use matrix*vector",
                )),
                _ => Err(self.err(
                    span,
                    format!("operator {} is not defined for {a} and {b}", op.symbol()),
                )),
            }
        } else {
            if !a.is_numeric() || !b.is_numeric() {
                return Err(self.err(
                    span,
                    format!("operator {} expects numbers, not {a} and {b}", op.symbol()),
                ));
            }
            let al = a.lanes();
            let bl = b.lanes();
            if al != 1 && bl != 1 && al != bl {
                return Err(self.err(
                    span,
                    format!("vector widths do not match: {a} and {b}"),
                ));
            }
            let lanes = al.max(bl);
            let both_int = a == Type::Int && b == Type::Int;
            if op == Div {
                Ok(if lanes == 1 {
                    Type::Float
                } else {
                    Type::vector(lanes).unwrap()
                })
            } else if both_int {
                Ok(Type::Int)
            } else {
                Ok(if lanes == 1 {
                    Type::Float
                } else {
                    Type::vector(lanes).unwrap()
                })
            }
        }
    }

    fn constructor_type(&mut self, ty: Type, args: &[Expr], span: Span) -> SResult<Type> {
        if ty == Type::Sampler2D {
            return Err(self.err(span, "sampler2D cannot be constructed"));
        }
        let mut arg_types = Vec::with_capacity(args.len());
        for arg in args {
            arg_types.push(self.check_expr(arg)?);
        }
        match ty {
            Type::Float | Type::Int | Type::Bool => {
                if args.len() != 1 {
                    return Err(self.err(
                        span,
                        format!("{ty} constructor takes exactly one argument"),
                    ));
                }
                let from = arg_types[0];
                let ok = match ty {
                    Type::Float => from.is_numeric() && from.lanes() == 1,
                    Type::Int => from.is_numeric() && from.lanes() == 1,
                    Type::Bool => from == Type::Bool || (from.is_numeric() && from.lanes() == 1),
                    _ => false,
                };
                if !ok {
                    return Err(self.err(
                        span,
                        format!("cannot construct {ty} from {from}"),
                    ));
                }
                Ok(ty)
            }
            Type::Vec2 | Type::Vec3 | Type::Vec4 => {
                let wanted = ty.lanes();
                if args.is_empty() {
                    return Err(self.err(span, format!("{ty} constructor needs arguments")));
                }
                if args.len() == 1 {
                    let from = arg_types[0];
                    if from == ty {
                        return Ok(ty);
                    }
                    if from.is_numeric() && from.lanes() == 1 {
                        return Ok(ty);
                    }
                    if from.is_numeric() && from.lanes() == wanted {
                        return Ok(ty);
                    }
                    return Err(self.err(
                        span,
                        format!("cannot construct {ty} from {from}"),
                    ));
                }
                let mut total = 0usize;
                for from in &arg_types {
                    if !from.is_numeric() {
                        return Err(self.err(
                            span,
                            format!("cannot use {from} in a {ty} constructor"),
                        ));
                    }
                    total += from.lanes();
                }
                if total != wanted {
                    return Err(self.err(
                        span,
                        format!(
                            "{ty} constructor has {total} components; expected {wanted}"
                        ),
                    ));
                }
                Ok(ty)
            }
            Type::Mat2 | Type::Mat3 | Type::Mat4 => {
                let n = ty.matrix_size().unwrap();
                if args.len() == 1 {
                    let from = arg_types[0];
                    if from == ty || (from.is_numeric() && from.lanes() == 1) {
                        return Ok(ty);
                    }
                    return Err(self.err(
                        span,
                        format!("cannot construct {ty} from {from}"),
                    ));
                }
                if args.len() == n && arg_types.iter().all(|t| *t == Type::vector(n).unwrap()) {
                    return Ok(ty);
                }
                if args.len() == n * n && arg_types.iter().all(|t| t.is_numeric() && t.lanes() == 1)
                {
                    return Ok(ty);
                }
                Err(self.err(
                    span,
                    format!(
                        "{ty} constructor expects a scalar, {n} vec{n} columns, or {} scalars",
                        n * n
                    ),
                ))
            }
            Type::Void => Err(self.err(span, "void cannot be constructed")),
            Type::Sampler2D => unreachable!(),
        }
    }

    fn call_type(&mut self, name: &str, args: &[Expr], span: Span) -> SResult<Type> {
        let mut arg_types = Vec::with_capacity(args.len());
        for arg in args {
            arg_types.push(self.check_expr(arg)?);
        }
        if let Some(result) = self.builtin_type(name, args, &arg_types, span)? {
            return Ok(result);
        }
        if self.checking_const.is_some() {
            return Err(self.err(
                span,
                "const initializers cannot call user functions",
            ));
        }
        let sig = self.functions.get(name).cloned().ok_or_else(|| {
            self.err(span, format!("unknown function `{name}`"))
        })?;
        if name == "main" {
            return Err(self.err(span, "main cannot be called"));
        }
        if arg_types.len() != sig.params.len() {
            return Err(self.err(
                span,
                format!(
                    "function `{name}` expects {} arguments, not {}",
                    sig.params.len(),
                    arg_types.len()
                ),
            ));
        }
        for (i, (from, to)) in arg_types.iter().zip(sig.params.iter()).enumerate() {
            if !assignable(*from, *to) {
                return Err(self.err(
                    args[i].span,
                    format!("argument {} of `{name}` is {from}, expected {to}", i + 1),
                ));
            }
        }
        self.calls
            .push((self.current_function.clone(), name.to_string(), span));
        Ok(sig.return_type)
    }

    fn builtin_type(
        &mut self,
        name: &str,
        args: &[Expr],
        types: &[Type],
        span: Span,
    ) -> SResult<Option<Type>> {
        let want = |n: usize| -> SResult<()> {
            if types.len() != n {
                Err(self.err(
                    span,
                    format!("`{name}` expects {n} arguments, not {}", types.len()),
                ))
            } else {
                Ok(())
            }
        };
        let same_vec = |n: usize| -> bool {
            types.len() == n
                && types[0].lanes() >= 2
                && types.iter().all(|t| *t == types[0])
        };
        macro_rules! numeric_unary {
            ($n:expr, $want:expr) => {{
                want($n)?;
                if !$want {
                    return Err(self.err(span, format!("invalid arguments to `{name}`")));
                }
                Ok(Some(types[0]))
            }};
        }
        match name {
            "dot" => {
                want(2)?;
                if !same_vec(2) || types[0].lanes() < 2 {
                    return Err(self.err(
                        span,
                        "dot expects two vectors of the same width",
                    ));
                }
                Ok(Some(Type::Float))
            }
            "cross" => {
                want(2)?;
                if types[0] != Type::Vec3 || types[1] != Type::Vec3 {
                    return Err(self.err(span, "cross expects two vec3 values"));
                }
                Ok(Some(Type::Vec3))
            }
            "normalize" => {
                want(1)?;
                if !(types[0].is_numeric() && types[0].lanes() >= 2) {
                    return Err(self.err(span, "normalize expects a vector"));
                }
                Ok(Some(types[0]))
            }
            "length" => {
                want(1)?;
                if !(types[0].is_numeric() && types[0].lanes() >= 2) {
                    return Err(self.err(span, "length expects a vector"));
                }
                Ok(Some(Type::Float))
            }
            "distance" => {
                want(2)?;
                if !same_vec(2) || types[0].lanes() < 2 {
                    return Err(self.err(
                        span,
                        "distance expects two vectors of the same width",
                    ));
                }
                Ok(Some(Type::Float))
            }
            "mix" => {
                want(3)?;
                if types[0] != types[1] || !types[0].is_numeric() {
                    return Err(self.err(
                        span,
                        "mix expects two numeric values of the same type",
                    ));
                }
                if !(types[2] == Type::Float || types[2] == types[0]) {
                    return Err(self.err(
                        span,
                        "mix factor must be float or match the value type",
                    ));
                }
                Ok(Some(types[0]))
            }
            "clamp" => {
                want(3)?;
                if !types[0].is_numeric() {
                    return Err(self.err(span, "clamp expects numeric values"));
                }
                if !((types[1].is_numeric() && types[1].lanes() == 1 && types[2].is_numeric() && types[2].lanes() == 1)
                    || (types[1] == types[0] && types[2] == types[0]))
                {
                    return Err(self.err(
                        span,
                        "clamp bounds must be floats or match the value type",
                    ));
                }
                Ok(Some(types[0]))
            }
            "min" | "max" => {
                want(2)?;
                if !types[0].is_numeric() || !types[1].is_numeric() {
                    return Err(self.err(span, format!("{name} expects numbers")));
                }
                if types[0].lanes() != types[1].lanes()
                    && types[0].lanes() != 1
                    && types[1].lanes() != 1
                {
                    return Err(self.err(span, "min/max vector widths do not match"));
                }
                Ok(Some(if types[0].lanes() >= types[1].lanes() {
                    types[0]
                } else {
                    types[1]
                }))
            }
            "abs" | "floor" | "fract" | "sin" | "cos" | "tan" | "sqrt"
            | "inversesqrt" | "exp" | "log" | "sign" => {
                numeric_unary!(1, types[0].is_numeric())
            }
            "pow" | "mod" => {
                want(2)?;
                if !types[0].is_numeric() || !types[1].is_numeric() {
                    return Err(self.err(span, format!("{name} expects numbers")));
                }
                if types[0].lanes() != types[1].lanes()
                    && types[1].lanes() != 1
                {
                    return Err(self.err(span, "vector widths do not match"));
                }
                Ok(Some(types[0]))
            }
            "step" => {
                want(2)?;
                if !types[0].is_numeric() || !types[1].is_numeric() {
                    return Err(self.err(span, "step expects numbers"));
                }
                if types[0].lanes() != 1 && types[0].lanes() != types[1].lanes() {
                    return Err(self.err(span, "step edge/value widths do not match"));
                }
                Ok(Some(types[1]))
            }
            "smoothstep" => {
                want(3)?;
                if !types[0].is_numeric()
                    || !types[1].is_numeric()
                    || !types[2].is_numeric()
                    || types[0].lanes() != 1
                    || types[1].lanes() != 1
                {
                    return Err(self.err(span, "smoothstep expects scalar edges and a value"));
                }
                Ok(Some(types[2]))
            }
            "reflect" => {
                want(2)?;
                if !same_vec(2) || types[0].lanes() < 2 {
                    return Err(self.err(span, "reflect expects two vectors of the same width"));
                }
                Ok(Some(types[0]))
            }
            "texture" | "textureLod" => {
                let n = if name == "texture" { 2 } else { 3 };
                want(n)?;
                if types[0] != Type::Sampler2D {
                    return Err(self.err(span, "first argument must be a sampler2D uniform"));
                }
                if !matches!(arg_base_ident(&args[0]), Some(s) if self.globals.get(s).is_some_and(|g| g.ty == Type::Sampler2D && g.qualifier == Qualifier::Uniform))
                {
                    return Err(self.err(
                        args[0].span,
                        "texture sampler must be a uniform sampler2D identifier",
                    ));
                }
                if types[1] != Type::Vec2 {
                    return Err(self.err(args[1].span, "texture coordinates must be vec2"));
                }
                if name == "textureLod" && types[2] != Type::Float {
                    return Err(self.err(args[2].span, "textureLod level must be float"));
                }
                Ok(Some(Type::Vec4))
            }
            _ => Ok(None),
        }
    }

    fn check_lvalue(&mut self, expr: &Expr) -> SResult<()> {
        match &expr.kind {
            ExprKind::Ident(_) => Ok(()),
            ExprKind::Field(base, field) => {
                let base_ty = self.type_annotated(base)?;
                if base_ty.lanes() < 2 || base_ty.matrix_size().is_some() {
                    return Err(self.err(
                        expr.span,
                        format!("cannot swizzle {base_ty}"),
                    ));
                }
                if swizzle_type(base_ty, field).is_none() {
                    return Err(self.err(expr.span, "invalid swizzle"));
                }
                self.check_lvalue(base)
            }
            ExprKind::Index(base, index) => {
                let base_ty = self.type_annotated(base)?;
                let idx = const_index(index).ok_or_else(|| {
                    self.err(index.span, "indices must be constant integer literals")
                })?;
                match base_ty {
                    Type::Vec2 | Type::Vec3 | Type::Vec4 => {
                        if idx >= base_ty.lanes() {
                            return Err(self.err(index.span, "index out of range"));
                        }
                    }
                    Type::Mat2 | Type::Mat3 | Type::Mat4 => {
                        if idx >= base_ty.matrix_size().unwrap() {
                            return Err(self.err(index.span, "column out of range"));
                        }
                    }
                    _ => return Err(self.err(expr.span, format!("cannot index {base_ty}"))),
                }
                self.check_lvalue(base)
            }
            _ => Err(self.err(expr.span, "left side of assignment is not an lvalue")),
        }
    }

    fn type_annotated(&self, expr: &Expr) -> SResult<Type> {
        self.expr_types.get(&expr.id).copied().ok_or_else(|| {
            let _ = expr;
            self.err(expr.span, "internal: expression was not type checked")
        })
    }
}

fn lvalue_writable(checker: &Checker, expr: &Expr) -> SResult<bool> {
    match &expr.kind {
        ExprKind::Ident(name) => {
            if let Some(info) = checker.globals.get(name) {
                return Ok(match info.qualifier {
                    Qualifier::Varying => checker.stage == Stage::Vertex,
                    _ => false,
                });
            }
            if let Some(scope) = checker.scopes.iter().rev().find(|s| s.contains_key(name)) {
                let _ = scope;
                return Ok(true);
            }
            if name == "gl_Position" {
                return Ok(checker.stage == Stage::Vertex);
            }
            if name == "gl_FragColor" {
                return Ok(checker.stage == Stage::Fragment);
            }
            Ok(false)
        }
        ExprKind::Field(base, _) | ExprKind::Index(base, _) => lvalue_writable(checker, base),
        _ => Ok(false),
    }
}

fn arg_base_ident(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Ident(name) => Some(name),
        _ => None,
    }
}

fn is_swizzle_assign(expr: &Expr) -> bool {
    matches!(expr.kind, ExprKind::Field(_, _))
}

fn assignable(from: Type, to: Type) -> bool {
    from == to || (from == Type::Int && to == Type::Float)
}

fn assignable_with_broadcast(from: Type, to: Type, swizzle: bool) -> bool {
    if assignable(from, to) {
        return true;
    }
    if from.is_numeric() && from.lanes() == 1 && to.is_numeric() && to.lanes() >= 2 {
        return true;
    }
    if swizzle && to.is_numeric() && to.lanes() == 1 && from.is_numeric() && from.lanes() == 1 {
        return true;
    }
    false
}

fn common_type(a: Type, b: Type) -> Option<Type> {
    if a == b {
        return Some(a);
    }
    if a.is_numeric() && b.is_numeric() && a.lanes() == b.lanes() {
        if a.lanes() == 1 {
            return Some(Type::Float);
        }
        return Type::vector(a.lanes());
    }
    None
}

fn uniform_columns(ty: Type) -> Option<usize> {
    match ty {
        Type::Float | Type::Int | Type::Bool | Type::Vec2 | Type::Vec3 | Type::Vec4 => Some(1),
        Type::Mat2 => Some(2),
        Type::Mat3 => Some(3),
        Type::Mat4 => Some(4),
        _ => None,
    }
}

fn swizzle_lane(c: char) -> Option<u8> {
    Some(match c {
        'x' | 'r' | 's' => 0,
        'y' | 'g' | 't' => 1,
        'z' | 'b' | 'p' => 2,
        'w' | 'a' | 'q' => 3,
        _ => return None,
    })
}

fn swizzle_type(base: Type, field: &str) -> Option<Type> {
    if base.lanes() < 2 || base.matrix_size().is_some() {
        return None;
    }
    let chars: Vec<char> = field.chars().collect();
    if chars.is_empty() || chars.len() > 4 {
        return None;
    }
    for c in &chars {
        let lane = swizzle_lane(*c);
        if lane.is_none() || lane.unwrap() as usize >= base.lanes() {
            return None;
        }
    }
    Some(match chars.len() {
        1 => Type::Float,
        2 => Type::Vec2,
        3 => Type::Vec3,
        4 => Type::Vec4,
        _ => return None,
    })
}

fn const_index(expr: &Expr) -> Option<usize> {
    match &expr.kind {
        ExprKind::IntLit(v) if *v >= 0 => Some(*v as usize),
        _ => None,
    }
}

fn always_returns(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Return(_) => true,
        StmtKind::Block(body) => body.iter().any(always_returns),
        StmtKind::If {
            then, otherwise, ..
        } => {
            always_returns(then)
                && otherwise.as_ref().is_some_and(|s| always_returns(s))
        }
        _ => false,
    }
}

fn collect_assignments(stmt: &Stmt, out: &mut BTreeSet<String>) {
    match &stmt.kind {
        StmtKind::Expr(expr) => collect_assignments_expr(expr, out),
        StmtKind::Decl { init, .. } => {
            if let Some(init) = init {
                collect_assignments_expr(init, out);
            }
        }
        StmtKind::Block(body) => {
            for stmt in body {
                collect_assignments(stmt, out);
            }
        }
        StmtKind::If {
            cond,
            then,
            otherwise,
        } => {
            collect_assignments_expr(cond, out);
            collect_assignments(then, out);
            if let Some(otherwise) = otherwise {
                collect_assignments(otherwise, out);
            }
        }
        StmtKind::For {
            init,
            cond,
            step,
            body,
        } => {
            if let Some(init) = init {
                collect_assignments(init, out);
            }
            if let Some(cond) = cond {
                collect_assignments_expr(cond, out);
            }
            if let Some(step) = step {
                collect_assignments_expr(step, out);
            }
            collect_assignments(body, out);
        }
        StmtKind::While { cond, body } => {
            collect_assignments_expr(cond, out);
            collect_assignments(body, out);
        }
        StmtKind::Return(Some(expr)) => collect_assignments_expr(expr, out),
        _ => {}
    }
}

fn collect_assignments_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Assign(lhs, rhs) => {
            if let Some(base) = lvalue_base_ident(lhs) {
                out.insert(base.to_string());
            }
            collect_assignments_expr(lhs, out);
            collect_assignments_expr(rhs, out);
        }
        ExprKind::Binary(_, a, b) => {
            collect_assignments_expr(a, out);
            collect_assignments_expr(b, out);
        }
        ExprKind::Unary(_, e) => collect_assignments_expr(e, out),
        ExprKind::Field(e, _) => collect_assignments_expr(e, out),
        ExprKind::Index(a, b) => {
            collect_assignments_expr(a, out);
            collect_assignments_expr(b, out);
        }
        ExprKind::Call(_, args) | ExprKind::Constructor(_, args) => {
            for arg in args {
                collect_assignments_expr(arg, out);
            }
        }
        ExprKind::Ternary(c, a, b) => {
            collect_assignments_expr(c, out);
            collect_assignments_expr(a, out);
            collect_assignments_expr(b, out);
        }
        _ => {}
    }
}

fn lvalue_base_ident(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Ident(name) => Some(name),
        ExprKind::Field(base, _) => lvalue_base_ident(base),
        ExprKind::Index(base, _) => lvalue_base_ident(base),
        _ => None,
    }
}

fn is_builtin_name(name: &str) -> bool {
    matches!(
        name,
        "dot"
            | "cross"
            | "normalize"
            | "length"
            | "distance"
            | "mix"
            | "clamp"
            | "min"
            | "max"
            | "abs"
            | "floor"
            | "fract"
            | "sin"
            | "cos"
            | "tan"
            | "sqrt"
            | "inversesqrt"
            | "exp"
            | "log"
            | "sign"
            | "pow"
            | "mod"
            | "step"
            | "smoothstep"
            | "reflect"
            | "texture"
            | "textureLod"
    )
}

struct VarInfo {
    ty: Type,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    fn analyze_src(stage: Stage, src: &str) -> SResult<Analyzed> {
        analyze(parse(stage, src)?)
    }

    const VS: &str = r#"
        attribute vec3 a_position;
        attribute vec3 a_normal;
        attribute vec2 a_uv;
        uniform mat4 u_mvp;
        uniform mat4 u_model;
        varying vec3 v_normal;
        varying vec2 v_uv;
        void main() {
            v_normal = (u_model * vec4(a_normal, 0.0)).xyz;
            v_uv = a_uv;
            gl_Position = u_mvp * vec4(a_position, 1.0);
        }
    "#;

    #[test]
    fn analyzes_vertex_shader() {
        let a = analyze_src(Stage::Vertex, VS).unwrap();
        assert_eq!(a.uniforms.len(), 2);
        assert_eq!(a.uniforms[0].slot, 0);
        assert_eq!(a.uniforms[1].slot, 4);
        assert_eq!(a.attributes.len(), 3);
        assert_eq!(a.varyings.len(), 2);
    }

    #[test]
    fn precise_type_error_position() {
        let e = analyze_src(
            Stage::Fragment,
            "uniform vec3 u_color;\nvoid main() {\n  float x = u_color;\n  gl_FragColor = vec4(x);\n}\n",
        )
        .unwrap_err();
        assert_eq!((e.line, e.col), (3, 13));
        assert!(e.message.contains("cannot initialize"));
    }

    #[test]
    fn rejects_attribute_in_fragment() {
        let e = analyze_src(
            Stage::Fragment,
            "attribute vec2 a_uv;\nvoid main() { gl_FragColor = vec4(a_uv, 0.0, 1.0); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("vertex shaders"));
    }

    #[test]
    fn rejects_unknown_attribute() {
        let e = analyze_src(
            Stage::Vertex,
            "attribute vec3 a_thing;\nvoid main() { gl_Position = vec4(1.0); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("unknown attribute"));
    }

    #[test]
    fn rejects_readonly_assignment() {
        let e = analyze_src(
            Stage::Vertex,
            "uniform mat4 u_mvp;\nvoid main() { u_mvp = mat4(1.0); gl_Position = vec4(1.0); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("read-only"));
    }

    #[test]
    fn rejects_recursion() {
        let e = analyze_src(
            Stage::Fragment,
            "float f(float x) { return f(x); }\nvoid main() { gl_FragColor = vec4(f(1.0)); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("recursion"));
    }

    #[test]
    fn rejects_duplicate_swizzle_assignment() {
        let e = analyze_src(
            Stage::Fragment,
            "void main() { vec4 x = vec4(0.0); x.xx = vec2(1.0); gl_FragColor = x; }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("duplicate"));
    }

    #[test]
    fn allows_scalar_swizzle_broadcast() {
        analyze_src(
            Stage::Fragment,
            "void main() { vec4 x = vec4(0.0); x.rgb = 0.5; gl_FragColor = x; }\n",
        )
        .unwrap();
    }

    #[test]
    fn requires_outputs() {
        let e = analyze_src(Stage::Fragment, "void main() { }\n").unwrap_err();
        assert!(e.message.contains("gl_FragColor"));
        let e = analyze_src(Stage::Vertex, "void main() { }\n").unwrap_err();
        assert!(e.message.contains("gl_Position"));
    }

    #[test]
    fn rejects_vector_comparison() {
        let e = analyze_src(
            Stage::Fragment,
            "void main() { vec2 a = vec2(1.0); bool b = a < a; gl_FragColor = vec4(0.0); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("vector comparisons"));
    }

    #[test]
    fn uniforms_and_samplers_layout() {
        let a = analyze_src(
            Stage::Fragment,
            "uniform sampler2D u_tex;\nuniform mat3 u_m;\nuniform float u_x;\nuniform vec3 u_c;\nvarying vec2 v_uv;\nvoid main() { gl_FragColor = texture(u_tex, v_uv) * vec4(u_c, 1.0) + vec4(u_x); }\n",
        )
        .unwrap();
        assert_eq!(a.samplers, vec!["u_tex"]);
        assert_eq!(a.uniforms[0].slot, 0);
        assert_eq!(a.uniforms[0].ty, Type::Mat3);
        assert_eq!(a.uniforms[1].slot, 3);
        assert_eq!(a.uniforms[2].slot, 4);
    }

    #[test]
    fn int_float_promotion() {
        analyze_src(
            Stage::Fragment,
            "void main() { int i = 2; float x = i + 1.0; gl_FragColor = vec4(x); }\n",
        )
        .unwrap();
    }

    #[test]
    fn rejects_nonconstant_index() {
        let e = analyze_src(
            Stage::Fragment,
            "void main() { int i = 1; vec3 v = vec3(1.0); float x = v[i]; gl_FragColor = vec4(x); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("constant"));
    }

    #[test]
    fn matrix_vector_type() {
        let e = analyze_src(
            Stage::Fragment,
            "uniform mat4 m;\nvoid main() { vec3 x = m * vec3(1.0); gl_FragColor = vec4(x); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("operator *"));
    }

    #[test]
    fn function_return_paths() {
        let e = analyze_src(
            Stage::Fragment,
            "float f(float x) { if (x > 0.0) { return x; } }\nvoid main() { gl_FragColor = vec4(f(1.0)); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("may not return"));
    }

    #[test]
    fn const_forward_reference_rejected() {
        let e = analyze_src(
            Stage::Fragment,
            "const float a = b;\nconst float b = 1.0;\nvoid main() { gl_FragColor = vec4(a); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("earlier constants"));
    }

    #[test]
    fn sampler_must_be_uniform() {
        let e = analyze_src(
            Stage::Fragment,
            "uniform sampler2D u_tex;\nvoid main() { vec3 v = vec3(1.0); gl_FragColor = texture(u_tex, vec2(v)); }\n",
        )
        .unwrap_err();
        assert!(e.message.contains("vec2"));
    }
}
