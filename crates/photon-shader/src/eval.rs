//! Independent reference interpreter for the Photon shader language.
//!
//! This evaluator walks the type-checked AST directly. It shares the parser and
//! checker with the GPU path but none of the code generator or executor, making
//! it an independent oracle for differential tests.
//!
//! Values are stored as flat `f32` component arrays: scalars and vectors have
//! 1..=4 components, matrices have `n*n` components in column-major order, so
//! `data[column * n + row]` is column `column`, row `row`.

use std::collections::BTreeMap;
use std::fmt;

use photon_math::{Mat2, Mat3, Mat4, Vec2, Vec3, Vec4};

use crate::ast::{
    BinOp, Expr, ExprKind, Function, GlobalDecl, Qualifier, Stmt, StmtKind, Type, UnOp,
};
use crate::types::Analyzed;

/// Maximum evaluated statements/expressions per invocation.
pub const MAX_STEPS: u64 = 8_000_000;
/// Maximum nested user-function calls.
pub const MAX_CALL_DEPTH: usize = 32;

/// A reference value.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    /// Value type.
    pub ty: Type,
    /// Components in column-major order (see module docs).
    pub data: Vec<f32>,
}

impl Value {
    /// A value with an explicit type and data. The data length must match the
    /// type; mismatches are clamped by truncation or zero extension.
    pub fn new(ty: Type, mut data: Vec<f32>) -> Self {
        let want = ty.components();
        data.resize(want, 0.0);
        data.truncate(want);
        Self { ty, data }
    }

    /// A zero value of a type.
    pub fn zero(ty: Type) -> Self {
        Self {
            ty,
            data: vec![0.0; ty.components()],
        }
    }

    /// A float scalar.
    pub fn float(v: f32) -> Self {
        Self::new(Type::Float, vec![v])
    }

    /// An int scalar.
    pub fn int(v: i32) -> Self {
        Self::new(Type::Int, vec![v as f32])
    }

    /// A bool scalar.
    pub fn bool(v: bool) -> Self {
        Self::new(Type::Bool, vec![if v { 1.0 } else { 0.0 }])
    }

    /// A vec2.
    pub fn vec2(x: f32, y: f32) -> Self {
        Self::new(Type::Vec2, vec![x, y])
    }

    /// A vec3.
    pub fn vec3(x: f32, y: f32, z: f32) -> Self {
        Self::new(Type::Vec3, vec![x, y, z])
    }

    /// A vec4.
    pub fn vec4(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self::new(Type::Vec4, vec![x, y, z, w])
    }

    /// A value from a `Vec4`.
    pub fn from_vec4(v: Vec4) -> Self {
        Self::vec4(v.x, v.y, v.z, v.w)
    }

    /// A value from a `Vec3`.
    pub fn from_vec3(v: Vec3) -> Self {
        Self::vec3(v.x, v.y, v.z)
    }

    /// A value from a `Vec2`.
    pub fn from_vec2(v: Vec2) -> Self {
        Self::vec2(v.x, v.y)
    }

    /// A value from a `Mat4` (column-major).
    pub fn from_mat4(m: Mat4) -> Self {
        let mut data = Vec::with_capacity(16);
        for column in &m.cols {
            data.extend_from_slice(&[column.x, column.y, column.z, column.w]);
        }
        Self::new(Type::Mat4, data)
    }

    /// A value from a `Mat3` (column-major).
    pub fn from_mat3(m: Mat3) -> Self {
        let mut data = Vec::with_capacity(9);
        for column in &m.cols {
            data.extend_from_slice(&[column.x, column.y, column.z]);
        }
        Self::new(Type::Mat3, data)
    }

    /// A value from a `Mat2` (column-major).
    pub fn from_mat2(m: Mat2) -> Self {
        let mut data = Vec::with_capacity(4);
        for column in &m.cols {
            data.extend_from_slice(&[column.x, column.y]);
        }
        Self::new(Type::Mat2, data)
    }

    /// Component at a flat index.
    pub fn component(&self, index: usize) -> f32 {
        self.data.get(index).copied().unwrap_or(0.0)
    }

    /// Scalar component (lane x).
    pub fn scalar(&self) -> f32 {
        self.component(0)
    }

    /// Truthiness for booleans and numeric conversions.
    pub fn truthy(&self) -> bool {
        self.scalar() != 0.0
    }

    /// Vector lanes as an array, zero-padded.
    pub fn lanes4(&self) -> [f32; 4] {
        [
            self.component(0),
            self.component(1),
            self.component(2),
            self.component(3),
        ]
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.ty)?;
        for (i, component) in self.data.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{component}")?;
        }
        f.write_str(")")
    }
}

/// A texture source for the reference interpreter, addressed by sampler name.
pub trait TextureBinding {
    /// Sample normalized `(u, v)` with an optional explicit level of detail.
    fn sample(&self, sampler: &str, u: f32, v: f32, lod: Option<f32>) -> [f32; 4];
}

/// A binding that returns transparent black.
pub struct NoTextureBinding;

impl TextureBinding for NoTextureBinding {
    fn sample(&self, _sampler: &str, _u: f32, _v: f32, _lod: Option<f32>) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// A reference evaluation failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError {
    /// Human-readable message.
    pub message: String,
}

impl EvalError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EvalError {}

/// The result of a reference invocation.
#[derive(Clone, Debug)]
pub struct EvalOutput {
    /// Final globals (including written outputs and varyings).
    pub globals: BTreeMap<String, Value>,
    /// Whether the shader executed `discard`.
    pub discarded: bool,
    /// Number of evaluated nodes.
    pub steps: u64,
}

impl EvalOutput {
    /// Read a named global, such as `gl_FragColor` or a varying.
    pub fn global(&self, name: &str) -> Option<&Value> {
        self.globals.get(name)
    }
}

enum Abort {
    Discard,
    Error(EvalError),
}

impl From<EvalError> for Abort {
    fn from(error: EvalError) -> Self {
        Abort::Error(error)
    }
}

type EResult<T> = Result<T, Abort>;

enum Flow {
    Normal,
    Return(Option<Value>),
    Break,
    Continue,
}

/// Evaluate one stage with supplied globals.
pub fn evaluate(
    analyzed: &Analyzed,
    globals: BTreeMap<String, Value>,
    textures: &dyn TextureBinding,
) -> Result<EvalOutput, EvalError> {
    let mut evaluator = Evaluator {
        analyzed,
        globals,
        consts: BTreeMap::new(),
        scopes: Vec::new(),
        textures,
        steps: 0,
        call_depth: 0,
    };
    evaluator.eval_consts().map_err(abort_error)?;
    let main = analyzed
        .ast
        .functions
        .iter()
        .find(|f| f.name == "main")
        .ok_or_else(|| EvalError::new("missing main function"))?;
    let result = evaluator.eval_function(main, Vec::new());
    let steps = evaluator.steps;
    let globals = evaluator.globals;
    match result {
        Ok(_) => Ok(EvalOutput {
            globals,
            discarded: false,
            steps,
        }),
        Err(Abort::Discard) => Ok(EvalOutput {
            globals,
            discarded: true,
            steps,
        }),
        Err(Abort::Error(error)) => Err(error),
    }
}

fn abort_error(abort: Abort) -> EvalError {
    match abort {
        Abort::Error(error) => error,
        Abort::Discard => EvalError::new("discard outside a fragment invocation"),
    }
}

struct Evaluator<'a> {
    analyzed: &'a Analyzed,
    globals: BTreeMap<String, Value>,
    consts: BTreeMap<String, Value>,
    scopes: Vec<BTreeMap<String, Value>>,
    textures: &'a dyn TextureBinding,
    steps: u64,
    call_depth: usize,
}

impl<'a> Evaluator<'a> {
    fn bump(&mut self) -> EResult<()> {
        self.steps = self.steps.saturating_add(1);
        if self.steps > MAX_STEPS {
            return Err(EvalError::new("reference evaluation exceeded its step limit").into());
        }
        Ok(())
    }

    fn eval_consts(&mut self) -> EResult<()> {
        let globals: Vec<GlobalDecl> = self.analyzed.ast.globals.clone();
        for global in globals {
            if global.qualifier != Qualifier::Const {
                continue;
            }
            let init = global.init.clone().ok_or_else(|| {
                EvalError::new(format!("const `{}` has no initializer", global.name))
            })?;
            let value = self.eval_expr(&init)?;
            let value = coerce(&value, global.ty).ok_or_else(|| {
                EvalError::new(format!(
                    "const `{}` initializer is {}, expected {}",
                    global.name, value.ty, global.ty
                ))
            })?;
            self.consts.insert(global.name, value);
        }
        Ok(())
    }

    fn eval_function(&mut self, function: &Function, args: Vec<Value>) -> EResult<Value> {
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(EvalError::new("reference call depth exceeded").into());
        }
        self.call_depth += 1;
        self.scopes.push(BTreeMap::new());
        let mut bind_error = None;
        for (param, arg) in function.params.iter().zip(args.into_iter()) {
            match coerce(&arg, param.ty) {
                Some(value) => {
                    self.scopes
                        .last_mut()
                        .expect("scope stack")
                        .insert(param.name.clone(), value);
                }
                None => {
                    bind_error = Some(EvalError::new(format!(
                        "argument {} of `{}` is {}, expected {}",
                        param.name, function.name, arg.ty, param.ty
                    )));
                    break;
                }
            }
        }
        if let Some(error) = bind_error {
            self.scopes.pop();
            self.call_depth -= 1;
            return Err(error.into());
        }
        let flow = self.eval_stmt(&function.body);
        self.scopes.pop();
        self.call_depth -= 1;
        match flow? {
            Flow::Return(Some(value)) => coerce(&value, function.return_type).ok_or_else(|| {
                EvalError::new(format!(
                    "function `{}` returned {}, expected {}",
                    function.name, value.ty, function.return_type
                ))
                .into()
            }),
            Flow::Return(None) => {
                if function.return_type == Type::Void {
                    Ok(Value::zero(Type::Void))
                } else {
                    Err(EvalError::new(format!(
                        "function `{}` returned without a value",
                        function.name
                    ))
                    .into())
                }
            }
            Flow::Normal => {
                if function.return_type == Type::Void {
                    Ok(Value::zero(Type::Void))
                } else {
                    Err(EvalError::new(format!(
                        "function `{}` reached its end without returning",
                        function.name
                    ))
                    .into())
                }
            }
            Flow::Break | Flow::Continue => Err(EvalError::new(
                "break/continue escaped a loop in the reference interpreter",
            )
            .into()),
        }
    }

    fn eval_stmt(&mut self, stmt: &Stmt) -> EResult<Flow> {
        self.bump()?;
        match &stmt.kind {
            StmtKind::Empty => Ok(Flow::Normal),
            StmtKind::Decl { ty, name, init } => {
                let value = match init {
                    Some(init) => {
                        let value = self.eval_expr(init)?;
                        let value = coerce(&value, *ty).ok_or_else(|| {
                            EvalError::new(format!(
                                "cannot initialize {ty} with {}",
                                value.ty
                            ))
                        })?;
                        value
                    }
                    None => Value::zero(*ty),
                };
                self.scopes
                    .last_mut()
                    .expect("scope stack")
                    .insert(name.clone(), value);
                Ok(Flow::Normal)
            }
            StmtKind::Expr(expr) => {
                self.eval_expr(expr)?;
                Ok(Flow::Normal)
            }
            StmtKind::Block(body) => {
                self.scopes.push(BTreeMap::new());
                let mut flow = Flow::Normal;
                for stmt in body {
                    match self.eval_stmt(stmt) {
                        Ok(Flow::Normal) => {}
                        Ok(other) => {
                            flow = other;
                            break;
                        }
                        Err(error) => {
                            self.scopes.pop();
                            return Err(error);
                        }
                    }
                }
                self.scopes.pop();
                Ok(flow)
            }
            StmtKind::If {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.eval_expr(cond)?;
                if cond.truthy() {
                    self.eval_stmt(then)
                } else if let Some(otherwise) = otherwise {
                    self.eval_stmt(otherwise)
                } else {
                    Ok(Flow::Normal)
                }
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                self.scopes.push(BTreeMap::new());
                let result = self.eval_for(init.as_deref(), cond.as_ref(), step.as_ref(), body);
                self.scopes.pop();
                result
            }
            StmtKind::While { cond, body } => {
                let mut loop_steps = 0u64;
                loop {
                    self.bump()?;
                    loop_steps += 1;
                    if loop_steps > MAX_STEPS {
                        return Err(EvalError::new("loop iteration limit exceeded").into());
                    }
                    let condition = self.eval_expr(cond)?;
                    if !condition.truthy() {
                        break;
                    }
                    match self.eval_stmt(body)? {
                        Flow::Normal | Flow::Continue => {}
                        Flow::Break => break,
                        other => return Ok(other),
                    }
                }
                Ok(Flow::Normal)
            }
            StmtKind::Return(value) => {
                let value = match value {
                    Some(expr) => Some(self.eval_expr(expr)?),
                    None => None,
                };
                Ok(Flow::Return(value))
            }
            StmtKind::Discard => Err(Abort::Discard),
            StmtKind::Break => Ok(Flow::Break),
            StmtKind::Continue => Ok(Flow::Continue),
        }
    }

    fn eval_for(
        &mut self,
        init: Option<&Stmt>,
        cond: Option<&Expr>,
        step: Option<&Expr>,
        body: &Stmt,
    ) -> EResult<Flow> {
        if let Some(init) = init {
            match self.eval_stmt(init)? {
                Flow::Normal => {}
                other => return Ok(other),
            }
        }
        let mut loop_steps = 0u64;
        loop {
            self.bump()?;
            loop_steps += 1;
            if loop_steps > MAX_STEPS {
                return Err(EvalError::new("loop iteration limit exceeded").into());
            }
            if let Some(cond) = cond {
                let condition = self.eval_expr(cond)?;
                if !condition.truthy() {
                    break;
                }
            }
            match self.eval_stmt(body)? {
                Flow::Normal | Flow::Continue => {}
                Flow::Break => break,
                other => return Ok(other),
            }
            if let Some(step) = step {
                self.eval_expr(step)?;
            }
        }
        Ok(Flow::Normal)
    }

    fn eval_expr(&mut self, expr: &Expr) -> EResult<Value> {
        self.bump()?;
        match &expr.kind {
            ExprKind::FloatLit(v) => Ok(Value::float(*v)),
            ExprKind::IntLit(v) => Ok(Value::int(*v)),
            ExprKind::BoolLit(v) => Ok(Value::bool(*v)),
            ExprKind::Ident(name) => self.read_var(name),
            ExprKind::Field(base, field) => {
                let value = self.eval_expr(base)?;
                let lanes = swizzle_lanes(field).ok_or_else(|| {
                    EvalError::new(format!("invalid swizzle `.{field}`"))
                })?;
                let ty = self
                    .analyzed
                    .expr_types
                    .get(&expr.id)
                    .copied()
                    .unwrap_or(Type::Float);
                let mut data = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    data.push(value.component(lane));
                }
                Ok(Value::new(ty, data))
            }
            ExprKind::Index(base, index) => {
                let value = self.eval_expr(base)?;
                let index = match &index.kind {
                    ExprKind::IntLit(v) if *v >= 0 => *v as usize,
                    _ => return Err(EvalError::new("index must be a constant integer").into()),
                };
                if let Some(n) = value.ty.matrix_size() {
                    if index >= n {
                        return Err(EvalError::new("matrix column out of range").into());
                    }
                    let data = value.data[index * n..index * n + n].to_vec();
                    Ok(Value::new(Type::vector(n).unwrap(), data))
                } else {
                    if index >= value.ty.lanes() {
                        return Err(EvalError::new("vector index out of range").into());
                    }
                    Ok(Value::float(value.component(index)))
                }
            }
            ExprKind::Call(name, args) => self.eval_call(name, args, expr),
            ExprKind::Constructor(target, args) => self.eval_constructor(*target, args),
            ExprKind::Unary(op, inner) => {
                let value = self.eval_expr(inner)?;
                match op {
                    UnOp::Not => Ok(Value::bool(!value.truthy())),
                    UnOp::Neg => {
                        let ty = self.analyzed.type_of(expr);
                        let mut data = value.data.clone();
                        for component in &mut data {
                            *component = -*component;
                        }
                        Ok(Value::new(ty, data))
                    }
                }
            }
            ExprKind::Binary(op, a, b) => self.eval_binary(*op, a, b, expr),
            ExprKind::Assign(lhs, rhs) => {
                let value = self.eval_expr(rhs)?;
                self.assign_lvalue(lhs, &value)?;
                self.eval_expr(lhs)
            }
            ExprKind::Ternary(cond, then, otherwise) => {
                let cond = self.eval_expr(cond)?;
                let branch = if cond.truthy() { then } else { otherwise };
                let value = self.eval_expr(branch)?;
                let ty = self.analyzed.type_of(expr);
                coerce(&value, ty).ok_or_else(|| {
                    EvalError::new(format!("ternary branch is {}, expected {ty}", value.ty))
                        .into()
                })
            }
        }
    }

    fn read_var(&mut self, name: &str) -> EResult<Value> {
        for scope in self.scopes.iter().rev() {
            if let Some(value) = scope.get(name) {
                return Ok(value.clone());
            }
        }
        if let Some(value) = self.consts.get(name) {
            return Ok(value.clone());
        }
        if let Some(value) = self.globals.get(name) {
            return Ok(value.clone());
        }
        Err(EvalError::new(format!("no value bound for `{name}`")).into())
    }

    fn store_var(&mut self, name: &str, value: Value) -> EResult<()> {
        for scope in self.scopes.iter_mut().rev() {
            if scope.contains_key(name) {
                scope.insert(name.to_string(), value);
                return Ok(());
            }
        }
        if self.consts.contains_key(name) {
            return Err(EvalError::new(format!("cannot assign to const `{name}`")).into());
        }
        self.globals.insert(name.to_string(), value);
        Ok(())
    }

    fn assign_lvalue(&mut self, lhs: &Expr, value: &Value) -> EResult<()> {
        match &lhs.kind {
            ExprKind::Ident(name) => {
                let ty = self.lvalue_type(lhs)?;
                let value = coerce_assign(value, ty).ok_or_else(|| {
                    EvalError::new(format!("cannot assign {} to {ty}", value.ty))
                })?;
                self.store_var(name, value)
            }
            ExprKind::Field(base, field) => {
                let lanes = swizzle_lanes(field)
                    .ok_or_else(|| EvalError::new("invalid assignment swizzle"))?;
                let mut current = self.eval_expr(base)?;
                if rhs_lanes_ok(value, lanes.len()) {
                    for (i, lane) in lanes.iter().enumerate() {
                        let component = if value.ty.lanes() == 1 {
                            value.scalar()
                        } else {
                            value.component(i)
                        };
                        if *lane >= current.data.len() {
                            return Err(EvalError::new("swizzle lane out of range").into());
                        }
                        current.data[*lane] = component;
                    }
                } else {
                    return Err(EvalError::new(format!(
                        "cannot assign {} to a {}-component swizzle",
                        value.ty,
                        lanes.len()
                    ))
                    .into());
                }
                self.assign_lvalue(base, &current)
            }
            ExprKind::Index(base, index) => {
                let index_value = self.eval_expr(index)?;
                let index = index_value.scalar();
                if index < 0.0 || index.fract() != 0.0 {
                    return Err(EvalError::new("index must be a non-negative integer").into());
                }
                let index = index as usize;
                let mut current = self.eval_expr(base)?;
                if let Some(n) = current.ty.matrix_size() {
                    if index >= n {
                        return Err(EvalError::new("matrix column out of range").into());
                    }
                    if !(value.ty.is_numeric() && value.ty.lanes() == n) {
                        return Err(EvalError::new(format!(
                            "cannot assign {} to a mat{n} column",
                            value.ty
                        ))
                        .into());
                    }
                    current.data[index * n..index * n + n]
                        .copy_from_slice(&value.data[..n]);
                } else {
                    if index >= current.ty.lanes() {
                        return Err(EvalError::new("vector index out of range").into());
                    }
                    if !(value.ty.is_numeric() && value.ty.lanes() == 1) {
                        return Err(EvalError::new(format!(
                            "cannot assign {} to a scalar lane",
                            value.ty
                        ))
                        .into());
                    }
                    current.data[index] = value.scalar();
                }
                self.assign_lvalue(base, &current)
            }
            _ => Err(EvalError::new("left side of assignment is not an lvalue").into()),
        }
    }

    fn lvalue_type(&self, expr: &Expr) -> EResult<Type> {
        self.analyzed
            .expr_types
            .get(&expr.id)
            .copied()
            .ok_or_else(|| EvalError::new("internal: untyped assignment target").into())
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        a: &Expr,
        b: &Expr,
        expr: &Expr,
    ) -> EResult<Value> {
        use BinOp::*;
        if op == And {
            let left = self.eval_expr(a)?;
            if !left.truthy() {
                return Ok(Value::bool(false));
            }
            let right = self.eval_expr(b)?;
            return Ok(Value::bool(right.truthy()));
        }
        if op == Or {
            let left = self.eval_expr(a)?;
            if left.truthy() {
                return Ok(Value::bool(true));
            }
            let right = self.eval_expr(b)?;
            return Ok(Value::bool(right.truthy()));
        }
        let left = self.eval_expr(a)?;
        let right = self.eval_expr(b)?;
        let at = self.analyzed.type_of(a);
        let bt = self.analyzed.type_of(b);
        let result_ty = self.analyzed.type_of(expr);
        if at.matrix_size().is_some() || bt.matrix_size().is_some() {
            return self.eval_matrix_binary(op, &left, &right, at, bt, result_ty);
        }
        match op {
            Lt | Le | Gt | Ge | Eq | Ne => {
                let l = left.scalar();
                let r = right.scalar();
                let result = match op {
                    Lt => l < r,
                    Le => l <= r,
                    Gt => l > r,
                    Ge => l >= r,
                    Eq => l == r,
                    Ne => l != r,
                    _ => unreachable!(),
                };
                Ok(Value::bool(result))
            }
            Add | Sub | Mul | Div => {
                let lanes = result_ty.lanes();
                let mut data = Vec::with_capacity(lanes);
                for i in 0..lanes {
                    let l = left.component(if left.ty.lanes() == 1 { 0 } else { i });
                    let r = right.component(if right.ty.lanes() == 1 { 0 } else { i });
                    data.push(match op {
                        Add => l + r,
                        Sub => l - r,
                        Mul => l * r,
                        Div => l / r,
                        _ => unreachable!(),
                    });
                }
                Ok(Value::new(result_ty, data))
            }
            And | Or => unreachable!(),
        }
    }

    fn eval_matrix_binary(
        &self,
        op: BinOp,
        a: &Value,
        b: &Value,
        at: Type,
        bt: Type,
        result_ty: Type,
    ) -> EResult<Value> {
        let n = at
            .matrix_size()
            .or_else(|| bt.matrix_size())
            .unwrap_or(1);
        match (at.matrix_size(), bt.matrix_size(), op) {
            (Some(_), Some(_), BinOp::Add) | (Some(_), Some(_), BinOp::Sub) => {
                let mut data = a.data.clone();
                for (i, component) in data.iter_mut().enumerate() {
                    *component = if op == BinOp::Add {
                        *component + b.data[i]
                    } else {
                        *component - b.data[i]
                    };
                }
                Ok(Value::new(result_ty, data))
            }
            (Some(_), Some(_), BinOp::Mul) => {
                let mut data = vec![0.0; n * n];
                for column in 0..n {
                    for row in 0..n {
                        let mut sum = 0.0;
                        for k in 0..n {
                            sum += a.data[k * n + row] * b.data[column * n + k];
                        }
                        data[column * n + row] = sum;
                    }
                }
                Ok(Value::new(result_ty, data))
            }
            (Some(_), None, BinOp::Mul) if bt.lanes() == n => {
                let mut data = vec![0.0; n];
                for row in 0..n {
                    let mut sum = 0.0;
                    for column in 0..n {
                        sum += a.data[column * n + row] * b.component(column);
                    }
                    data[row] = sum;
                }
                Ok(Value::new(result_ty, data))
            }
            (Some(_), None, BinOp::Mul) if bt.lanes() == 1 => {
                let scalar = b.scalar();
                let data = a.data.iter().map(|v| v * scalar).collect();
                Ok(Value::new(result_ty, data))
            }
            (None, Some(_), BinOp::Mul) if at.lanes() == 1 => {
                let scalar = a.scalar();
                let data = b.data.iter().map(|v| v * scalar).collect();
                Ok(Value::new(result_ty, data))
            }
            _ => Err(EvalError::new(format!(
                "matrix operator {} is not defined for {at} and {bt}",
                op.symbol()
            ))
            .into()),
        }
    }

    fn eval_constructor(&mut self, target: Type, args: &[Expr]) -> EResult<Value> {
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.eval_expr(arg)?);
        }
        match target {
            Type::Float => {
                let v = values.first().map(|v| v.scalar()).unwrap_or(0.0);
                Ok(Value::float(v))
            }
            Type::Int => {
                // Ints are stored as FP32 throughout the GPU, including casts.
                let v = values.first().map(|v| v.scalar()).unwrap_or(0.0);
                Ok(Value::new(Type::Int, vec![v]))
            }
            Type::Bool => {
                let v = values.first().map(|v| v.truthy()).unwrap_or(false);
                Ok(Value::bool(v))
            }
            Type::Vec2 | Type::Vec3 | Type::Vec4 => {
                let lanes = target.lanes();
                let mut data = Vec::with_capacity(lanes);
                if values.len() == 1 && values[0].ty.lanes() == 1 {
                    let scalar = values[0].scalar();
                    data.resize(lanes, scalar);
                } else {
                    for value in &values {
                        for component in &value.data {
                            if data.len() < lanes {
                                data.push(*component);
                            }
                        }
                    }
                }
                if data.len() != lanes {
                    return Err(EvalError::new(format!(
                        "{target} constructor has {} components",
                        data.len()
                    ))
                    .into());
                }
                Ok(Value::new(target, data))
            }
            Type::Mat2 | Type::Mat3 | Type::Mat4 => {
                let n = target.matrix_size().unwrap_or(1);
                let mut data = vec![0.0; n * n];
                if values.len() == 1 {
                    let value = &values[0];
                    if value.ty.matrix_size().is_some() {
                        data.copy_from_slice(&value.data[..n * n]);
                    } else {
                        let scalar = value.scalar();
                        for i in 0..n {
                            data[i * n + i] = scalar;
                        }
                    }
                } else if values.len() == n
                    && values
                        .iter()
                        .all(|v| v.ty.is_numeric() && v.ty.lanes() == n)
                {
                    for (column, value) in values.iter().enumerate() {
                        data[column * n..column * n + n]
                            .copy_from_slice(&value.data[..n]);
                    }
                } else if values.len() == n * n {
                    for (i, value) in values.iter().enumerate() {
                        data[i] = value.scalar();
                    }
                } else {
                    return Err(EvalError::new(format!(
                        "invalid {target} constructor arity"
                    ))
                    .into());
                }
                Ok(Value::new(target, data))
            }
            Type::Void | Type::Sampler2D => {
                Err(EvalError::new("invalid constructor").into())
            }
        }
    }

    fn eval_call(&mut self, name: &str, args: &[Expr], expr: &Expr) -> EResult<Value> {
        if name == "texture" || name == "textureLod" {
            let sampler = match args.first().map(|arg| &arg.kind) {
                Some(ExprKind::Ident(sampler)) => sampler.clone(),
                _ => {
                    return Err(EvalError::new(
                        "texture sampler must be a uniform sampler2D identifier",
                    )
                    .into())
                }
            };
            let uv = self.eval_expr(&args[1])?;
            let lod = if name == "textureLod" {
                Some(self.eval_expr(&args[2])?.scalar())
            } else {
                None
            };
            let sample = self
                .textures
                .sample(&sampler, uv.component(0), uv.component(1), lod);
            return Ok(Value::vec4(sample[0], sample[1], sample[2], sample[3]));
        }
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.eval_expr(arg)?);
        }
        if let Some(result) = self.eval_builtin(name, &values, expr)? {
            return Ok(result);
        }
        let function = self
            .analyzed
            .ast
            .functions
            .iter()
            .find(|f| f.name == name)
            .cloned()
            .ok_or_else(|| EvalError::new(format!("unknown function `{name}`")))?;
        self.eval_function(&function, values)
    }

    fn eval_builtin(
        &self,
        name: &str,
        args: &[Value],
        expr: &Expr,
    ) -> EResult<Option<Value>> {
        let result_ty = self.analyzed.type_of(expr);
        let one = |i: usize| args.get(i).cloned().unwrap_or_else(|| Value::float(0.0));
        let lane_map = |value: &Value, f: &dyn Fn(f32) -> f32, ty: Type| {
            let mut data = Vec::with_capacity(value.data.len());
            for component in &value.data {
                data.push(f(*component));
            }
            Value::new(ty, data)
        };
        let zip = |a: &Value, b: &Value, f: &dyn Fn(f32, f32) -> f32, ty: Type| {
            let lanes = ty.lanes().max(1);
            let mut data = Vec::with_capacity(lanes);
            for i in 0..lanes {
                let l = a.component(if a.ty.lanes() == 1 { 0 } else { i });
                let r = b.component(if b.ty.lanes() == 1 { 0 } else { i });
                data.push(f(l, r));
            }
            Value::new(ty, data)
        };
        let zip3 = |a: &Value,
                    b: &Value,
                    c: &Value,
                    f: &dyn Fn(f32, f32, f32) -> f32,
                    ty: Type| {
            let lanes = ty.lanes().max(1);
            let mut data = Vec::with_capacity(lanes);
            for i in 0..lanes {
                let x = a.component(if a.ty.lanes() == 1 { 0 } else { i });
                let y = b.component(if b.ty.lanes() == 1 { 0 } else { i });
                let z = c.component(if c.ty.lanes() == 1 { 0 } else { i });
                data.push(f(x, y, z));
            }
            Value::new(ty, data)
        };
        let result = match name {
            "dot" => {
                let a = one(0);
                let b = one(1);
                let lanes = a.ty.lanes();
                let mut sum = 0.0;
                for i in 0..lanes {
                    sum += a.component(i) * b.component(i);
                }
                Value::float(sum)
            }
            "cross" => {
                let a = one(0);
                let b = one(1);
                Value::vec3(
                    a.component(1) * b.component(2) - a.component(2) * b.component(1),
                    a.component(2) * b.component(0) - a.component(0) * b.component(2),
                    a.component(0) * b.component(1) - a.component(1) * b.component(0),
                )
            }
            "length" => {
                let a = one(0);
                let mut sum = 0.0;
                for component in &a.data {
                    sum += component * component;
                }
                Value::float(sum.sqrt())
            }
            "distance" => {
                let a = one(0);
                let b = one(1);
                let mut sum = 0.0;
                for i in 0..a.ty.lanes() {
                    let d = a.component(i) - b.component(i);
                    sum += d * d;
                }
                Value::float(sum.sqrt())
            }
            "normalize" => {
                let a = one(0);
                let mut sum = 0.0;
                for component in &a.data {
                    sum += component * component;
                }
                let inv = 1.0 / sum.sqrt();
                let data = a.data.iter().map(|v| v * inv).collect();
                Value::new(result_ty, data)
            }
            "mix" => {
                let a = one(0);
                let b = one(1);
                let t = one(2);
                let data = (0..a.ty.lanes())
                    .map(|i| {
                        let factor = if t.ty.lanes() == 1 {
                            t.scalar()
                        } else {
                            t.component(i)
                        };
                        a.component(i) * (1.0 - factor) + b.component(i) * factor
                    })
                    .collect();
                Value::new(result_ty, data)
            }
            "clamp" => {
                let x = one(0);
                let lo = one(1);
                let hi = one(2);
                zip3(&x, &lo, &hi, &|x, lo, hi| x.max(lo).min(hi), result_ty)
            }
            "min" => zip(&one(0), &one(1), &|a, b| a.min(b), result_ty),
            "max" => zip(&one(0), &one(1), &|a, b| a.max(b), result_ty),
            "abs" => lane_map(&one(0), &|v| v.abs(), result_ty),
            "floor" => lane_map(&one(0), &|v| v.floor(), result_ty),
            "fract" => lane_map(&one(0), &|v| v - v.floor(), result_ty),
            "sin" => lane_map(&one(0), &|v| v.sin(), result_ty),
            "cos" => lane_map(&one(0), &|v| v.cos(), result_ty),
            "tan" => lane_map(&one(0), &|v| v.tan(), result_ty),
            "sqrt" => lane_map(&one(0), &|v| v.sqrt(), result_ty),
            "inversesqrt" => lane_map(&one(0), &|v| 1.0 / v.sqrt(), result_ty),
            "exp" => lane_map(&one(0), &|v| v.exp(), result_ty),
            "log" => lane_map(&one(0), &|v| v.ln(), result_ty),
            "sign" => lane_map(
                &one(0),
                &|v| {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                },
                result_ty,
            ),
            "pow" => zip(&one(0), &one(1), &|a, b| a.powf(b), result_ty),
            "mod" => zip(
                &one(0),
                &one(1),
                &|a, b| a - b * (a / b).floor(),
                result_ty,
            ),
            "step" => {
                let edge = one(0);
                let x = one(1);
                zip(&x, &edge, &|x, edge| if x < edge { 0.0 } else { 1.0 }, result_ty)
            }
            "smoothstep" => {
                let e0 = one(0);
                let e1 = one(1);
                let x = one(2);
                let data = (0..result_ty.lanes().max(1))
                    .map(|i| {
                        let e0 = e0.component(if e0.ty.lanes() == 1 { 0 } else { i });
                        let e1 = e1.component(if e1.ty.lanes() == 1 { 0 } else { i });
                        let x = x.component(if x.ty.lanes() == 1 { 0 } else { i });
                        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    })
                    .collect();
                Value::new(result_ty, data)
            }
            "reflect" => {
                let incident = one(0);
                let normal = one(1);
                let mut dot = 0.0;
                for i in 0..incident.ty.lanes() {
                    dot += normal.component(i) * incident.component(i);
                }
                let data = (0..incident.ty.lanes())
                    .map(|i| incident.component(i) - 2.0 * dot * normal.component(i))
                    .collect();
                Value::new(result_ty, data)
            }
            _ => return Ok(None),
        };
        Ok(Some(result))
    }
}

fn rhs_lanes_ok(value: &Value, lanes: usize) -> bool {
    value.ty.is_numeric() && (value.ty.lanes() == lanes || value.ty.lanes() == 1)
}

fn coerce(value: &Value, target: Type) -> Option<Value> {
    if value.ty == target {
        return Some(value.clone());
    }
    if value.ty == Type::Int && target == Type::Float {
        return Some(Value::new(target, value.data.clone()));
    }
    None
}

fn coerce_assign(value: &Value, target: Type) -> Option<Value> {
    if let Some(value) = coerce(value, target) {
        return Some(value);
    }
    if value.ty.is_numeric() && value.ty.lanes() == 1 && target.is_numeric() {
        let lanes = target.lanes();
        if lanes >= 2 {
            return Some(Value::new(target, vec![value.scalar(); lanes]));
        }
    }
    None
}

fn swizzle_lanes(field: &str) -> Option<Vec<usize>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;
    use crate::types::analyze;
    use photon_gpu::Stage;

    fn eval_src(src: &str, globals: Vec<(&str, Value)>) -> EvalOutput {
        let analyzed = analyze(parse(Stage::Fragment, src).unwrap()).unwrap();
        let map: BTreeMap<String, Value> = globals
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect();
        evaluate(&analyzed, map, &NoTextureBinding).unwrap()
    }

    #[test]
    fn arithmetic_and_swizzles() {
        let out = eval_src(
            "void main() { vec4 c = vec4(1.0, 2.0, 3.0, 4.0); c.yz = c.zy + 1.0; gl_FragColor = c; }",
            vec![],
        );
        let color = out.global("gl_FragColor").unwrap();
        assert_eq!(color.data, vec![1.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn loops_and_functions() {
        let src = r#"
            float sq(float x) { return x * x; }
            void main() {
                float s = 0.0;
                for (int i = 0; i < 5; i++) { s += sq(float(i)); }
                gl_FragColor = vec4(s);
            }
        "#;
        let out = eval_src(src, vec![]);
        assert_eq!(out.global("gl_FragColor").unwrap().scalar(), 30.0);
    }

    #[test]
    fn matrices() {
        let src = r#"
            void main() {
                mat2 a = mat2(vec2(1.0, 2.0), vec2(3.0, 4.0));
                mat2 b = mat2(vec2(5.0, 6.0), vec2(7.0, 8.0));
                gl_FragColor = vec4(a * b * vec2(1.0, 1.0), 0.0, 1.0);
            }
        "#;
        let out = eval_src(src, vec![]);
        assert_eq!(out.global("gl_FragColor").unwrap().data, vec![54.0, 80.0, 0.0, 1.0]);
    }

    #[test]
    fn branch_and_discard() {
        let src = r#"
            void main() {
                if (gl_FragCoord.x < 0.5) { discard; }
                gl_FragColor = vec4(gl_FragCoord.xy, 0.0, 1.0);
            }
        "#;
        let out = eval_src(
            src,
            vec![("gl_FragCoord", Value::vec4(0.0, 0.0, 0.0, 1.0))],
        );
        assert!(out.discarded);
        let out = eval_src(
            src,
            vec![("gl_FragCoord", Value::vec4(2.0, 3.0, 0.0, 1.0))],
        );
        assert!(!out.discarded);
        assert_eq!(out.global("gl_FragColor").unwrap().data, vec![2.0, 3.0, 0.0, 1.0]);
    }

    #[test]
    fn builtins() {
        let src = r#"
            void main() {
                vec3 a = vec3(3.0, 0.0, 4.0);
                gl_FragColor = vec4(length(a), dot(normalize(a), vec3(0.0, 0.0, 1.0)), clamp(5.0, 0.0, 2.0), mix(0.0, 1.0, 0.25));
            }
        "#;
        let out = eval_src(src, vec![]);
        let data = &out.global("gl_FragColor").unwrap().data;
        assert!((data[0] - 5.0).abs() < 1e-6);
        assert!((data[1] - 0.8).abs() < 1e-6);
        assert_eq!(data[2], 2.0);
        assert_eq!(data[3], 0.25);
    }
}
