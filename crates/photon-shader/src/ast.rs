//! Shader AST and source types.

use std::fmt;

/// Shader value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    Void,
    Bool,
    Int,
    Float,
    Vec2,
    Vec3,
    Vec4,
    Mat2,
    Mat3,
    Mat4,
    Sampler2D,
}

impl Type {
    /// Parse a type keyword.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "void" => Type::Void,
            "bool" => Type::Bool,
            "int" => Type::Int,
            "float" => Type::Float,
            "vec2" => Type::Vec2,
            "vec3" => Type::Vec3,
            "vec4" => Type::Vec4,
            "mat2" => Type::Mat2,
            "mat3" => Type::Mat3,
            "mat4" => Type::Mat4,
            "sampler2D" => Type::Sampler2D,
            _ => return None,
        })
    }

    /// Score type name.
    pub fn name(self) -> &'static str {
        match self {
            Type::Void => "void",
            Type::Bool => "bool",
            Type::Int => "int",
            Type::Float => "float",
            Type::Vec2 => "vec2",
            Type::Vec3 => "vec3",
            Type::Vec4 => "vec4",
            Type::Mat2 => "mat2",
            Type::Mat3 => "mat3",
            Type::Mat4 => "mat4",
            Type::Sampler2D => "sampler2D",
        }
    }

    /// Number of scalar components.
    pub fn components(self) -> usize {
        match self {
            Type::Void => 0,
            Type::Bool | Type::Int | Type::Float | Type::Sampler2D => 1,
            Type::Vec2 => 2,
            Type::Vec3 => 3,
            Type::Vec4 => 4,
            Type::Mat2 => 4,
            Type::Mat3 => 9,
            Type::Mat4 => 16,
        }
    }

    /// Vector lane count (`1` for scalars, `N` for a matrix column).
    pub fn lanes(self) -> usize {
        match self {
            Type::Vec2 => 2,
            Type::Vec3 => 3,
            Type::Vec4 => 4,
            Type::Mat2 => 2,
            Type::Mat3 => 3,
            Type::Mat4 => 4,
            _ => 1,
        }
    }

    /// Matrix dimension, if a matrix.
    pub fn matrix_size(self) -> Option<usize> {
        match self {
            Type::Mat2 => Some(2),
            Type::Mat3 => Some(3),
            Type::Mat4 => Some(4),
            _ => None,
        }
    }

    /// Whether the type is a numeric scalar or vector.
    pub fn is_numeric(self) -> bool {
        matches!(
            self,
            Type::Int | Type::Float | Type::Vec2 | Type::Vec3 | Type::Vec4
        )
    }

    /// Whether the type is a floating-point scalar, vector or matrix.
    pub fn is_float_based(self) -> bool {
        matches!(
            self,
            Type::Float
                | Type::Vec2
                | Type::Vec3
                | Type::Vec4
                | Type::Mat2
                | Type::Mat3
                | Type::Mat4
        )
    }

    /// Scalar type used for lanes.
    pub fn scalar(self) -> Type {
        match self {
            Type::Int => Type::Int,
            Type::Bool => Type::Bool,
            Type::Mat2 | Type::Mat3 | Type::Mat4 => Type::Float,
            Type::Vec2 | Type::Vec3 | Type::Vec4 | Type::Float | Type::Void => Type::Float,
            Type::Sampler2D => Type::Sampler2D,
        }
    }

    /// Vector type with `n` lanes, if valid.
    pub fn vector(n: usize) -> Option<Type> {
        match n {
            2 => Some(Type::Vec2),
            3 => Some(Type::Vec3),
            4 => Some(Type::Vec4),
            _ => None,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Storage qualifier of a global.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qualifier {
    Const,
    Uniform,
    Attribute,
    Varying,
}

impl Qualifier {
    /// Source keyword.
    pub fn name(self) -> &'static str {
        match self {
            Qualifier::Const => "const",
            Qualifier::Uniform => "uniform",
            Qualifier::Attribute => "attribute",
            Qualifier::Varying => "varying",
        }
    }
}

/// A source position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    /// 1-based line.
    pub line: u32,
    /// 1-based column.
    pub col: u32,
}

/// A top-level declaration.
#[derive(Clone, Debug)]
pub struct GlobalDecl {
    pub qualifier: Qualifier,
    pub ty: Type,
    pub name: String,
    pub init: Option<Expr>,
    pub span: Span,
}

/// A function parameter.
#[derive(Clone, Debug)]
pub struct Param {
    pub ty: Type,
    pub name: String,
    pub span: Span,
}

/// A function definition.
#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub return_type: Type,
    pub params: Vec<Param>,
    pub body: Stmt,
    pub span: Span,
}

/// A parsed shader.
#[derive(Clone, Debug)]
pub struct ProgramAst {
    pub globals: Vec<GlobalDecl>,
    pub functions: Vec<Function>,
    /// Stage converted from the source for diagnostics.
    pub stage: photon_gpu::Stage,
}

impl ProgramAst {
    /// Look up a function by name.
    pub fn function(&self, name: &str) -> Option<&Function> {
        self.functions.iter().find(|f| f.name == name)
    }
}

/// Unary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

/// Binary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

impl BinOp {
    /// Operator token.
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::And => "&&",
            BinOp::Or => "||",
        }
    }
}

/// An expression with a stable id and source position.
#[derive(Clone, Debug)]
pub struct Expr {
    pub id: u32,
    pub kind: ExprKind,
    pub span: Span,
}

/// Expression forms.
#[derive(Clone, Debug)]
pub enum ExprKind {
    FloatLit(f32),
    IntLit(i32),
    BoolLit(bool),
    Ident(String),
    /// Swizzle or field access.
    Field(Box<Expr>, String),
    /// Constant index into a vector or matrix.
    Index(Box<Expr>, Box<Expr>),
    /// Function or builtin call.
    Call(String, Vec<Expr>),
    /// Type constructor or cast.
    Constructor(Type, Vec<Expr>),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// Assignment; the left side must be an lvalue.
    Assign(Box<Expr>, Box<Expr>),
    /// Conditional expression.
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
}

/// A statement with a source position.
#[derive(Clone, Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

/// Statement forms.
#[derive(Clone, Debug)]
pub enum StmtKind {
    Empty,
    Decl {
        ty: Type,
        name: String,
        init: Option<Expr>,
    },
    Expr(Expr),
    Block(Vec<Stmt>),
    If {
        cond: Expr,
        then: Box<Stmt>,
        otherwise: Option<Box<Stmt>>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    Return(Option<Expr>),
    Discard,
    Break,
    Continue,
}

impl Expr {
    /// Construct an expression node.
    pub fn new(id: u32, kind: ExprKind, span: Span) -> Self {
        Self { id, kind, span }
    }
}

impl Stmt {
    /// Construct a statement node.
    pub fn new(kind: StmtKind, span: Span) -> Self {
        Self { kind, span }
    }
}
