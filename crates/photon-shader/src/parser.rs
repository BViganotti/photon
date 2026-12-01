//! Recursive-descent parser for the Photon shader language.
//!
//! The grammar is a strict, small GLSL subset. Parsing assigns every expression
//! a stable id so the type checker can annotate types for code generation.
//! Nesting and source size are bounded.

use photon_gpu::Stage;

use crate::ast::{
    BinOp, Expr, ExprKind, Function, GlobalDecl, Param, ProgramAst, Qualifier, Span, Stmt,
    StmtKind, Type, UnOp,
};
use crate::error::{SResult, ShaderError};
use crate::lexer::{lex, Token, TokenKind};

/// Maximum expression/statement nesting.
pub const MAX_DEPTH: usize = 64;

/// Parse a shader source.
pub fn parse(stage: Stage, source: &str) -> SResult<ProgramAst> {
    let tokens = lex(stage, source)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        next_id: 1,
        depth: 0,
        stage,
    };
    parser.parse_program()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    next_id: u32,
    depth: usize,
    stage: Stage,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn advance(&mut self) -> Token {
        let token = self.tokens[self.pos.min(self.tokens.len() - 1)].clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        token
    }

    fn span(&self) -> Span {
        self.peek().span
    }

    fn error(&self, span: Span, message: impl Into<String>) -> ShaderError {
        ShaderError::new(self.stage, span.line, span.col, message)
    }

    fn current_error(&self, message: impl Into<String>) -> ShaderError {
        self.error(self.span(), message)
    }

    fn at_punct(&self, c: char) -> bool {
        matches!(self.peek_kind(), TokenKind::Punct(p) if *p == c)
    }

    fn at_ident(&self, name: &str) -> bool {
        matches!(self.peek_kind(), TokenKind::Ident(s) if s == name)
    }

    fn eat_punct(&mut self, c: char) -> bool {
        if self.at_punct(c) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn eat_ident(&mut self, name: &str) -> bool {
        if self.at_ident(name) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, c: char) -> SResult<Span> {
        if self.at_punct(c) {
            Ok(self.advance().span)
        } else {
            Err(self.current_error(format!("expected `{c}`, found {}", self.peek().describe())))
        }
    }

    fn expect_name(&mut self) -> SResult<(String, Span)> {
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if is_reserved(&name) {
                return Err(self.current_error(format!("`{name}` is a reserved word")));
            }
            let span = self.advance().span;
            Ok((name, span))
        } else {
            Err(self.current_error(format!(
                "expected an identifier, found {}",
                self.peek().describe()
            )))
        }
    }

    fn bump_depth(&mut self) -> SResult<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            Err(self.current_error(format!("nesting exceeds {MAX_DEPTH} levels")))
        } else {
            Ok(())
        }
    }

    fn drop_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn new_expr(&mut self, kind: ExprKind, span: Span) -> Expr {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        Expr::new(id, kind, span)
    }

    fn parse_program(&mut self) -> SResult<ProgramAst> {
        let mut globals = Vec::new();
        let mut functions = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::Eof) {
            if self.at_punct(';') {
                self.advance();
                continue;
            }
            let span = self.span();
            if self.at_qualifier() {
                let qualifier = self.parse_qualifier()?;
                let ty = self.parse_type()?;
                let (name, name_span) = self.expect_name()?;
                let init = if self.eat_punct('=') {
                    Some(self.parse_expression()?)
                } else {
                    None
                };
                self.expect_punct(';')?;
                globals.push(GlobalDecl {
                    qualifier,
                    ty,
                    name,
                    init,
                    span: name_span,
                });
            } else {
                let ty = self.parse_type()?;
                let (name, name_span) = self.expect_name()?;
                if self.at_punct('(') {
                    let mut params = Vec::new();
                    self.expect_punct('(')?;
                    if !self.at_punct(')') {
                        loop {
                            let p_ty = self.parse_type()?;
                            let (p_name, p_span) = self.expect_name()?;
                            params.push(Param {
                                ty: p_ty,
                                name: p_name,
                                span: p_span,
                            });
                            if !self.eat_punct(',') {
                                break;
                            }
                        }
                    }
                    self.expect_punct(')')?;
                    if self.at_punct(';') {
                        return Err(self.current_error(
                            "function prototypes are not supported; define the function",
                        ));
                    }
                    let body = self.parse_block()?;
                    functions.push(Function {
                        name,
                        return_type: ty,
                        params,
                        body,
                        span: name_span,
                    });
                } else {
                    let _ = span;
                    return Err(self.error(
                        name_span,
                        "global variables require `const`, `uniform`, `attribute` or `varying`",
                    ));
                }
            }
        }
        Ok(ProgramAst {
            globals,
            functions,
            stage: self.stage,
        })
    }

    fn at_qualifier(&self) -> bool {
        matches!(
            self.peek_kind(),
            TokenKind::Ident(s)
                if s == "const" || s == "uniform" || s == "attribute" || s == "varying"
        )
    }

    fn parse_qualifier(&mut self) -> SResult<Qualifier> {
        let span = self.span();
        let name = match self.peek_kind() {
            TokenKind::Ident(s) => s.clone(),
            _ => return Err(self.current_error("expected a storage qualifier")),
        };
        let q = match name.as_str() {
            "const" => Qualifier::Const,
            "uniform" => Qualifier::Uniform,
            "attribute" => Qualifier::Attribute,
            "varying" => Qualifier::Varying,
            _ => return Err(self.error(span, "expected a storage qualifier")),
        };
        self.advance();
        Ok(q)
    }

    fn parse_type(&mut self) -> SResult<Type> {
        let span = self.span();
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if let Some(ty) = Type::from_name(&name) {
                self.advance();
                return Ok(ty);
            }
        }
        Err(self.error(
            span,
            format!("expected a type, found {}", self.peek().describe()),
        ))
    }

    fn parse_block(&mut self) -> SResult<Stmt> {
        let span = self.expect_punct('{')?;
        let mut body = Vec::new();
        while !self.at_punct('}') {
            if matches!(self.peek_kind(), TokenKind::Eof) {
                return Err(self.current_error("unclosed block; expected `}`"));
            }
            body.push(self.parse_statement()?);
        }
        self.expect_punct('}')?;
        Ok(Stmt::new(StmtKind::Block(body), span))
    }

    fn parse_statement(&mut self) -> SResult<Stmt> {
        self.bump_depth()?;
        let result = self.parse_statement_inner();
        self.drop_depth();
        result
    }

    fn parse_statement_inner(&mut self) -> SResult<Stmt> {
        let span = self.span();
        if self.at_punct('{') {
            return self.parse_block();
        }
        if self.eat_punct(';') {
            return Ok(Stmt::new(StmtKind::Empty, span));
        }
        if self.eat_ident("if") {
            self.expect_punct('(')?;
            let cond = self.parse_expression()?;
            self.expect_punct(')')?;
            let then = Box::new(self.parse_statement()?);
            let otherwise = if self.eat_ident("else") {
                Some(Box::new(self.parse_statement()?))
            } else {
                None
            };
            return Ok(Stmt::new(
                StmtKind::If {
                    cond,
                    then,
                    otherwise,
                },
                span,
            ));
        }
        if self.eat_ident("for") {
            self.expect_punct('(')?;
            let init = if self.at_punct(';') {
                self.advance();
                None
            } else if self.at_type_or_const() {
                Some(Box::new(self.parse_declaration()?))
            } else {
                let e = self.parse_expression()?;
                self.expect_punct(';')?;
                Some(Box::new(Stmt::new(StmtKind::Expr(e), span)))
            };
            let cond = if self.at_punct(';') {
                None
            } else {
                Some(self.parse_expression()?)
            };
            self.expect_punct(';')?;
            let step = if self.at_punct(')') {
                None
            } else {
                Some(self.parse_expression()?)
            };
            self.expect_punct(')')?;
            let body = Box::new(self.parse_statement()?);
            return Ok(Stmt::new(
                StmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                },
                span,
            ));
        }
        if self.eat_ident("while") {
            self.expect_punct('(')?;
            let cond = self.parse_expression()?;
            self.expect_punct(')')?;
            let body = Box::new(self.parse_statement()?);
            return Ok(Stmt::new(StmtKind::While { cond, body }, span));
        }
        if self.eat_ident("return") {
            let value = if self.at_punct(';') {
                None
            } else {
                Some(self.parse_expression()?)
            };
            self.expect_punct(';')?;
            return Ok(Stmt::new(StmtKind::Return(value), span));
        }
        if self.eat_ident("discard") {
            self.expect_punct(';')?;
            return Ok(Stmt::new(StmtKind::Discard, span));
        }
        if self.eat_ident("break") {
            self.expect_punct(';')?;
            return Ok(Stmt::new(StmtKind::Break, span));
        }
        if self.eat_ident("continue") {
            self.expect_punct(';')?;
            return Ok(Stmt::new(StmtKind::Continue, span));
        }
        if self.at_type_or_const() {
            return self.parse_declaration();
        }
        let expr = self.parse_expression()?;
        self.expect_punct(';')?;
        Ok(Stmt::new(StmtKind::Expr(expr), span))
    }

    fn at_type_or_const(&self) -> bool {
        if self.at_ident("const") {
            return true;
        }
        matches!(self.peek_kind(), TokenKind::Ident(s) if Type::from_name(s).is_some() && s != "void")
    }

    fn parse_declaration(&mut self) -> SResult<Stmt> {
        let span = self.span();
        let is_const = self.eat_ident("const");
        let ty = self.parse_type()?;
        if ty == Type::Void {
            return Err(self.error(span, "a variable cannot have type void"));
        }
        let (name, _) = self.expect_name()?;
        let init = if self.eat_punct('=') {
            Some(self.parse_expression()?)
        } else {
            None
        };
        self.expect_punct(';')?;
        let _ = is_const;
        Ok(Stmt::new(StmtKind::Decl { ty, name, init }, span))
    }

    fn parse_expression(&mut self) -> SResult<Expr> {
        self.bump_depth()?;
        let result = self.parse_assignment();
        self.drop_depth();
        result
    }

    fn parse_assignment(&mut self) -> SResult<Expr> {
        let lhs = self.parse_ternary()?;
        let span = lhs.span;
        let compound = match self.peek_kind() {
            TokenKind::Punct('=') => {
                self.advance();
                let rhs = self.parse_assignment()?;
                return Ok(self.new_expr(
                    ExprKind::Assign(Box::new(lhs), Box::new(rhs)),
                    span,
                ));
            }
            TokenKind::PlusEq => Some(BinOp::Add),
            TokenKind::MinusEq => Some(BinOp::Sub),
            TokenKind::StarEq => Some(BinOp::Mul),
            TokenKind::SlashEq => Some(BinOp::Div),
            _ => None,
        };
        if let Some(op) = compound {
            self.advance();
            let rhs = self.parse_assignment()?;
            let read = self.fresh_clone(&lhs);
            let value = self.new_expr(
                ExprKind::Binary(op, Box::new(read), Box::new(rhs)),
                span,
            );
            return Ok(self.new_expr(ExprKind::Assign(Box::new(lhs), Box::new(value)), span));
        }
        Ok(lhs)
    }

    fn parse_ternary(&mut self) -> SResult<Expr> {
        let cond = self.parse_binary(0)?;
        if self.eat_punct('?') {
            let span = cond.span;
            let then = self.parse_assignment()?;
            self.expect_punct(':')?;
            let otherwise = self.parse_assignment()?;
            Ok(self.new_expr(
                ExprKind::Ternary(Box::new(cond), Box::new(then), Box::new(otherwise)),
                span,
            ))
        } else {
            Ok(cond)
        }
    }

    fn parse_binary(&mut self, min_prec: u8) -> SResult<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let (op, prec) = match self.peek_kind() {
                TokenKind::OrOr => (BinOp::Or, 1),
                TokenKind::AndAnd => (BinOp::And, 2),
                TokenKind::EqEq => (BinOp::Eq, 3),
                TokenKind::NotEq => (BinOp::Ne, 3),
                TokenKind::Punct('<') => (BinOp::Lt, 4),
                TokenKind::Le => (BinOp::Le, 4),
                TokenKind::Punct('>') => (BinOp::Gt, 4),
                TokenKind::Ge => (BinOp::Ge, 4),
                TokenKind::Punct('+') => (BinOp::Add, 5),
                TokenKind::Punct('-') => (BinOp::Sub, 5),
                TokenKind::Punct('*') => (BinOp::Mul, 6),
                TokenKind::Punct('/') => (BinOp::Div, 6),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            self.advance();
            let rhs = self.parse_binary(prec + 1)?;
            let span = lhs.span;
            lhs = self.new_expr(ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> SResult<Expr> {
        let span = self.span();
        if self.eat_punct('!') {
            let expr = self.parse_unary()?;
            return Ok(self.new_expr(ExprKind::Unary(UnOp::Not, Box::new(expr)), span));
        }
        if self.eat_punct('-') {
            let expr = self.parse_unary()?;
            return Ok(self.new_expr(ExprKind::Unary(UnOp::Neg, Box::new(expr)), span));
        }
        if self.eat_punct('+') {
            return self.parse_unary();
        }
        if matches!(self.peek_kind(), TokenKind::PlusPlus) {
            self.advance();
            let target = self.parse_unary()?;
            let read = self.fresh_clone(&target);
            let one = self.new_expr(ExprKind::FloatLit(1.0), span);
            let value = self.new_expr(
                ExprKind::Binary(BinOp::Add, Box::new(read), Box::new(one)),
                span,
            );
            return Ok(self.new_expr(
                ExprKind::Assign(Box::new(target), Box::new(value)),
                span,
            ));
        }
        if matches!(self.peek_kind(), TokenKind::MinusMinus) {
            self.advance();
            let target = self.parse_unary()?;
            let read = self.fresh_clone(&target);
            let one = self.new_expr(ExprKind::FloatLit(1.0), span);
            let value = self.new_expr(
                ExprKind::Binary(BinOp::Sub, Box::new(read), Box::new(one)),
                span,
            );
            return Ok(self.new_expr(
                ExprKind::Assign(Box::new(target), Box::new(value)),
                span,
            ));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> SResult<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat_punct('.') {
                let (field, _) = self.expect_field_name()?;
                let span = expr.span;
                expr = self.new_expr(ExprKind::Field(Box::new(expr), field), span);
            } else if self.eat_punct('[') {
                let span = expr.span;
                let index = self.parse_expression()?;
                self.expect_punct(']')?;
                expr = self.new_expr(
                    ExprKind::Index(Box::new(expr), Box::new(index)),
                    span,
                );
            } else if matches!(self.peek_kind(), TokenKind::PlusPlus) {
                self.advance();
                let span = expr.span;
                let read = self.fresh_clone(&expr);
                let one = self.new_expr(ExprKind::FloatLit(1.0), span);
                let value = self.new_expr(
                    ExprKind::Binary(BinOp::Add, Box::new(read), Box::new(one)),
                    span,
                );
                expr = self.new_expr(
                    ExprKind::Assign(Box::new(expr), Box::new(value)),
                    span,
                );
            } else if matches!(self.peek_kind(), TokenKind::MinusMinus) {
                self.advance();
                let span = expr.span;
                let read = self.fresh_clone(&expr);
                let one = self.new_expr(ExprKind::FloatLit(1.0), span);
                let value = self.new_expr(
                    ExprKind::Binary(BinOp::Sub, Box::new(read), Box::new(one)),
                    span,
                );
                expr = self.new_expr(
                    ExprKind::Assign(Box::new(expr), Box::new(value)),
                    span,
                );
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn expect_field_name(&mut self) -> SResult<(String, Span)> {
        // Field names may be keywords such as `.r`? Only swizzle letters are
        // allowed in practice; keep any identifier but reject reserved words.
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if name == "true" || name == "false" {
                return Err(self.current_error("expected a swizzle or field name"));
            }
            let span = self.advance().span;
            Ok((name, span))
        } else {
            Err(self.current_error("expected a swizzle or field name"))
        }
    }

    fn parse_primary(&mut self) -> SResult<Expr> {
        let span = self.span();
        match self.peek_kind().clone() {
            TokenKind::Float(v) => {
                self.advance();
                Ok(self.new_expr(ExprKind::FloatLit(v), span))
            }
            TokenKind::Int(v) => {
                self.advance();
                Ok(self.new_expr(ExprKind::IntLit(v), span))
            }
            TokenKind::Ident(name) => {
                if name == "true" || name == "false" {
                    self.advance();
                    return Ok(self.new_expr(ExprKind::BoolLit(name == "true"), span));
                }
                if let Some(ty) = Type::from_name(&name) {
                    self.advance();
                    if ty == Type::Void {
                        return Err(self.error(span, "`void` cannot be constructed"));
                    }
                    self.expect_punct('(')?;
                    let args = self.parse_args()?;
                    return Ok(self.new_expr(ExprKind::Constructor(ty, args), span));
                }
                self.advance();
                if self.eat_punct('(') {
                    let args = self.parse_args()?;
                    Ok(self.new_expr(ExprKind::Call(name, args), span))
                } else {
                    Ok(self.new_expr(ExprKind::Ident(name), span))
                }
            }
            TokenKind::Punct('(') => {
                self.advance();
                let expr = self.parse_expression()?;
                self.expect_punct(')')?;
                Ok(expr)
            }
            other => Err(self.error(
                span,
                format!("expected an expression, found {}", token_desc(&other)),
            )),
        }
    }

    fn parse_args(&mut self) -> SResult<Vec<Expr>> {
        let mut args = Vec::new();
        if self.at_punct(')') {
            self.advance();
            return Ok(args);
        }
        loop {
            args.push(self.parse_expression()?);
            if self.eat_punct(',') {
                continue;
            }
            if self.eat_punct(')') {
                break;
            }
            return Err(self.current_error(format!(
                "expected `,` or `)`, found {}",
                self.peek().describe()
            )));
        }
        Ok(args)
    }

    fn fresh_clone(&mut self, expr: &Expr) -> Expr {
        let kind = match &expr.kind {
            ExprKind::FloatLit(v) => ExprKind::FloatLit(*v),
            ExprKind::IntLit(v) => ExprKind::IntLit(*v),
            ExprKind::BoolLit(v) => ExprKind::BoolLit(*v),
            ExprKind::Ident(name) => ExprKind::Ident(name.clone()),
            ExprKind::Field(base, field) => {
                ExprKind::Field(Box::new(self.fresh_clone(base)), field.clone())
            }
            ExprKind::Index(base, index) => ExprKind::Index(
                Box::new(self.fresh_clone(base)),
                Box::new(self.fresh_clone(index)),
            ),
            ExprKind::Call(name, args) => ExprKind::Call(
                name.clone(),
                args.iter().map(|a| self.fresh_clone(a)).collect(),
            ),
            ExprKind::Constructor(ty, args) => ExprKind::Constructor(
                *ty,
                args.iter().map(|a| self.fresh_clone(a)).collect(),
            ),
            ExprKind::Unary(op, e) => {
                ExprKind::Unary(*op, Box::new(self.fresh_clone(e)))
            }
            ExprKind::Binary(op, a, b) => ExprKind::Binary(
                *op,
                Box::new(self.fresh_clone(a)),
                Box::new(self.fresh_clone(b)),
            ),
            ExprKind::Assign(a, b) => ExprKind::Assign(
                Box::new(self.fresh_clone(a)),
                Box::new(self.fresh_clone(b)),
            ),
            ExprKind::Ternary(c, a, b) => ExprKind::Ternary(
                Box::new(self.fresh_clone(c)),
                Box::new(self.fresh_clone(a)),
                Box::new(self.fresh_clone(b)),
            ),
        };
        self.new_expr(kind, expr.span)
    }
}

fn token_desc(kind: &TokenKind) -> String {
    Token { kind: kind.clone(), span: Span::default() }.describe()
}

fn is_reserved(name: &str) -> bool {
    matches!(
        name,
        "if" | "else"
            | "for"
            | "while"
            | "return"
            | "discard"
            | "break"
            | "continue"
            | "const"
            | "uniform"
            | "attribute"
            | "varying"
            | "void"
            | "bool"
            | "int"
            | "float"
            | "vec2"
            | "vec3"
            | "vec4"
            | "mat2"
            | "mat3"
            | "mat4"
            | "sampler2D"
            | "true"
            | "false"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vertex_shader() {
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
        let ast = parse(Stage::Vertex, src).unwrap();
        assert_eq!(ast.globals.len(), 4);
        assert_eq!(ast.functions.len(), 1);
        assert_eq!(ast.functions[0].name, "main");
    }

    #[test]
    fn parses_control_flow_and_functions() {
        let src = r#"
            uniform float u_x;
            float twice(float v) { return v * 2.0; }
            void main() {
                float s = 0.0;
                for (int i = 0; i < 3; i++) {
                    if (i == 1) { continue; } else { s += twice(float(i)); }
                }
                while (s < 10.0) { s = s + 1.0; if (s > 8.0) break; }
                gl_FragColor = vec4(s, u_x, 0.0, 1.0);
            }
        "#;
        let ast = parse(Stage::Fragment, src).unwrap();
        assert_eq!(ast.functions.len(), 2);
        assert_eq!(ast.globals.len(), 1);
    }

    #[test]
    fn error_positions_are_exact() {
        let e = parse(Stage::Fragment, "void main() {\n  float x = ;\n}\n").unwrap_err();
        assert_eq!((e.line, e.col), (2, 13));
        let e = parse(Stage::Vertex, "void main() { gl_Position = vec4(0.0,); }\n").unwrap_err();
        assert!(e.message.contains("expected"));
        let e = parse(Stage::Vertex, "float x;\n").unwrap_err();
        assert_eq!((e.line, e.col), (1, 7));
        assert!(e.message.contains("require"));
    }

    #[test]
    fn rejects_unclosed_block() {
        let e = parse(Stage::Vertex, "void main() {\n").unwrap_err();
        assert_eq!(e.line, 2);
        assert!(e.message.contains("unclosed"));
    }

    #[test]
    fn depth_limit() {
        let mut src = String::from("void main() { float x = ");
        for _ in 0..200 {
            src.push('(');
        }
        src.push_str("1.0");
        for _ in 0..200 {
            src.push(')');
        }
        src.push_str("; }");
        let e = parse(Stage::Vertex, &src).unwrap_err();
        assert!(e.message.contains("nesting") || e.message.contains("expected"));
    }

    #[test]
    fn compound_assignment_desugars() {
        let ast = parse(Stage::Fragment, "void main() { float x = 1.0; x += 2.0; gl_FragColor = vec4(x); }").unwrap();
        let body = match &ast.functions[0].body.kind {
            StmtKind::Block(b) => b,
            _ => panic!(),
        };
        assert_eq!(body.len(), 3);
        assert!(matches!(
            body[1].kind,
            StmtKind::Expr(Expr {
                kind: ExprKind::Assign(_, _),
                ..
            })
        ));
    }

    #[test]
    fn bool_literals_and_ternary() {
        let ast = parse(
            Stage::Fragment,
            "void main() { float x = true ? 1.0 : 0.0; bool b = false; gl_FragColor = vec4(x); }",
        )
        .unwrap();
        assert_eq!(ast.functions.len(), 1);
    }
}
