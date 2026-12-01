//! Shader lexer with exact 1-based line/column tracking.

use photon_gpu::Stage;

use crate::ast::Span;
use crate::error::{SResult, ShaderError};

/// Maximum shader source size.
pub const MAX_SOURCE_BYTES: usize = 256 * 1024;

/// A lexical token.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    /// Identifier or keyword.
    Ident(String),
    /// Decimal integer literal.
    Int(i32),
    /// Decimal floating literal.
    Float(f32),
    /// Single punctuation character.
    Punct(char),
    PlusPlus,
    MinusMinus,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    EqEq,
    NotEq,
    Le,
    Ge,
    AndAnd,
    OrOr,
    /// End of input.
    Eof,
}

/// A token with source position.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    /// Human description for diagnostics.
    pub fn describe(&self) -> String {
        match &self.kind {
            TokenKind::Ident(s) => format!("`{s}`"),
            TokenKind::Int(v) => format!("`{v}`"),
            TokenKind::Float(v) => format!("`{v}`"),
            TokenKind::Punct(c) => format!("`{c}`"),
            TokenKind::PlusPlus => "`++`".into(),
            TokenKind::MinusMinus => "`--`".into(),
            TokenKind::PlusEq => "`+=`".into(),
            TokenKind::MinusEq => "`-=`".into(),
            TokenKind::StarEq => "`*=`".into(),
            TokenKind::SlashEq => "`/=`".into(),
            TokenKind::EqEq => "`==`".into(),
            TokenKind::NotEq => "`!=`".into(),
            TokenKind::Le => "`<=`".into(),
            TokenKind::Ge => "`>=`".into(),
            TokenKind::AndAnd => "`&&`".into(),
            TokenKind::OrOr => "`||`".into(),
            TokenKind::Eof => "end of input".into(),
        }
    }
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: u32,
    col: u32,
    stage: Stage,
}

/// Tokenize a shader source.
pub fn lex(stage: Stage, source: &str) -> SResult<Vec<Token>> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(ShaderError::new(
            stage,
            1,
            1,
            format!("source exceeds the {} byte limit", MAX_SOURCE_BYTES),
        ));
    }
    let mut lx = Lexer {
        src: source,
        pos: 0,
        line: 1,
        col: 1,
        stage,
    };
    let mut tokens = Vec::new();
    lx.skip_space_and_comments()?;
    while lx.pos < lx.src.len() {
        let span = Span {
            line: lx.line,
            col: lx.col,
        };
        let ch = lx.peek().unwrap();
        let kind = match ch {
            c if c.is_ascii_alphabetic() || c == '_' => {
                let ident = lx.take_ident();
                TokenKind::Ident(ident)
            }
            c if c.is_ascii_digit() => lx.take_number()?,
            '.' => {
                lx.bump();
                TokenKind::Punct('.')
            }
            '+' => {
                lx.bump();
                if lx.eat('+') {
                    TokenKind::PlusPlus
                } else if lx.eat('=') {
                    TokenKind::PlusEq
                } else {
                    TokenKind::Punct('+')
                }
            }
            '-' => {
                lx.bump();
                if lx.eat('-') {
                    TokenKind::MinusMinus
                } else if lx.eat('=') {
                    TokenKind::MinusEq
                } else {
                    TokenKind::Punct('-')
                }
            }
            '*' => {
                lx.bump();
                if lx.eat('=') {
                    TokenKind::StarEq
                } else {
                    TokenKind::Punct('*')
                }
            }
            '/' => {
                // Comments were consumed before tokenization; a slash here is
                // division or the compound assignment.
                lx.bump();
                if lx.eat('=') {
                    TokenKind::SlashEq
                } else {
                    TokenKind::Punct('/')
                }
            }
            '=' => {
                lx.bump();
                if lx.eat('=') {
                    TokenKind::EqEq
                } else {
                    TokenKind::Punct('=')
                }
            }
            '!' => {
                lx.bump();
                if lx.eat('=') {
                    TokenKind::NotEq
                } else {
                    TokenKind::Punct('!')
                }
            }
            '<' => {
                lx.bump();
                if lx.eat('=') {
                    TokenKind::Le
                } else {
                    TokenKind::Punct('<')
                }
            }
            '>' => {
                lx.bump();
                if lx.eat('=') {
                    TokenKind::Ge
                } else {
                    TokenKind::Punct('>')
                }
            }
            '&' => {
                lx.bump();
                if lx.eat('&') {
                    TokenKind::AndAnd
                } else {
                    return Err(lx.error(span, "unexpected `&`; did you mean `&&`?"));
                }
            }
            '|' => {
                lx.bump();
                if lx.eat('|') {
                    TokenKind::OrOr
                } else {
                    return Err(lx.error(span, "unexpected `|`; did you mean `||`?"));
                }
            }
            '(' | ')' | '{' | '}' | '[' | ']' | ',' | ';' | ':' | '?' => {
                lx.bump();
                TokenKind::Punct(ch)
            }
            other => {
                return Err(lx.error(span, format!("unexpected character `{other}`")));
            }
        };
        tokens.push(Token { kind, span });
        lx.skip_space_and_comments()?;
    }
    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span {
            line: lx.line,
            col: lx.col,
        },
    });
    Ok(tokens)
}

impl<'a> Lexer<'a> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn eat(&mut self, want: char) -> bool {
        if self.peek() == Some(want) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn error(&self, span: Span, message: impl Into<String>) -> ShaderError {
        ShaderError::new(self.stage, span.line, span.col, message)
    }

    fn skip_space_and_comments(&mut self) -> SResult<()> {
        loop {
            match self.peek() {
                Some(c) if c.is_whitespace() => {
                    self.bump();
                }
                Some('/') if self.src[self.pos..].starts_with("//") => {
                    while let Some(c) = self.peek() {
                        self.bump();
                        if c == '\n' {
                            break;
                        }
                    }
                }
                Some('/') if self.src[self.pos..].starts_with("/*") => {
                    let start = Span {
                        line: self.line,
                        col: self.col,
                    };
                    self.bump();
                    self.bump();
                    let mut closed = false;
                    while let Some(c) = self.peek() {
                        if c == '*' && self.src[self.pos..].starts_with("*/") {
                            self.bump();
                            self.bump();
                            closed = true;
                            break;
                        }
                        self.bump();
                    }
                    if !closed {
                        return Err(self.error(start, "unterminated block comment"));
                    }
                }
                Some('\u{feff}') => {
                    self.bump();
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn take_ident(&mut self) -> String {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '_' {
                self.bump();
            } else {
                break;
            }
        }
        self.src[start..self.pos].to_string()
    }

    fn take_number(&mut self) -> SResult<TokenKind> {
        let start = self.pos;
        let start_span = Span {
            line: self.line,
            col: self.col,
        };
        let mut is_float = false;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        if self.peek() == Some('.') {
            is_float = true;
            self.bump();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some('e') | Some('E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.bump();
            }
            let before = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
            if before == self.pos {
                return Err(self.error(start_span, "exponent has no digits"));
            }
        }
        if matches!(self.peek(), Some('f') | Some('F')) {
            is_float = true;
            self.bump();
        }
        let text = &self.src[start..self.pos];
        if is_float {
            let text = text.strip_suffix(['f', 'F']).unwrap_or(text);
            let value: f32 = text
                .parse()
                .map_err(|_| self.error(start_span, "floating literal is out of range"))?;
            if !value.is_finite() {
                return Err(self.error(start_span, "floating literal is out of range"));
            }
            Ok(TokenKind::Float(value))
        } else {
            let value: i64 = text
                .parse()
                .map_err(|_| self.error(start_span, "integer literal is out of range"))?;
            if value > i32::MAX as i64 || value < i32::MIN as i64 {
                return Err(self.error(start_span, "integer literal is out of range"));
            }
            Ok(TokenKind::Int(value as i32))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_and_positions() {
        let tokens = lex(Stage::Vertex, "float x = 1.5;\n  x += 2.0;\n").unwrap();
        assert_eq!(tokens[0].kind, TokenKind::Ident("float".into()));
        assert_eq!(tokens[0].span, Span { line: 1, col: 1 });
        assert_eq!(tokens[3].kind, TokenKind::Float(1.5));
        assert_eq!(tokens[4].kind, TokenKind::Punct(';'));
        assert_eq!(tokens[5].span, Span { line: 2, col: 3 });
        assert_eq!(tokens[6].kind, TokenKind::PlusEq);
    }

    #[test]
    fn operators() {
        let tokens = lex(
            Stage::Fragment,
            "a<=b >= c == d != e && f || g ++ -- += -= *= /=",
        )
        .unwrap();
        let kinds: Vec<_> = tokens.iter().map(|t| t.kind.clone()).collect();
        assert!(kinds.contains(&TokenKind::Le));
        assert!(kinds.contains(&TokenKind::Ge));
        assert!(kinds.contains(&TokenKind::EqEq));
        assert!(kinds.contains(&TokenKind::NotEq));
        assert!(kinds.contains(&TokenKind::AndAnd));
        assert!(kinds.contains(&TokenKind::OrOr));
        assert!(kinds.contains(&TokenKind::PlusPlus));
        assert!(kinds.contains(&TokenKind::MinusMinus));
        assert!(kinds.contains(&TokenKind::PlusEq));
        assert!(kinds.contains(&TokenKind::MinusEq));
        assert!(kinds.contains(&TokenKind::StarEq));
        assert!(kinds.contains(&TokenKind::SlashEq));
    }

    #[test]
    fn comments() {
        let tokens = lex(Stage::Vertex, "a // x\n/* b\nc */ d").unwrap();
        let ids: Vec<_> = tokens
            .iter()
            .filter_map(|t| match &t.kind {
                TokenKind::Ident(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec!["a", "d"]);
        assert_eq!(tokens[1].span, Span { line: 3, col: 6 });
    }

    #[test]
    fn unterminated_comment_has_position() {
        let e = lex(Stage::Vertex, "float x;\n/* nope").unwrap_err();
        assert_eq!((e.line, e.col), (2, 1));
        assert!(e.message.contains("unterminated"));
    }

    #[test]
    fn bad_character_position() {
        let e = lex(Stage::Vertex, "float x;\n  @").unwrap_err();
        assert_eq!((e.line, e.col), (2, 3));
    }

    #[test]
    fn number_limits() {
        assert!(lex(Stage::Vertex, "1e999").is_err());
        assert!(lex(Stage::Vertex, "99999999999999999999").is_err());
        let tokens = lex(Stage::Vertex, "1e3 .5 2. 3f").unwrap();
        assert_eq!(tokens[0].kind, TokenKind::Float(1000.0));
        assert_eq!(tokens[1].kind, TokenKind::Punct('.'));
        assert_eq!(tokens[2].kind, TokenKind::Int(5));
        assert_eq!(tokens[3].kind, TokenKind::Float(2.0));
        assert_eq!(tokens[4].kind, TokenKind::Float(3.0));
    }

    #[test]
    fn source_limit() {
        let big = "a".repeat(MAX_SOURCE_BYTES + 1);
        assert!(lex(Stage::Vertex, &big).is_err());
    }
}
