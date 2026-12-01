//! Photon GPU instruction set.
//!
//! The machine has 32 vec4 registers of FP32 lanes. Most instructions operate
//! component-wise; each source has a swizzle, negation and absolute flag, and
//! each destination has a 4-lane write mask. Instructions are encoded as one
//! 64-bit core word plus an optional 32-bit literal word.
//!
//! Core word layout (little-endian bit numbering):
//!
//! | bits | field |
//! |---|---|
//! | 0..7 | opcode |
//! | 8..12 | destination register |
//! | 13..16 | destination write mask |
//! | 17..21 | source A register |
//! | 22..26 | source B register |
//! | 27..31 | source C register |
//! | 32..39 | source A swizzle (four 2-bit lanes) |
//! | 40..47 | source B swizzle |
//! | 48..55 | source C swizzle |
//! | 56..61 | negate/abs flags |
//! | 62..63 | literal mode: none, f32, branch target, slot |
//!
//! If the literal mode is not none, one extra word follows with the literal
//! payload. Branch targets index instructions, not words.

use std::fmt;

/// Number of vec4 registers.
pub const REG_COUNT: usize = 32;
/// Number of shader input slots (`LDIN`).
pub const INPUT_SLOTS: usize = 16;
/// Number of shader output slots (`STOUT`).
pub const OUTPUT_SLOTS: usize = 16;
/// Maximum encoded code words accepted by the decoder.
pub const MAX_CODE_WORDS: usize = 1_048_576;

/// Shader stage a program belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Vertex shader.
    Vertex,
    /// Fragment shader.
    Fragment,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stage::Vertex => f.write_str("vertex"),
            Stage::Fragment => f.write_str("fragment"),
        }
    }
}

/// A source lane selector for one output lane.
pub type Lane = u8;

/// A four-lane source swizzle. Each entry is 0..=3 (`x y z w`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swizzle(pub [Lane; 4]);

impl Swizzle {
    /// Identity swizzle `xyzw`.
    pub const IDENTITY: Self = Self([0, 1, 2, 3]);
    /// Scalar broadcast `.xxxx`.
    pub const X: Self = Self([0, 0, 0, 0]);
    pub const Y: Self = Self([1, 1, 1, 1]);
    pub const Z: Self = Self([2, 2, 2, 2]);
    pub const W: Self = Self([3, 3, 3, 3]);

    /// Build from a string such as `"xyz"` or `"rgba"`. Short forms repeat the
    /// first lane into the unused lanes (making `r0.x` a scalar broadcast).
    pub fn parse(text: &str) -> Option<Self> {
        if text.is_empty() || text.len() > 4 {
            return None;
        }
        let mut lanes = [0u8; 4];
        for (i, ch) in text.chars().enumerate() {
            lanes[i] = match ch {
                'x' | 'r' | 's' => 0,
                'y' | 'g' | 't' => 1,
                'z' | 'b' | 'p' => 2,
                'w' | 'a' | 'q' => 3,
                _ => return None,
            };
        }
        for i in text.chars().count()..4 {
            lanes[i] = lanes[0];
        }
        Some(Self(lanes))
    }

    /// The swizzle as a printable `xyzw` string (always four characters).
    pub fn to_swz_string(self) -> String {
        self.0.iter().map(|&l| ['x', 'y', 'z', 'w'][l as usize]).collect()
    }

    fn pack(self) -> u64 {
        self.0.iter().fold(0u64, |acc, &l| (acc << 2) | (l as u64 & 3))
    }

    fn unpack(bits: u64) -> Self {
        let mut lanes = [0u8; 4];
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = ((bits >> (6 - i * 2)) & 3) as u8;
        }
        Self(lanes)
    }
}

impl Default for Swizzle {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// A source operand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Src {
    /// Register index, 0..REG_COUNT.
    pub reg: u8,
    /// Lane selection.
    pub swizzle: Swizzle,
    /// Negate after selection.
    pub negate: bool,
    /// Absolute value after selection, before negation.
    pub abs: bool,
}

impl Src {
    /// Source from a register with identity swizzle.
    pub const fn reg(reg: u8) -> Self {
        Self {
            reg,
            swizzle: Swizzle::IDENTITY,
            negate: false,
            abs: false,
        }
    }
    /// Source with a swizzle.
    pub const fn swz(reg: u8, swizzle: [Lane; 4]) -> Self {
        Self {
            reg,
            swizzle: Swizzle(swizzle),
            negate: false,
            abs: false,
        }
    }
    /// Negated source.
    pub const fn neg(mut self) -> Self {
        self.negate = true;
        self
    }
    /// Absolute-value source.
    pub const fn abs(mut self) -> Self {
        self.abs = true;
        self
    }
}

impl Default for Src {
    fn default() -> Self {
        Self::reg(0)
    }
}

/// Literal payload for instructions that need one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lit {
    /// No literal.
    None,
    /// Immediate FP32 value (`LDI`).
    Imm(f32),
    /// Branch/call target, an instruction index (`JMP`, `JZ`, `JNZ`, `CALL`).
    Target(u32),
    /// Input/output slot (`LDIN`, `STOUT`).
    Slot(u16),
    /// Texture sampler slot (`TEX`, `TEXLOD`).
    Tex(u16),
}

/// The GPU opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    Nop = 0,
    Mov = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    Div = 5,
    Mad = 6,
    Min = 7,
    Max = 8,
    Abs = 9,
    Floor = 10,
    Frac = 11,
    Sqrt = 12,
    Rsq = 13,
    Exp2 = 14,
    Log2 = 15,
    Sin = 16,
    Cos = 17,
    Pow = 18,
    Dot2 = 19,
    Dot3 = 20,
    Dot4 = 21,
    Cross = 22,
    Lt = 23,
    Le = 24,
    Gt = 25,
    Ge = 26,
    Eq = 27,
    Ne = 28,
    And = 29,
    Or = 30,
    Not = 31,
    Tex = 32,
    TexLod = 33,
    LdIn = 34,
    LdUnif = 35,
    StOut = 36,
    Jmp = 37,
    Jz = 38,
    Jnz = 39,
    Call = 40,
    Ret = 41,
    Discard = 42,
    End = 43,
    Ldi = 44,
}

impl Op {
    /// Decode an opcode byte.
    pub fn from_u8(v: u8) -> Option<Self> {
        use Op::*;
        Some(match v {
            0 => Nop,
            1 => Mov,
            2 => Add,
            3 => Sub,
            4 => Mul,
            5 => Div,
            6 => Mad,
            7 => Min,
            8 => Max,
            9 => Abs,
            10 => Floor,
            11 => Frac,
            12 => Sqrt,
            13 => Rsq,
            14 => Exp2,
            15 => Log2,
            16 => Sin,
            17 => Cos,
            18 => Pow,
            19 => Dot2,
            20 => Dot3,
            21 => Dot4,
            22 => Cross,
            23 => Lt,
            24 => Le,
            25 => Gt,
            26 => Ge,
            27 => Eq,
            28 => Ne,
            29 => And,
            30 => Or,
            31 => Not,
            32 => Tex,
            33 => TexLod,
            34 => LdIn,
            35 => LdUnif,
            36 => StOut,
            37 => Jmp,
            38 => Jz,
            39 => Jnz,
            40 => Call,
            41 => Ret,
            42 => Discard,
            43 => End,
            44 => Ldi,
            _ => return None,
        })
    }

    /// Mnemonic used by the assembler and disassembler.
    pub fn mnemonic(self) -> &'static str {
        use Op::*;
        match self {
            Nop => "nop",
            Mov => "mov",
            Add => "add",
            Sub => "sub",
            Mul => "mul",
            Div => "div",
            Mad => "mad",
            Min => "min",
            Max => "max",
            Abs => "abs",
            Floor => "floor",
            Frac => "frac",
            Sqrt => "sqrt",
            Rsq => "rsq",
            Exp2 => "exp2",
            Log2 => "log2",
            Sin => "sin",
            Cos => "cos",
            Pow => "pow",
            Dot2 => "dot2",
            Dot3 => "dot3",
            Dot4 => "dot4",
            Cross => "cross",
            Lt => "lt",
            Le => "le",
            Gt => "gt",
            Ge => "ge",
            Eq => "eq",
            Ne => "ne",
            And => "and",
            Or => "or",
            Not => "not",
            Tex => "tex",
            TexLod => "texlod",
            LdIn => "ldin",
            LdUnif => "ldunif",
            StOut => "stout",
            Jmp => "jmp",
            Jz => "jz",
            Jnz => "jnz",
            Call => "call",
            Ret => "ret",
            Discard => "discard",
            End => "end",
            Ldi => "ldi",
        }
    }

    /// Parse a mnemonic.
    pub fn from_mnemonic(name: &str) -> Option<Self> {
        use Op::*;
        Some(match name {
            "nop" => Nop,
            "mov" => Mov,
            "add" => Add,
            "sub" => Sub,
            "mul" => Mul,
            "div" => Div,
            "mad" => Mad,
            "min" => Min,
            "max" => Max,
            "abs" => Abs,
            "floor" => Floor,
            "frac" => Frac,
            "sqrt" => Sqrt,
            "rsq" => Rsq,
            "exp2" => Exp2,
            "log2" => Log2,
            "sin" => Sin,
            "cos" => Cos,
            "pow" => Pow,
            "dot2" => Dot2,
            "dot3" => Dot3,
            "dot4" => Dot4,
            "cross" => Cross,
            "lt" => Lt,
            "le" => Le,
            "gt" => Gt,
            "ge" => Ge,
            "eq" => Eq,
            "ne" => Ne,
            "and" => And,
            "or" => Or,
            "not" => Not,
            "tex" => Tex,
            "texlod" => TexLod,
            "ldin" => LdIn,
            "ldunif" => LdUnif,
            "stout" => StOut,
            "jmp" => Jmp,
            "jz" => Jz,
            "jnz" => Jnz,
            "call" => Call,
            "ret" => Ret,
            "discard" => Discard,
            "end" => End,
            "ldi" => Ldi,
            _ => return None,
        })
    }

    /// Number of source operands read by the instruction.
    pub fn source_count(self) -> u8 {
        use Op::*;
        match self {
            Nop | Ret | Discard | End | Ldi | LdIn | LdUnif | StOut | Jmp | Jz | Jnz | Call => 0,
            Mov | Abs | Floor | Frac | Sqrt | Rsq | Exp2 | Log2 | Sin | Cos | Not | Tex
            | TexLod => 1,
            Add | Sub | Mul | Div | Min | Max | Pow | Dot2 | Dot3 | Dot4 | Cross | Lt | Le
            | Gt | Ge | Eq | Ne | And | Or => 2,
            Mad => 3,
        }
    }

    /// True when the instruction writes a destination register.
    pub fn writes_dst(self) -> bool {
        use Op::*;
        !matches!(
            self,
            StOut | Jmp | Jz | Jnz | Call | Ret | Discard | End | Nop
        )
    }

    /// Literal kind required by the instruction, if any.
    pub fn literal_kind(self) -> LitKind {
        use Op::*;
        match self {
            Ldi => LitKind::Imm,
            Jmp | Jz | Jnz | Call => LitKind::Target,
            LdIn | StOut | LdUnif => LitKind::Slot,
            Tex | TexLod => LitKind::Tex,
            _ => LitKind::None,
        }
    }
}

/// Literal kind of an opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LitKind {
    None,
    Imm,
    Target,
    Slot,
    Tex,
}

/// A decoded GPU instruction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instr {
    pub op: Op,
    /// Destination register (ignored unless `op.writes_dst()`).
    pub dst: u8,
    /// Destination lane mask (bit 0 = x ... bit 3 = w).
    pub mask: u8,
    /// Source operands; unused entries are ignored.
    pub src: [Src; 3],
    /// Literal payload.
    pub lit: Lit,
}

impl Instr {
    /// A minimal instruction with defaults.
    pub fn new(op: Op) -> Self {
        Self {
            op,
            dst: 0,
            mask: 0xF,
            src: [Src::default(); 3],
            lit: Lit::None,
        }
    }

    /// Builder: set destination and mask.
    pub fn dst(mut self, reg: u8, mask: u8) -> Self {
        self.dst = reg;
        self.mask = mask;
        self
    }

    /// Builder: set source A.
    pub fn a(mut self, src: Src) -> Self {
        self.src[0] = src;
        self
    }
    /// Builder: set source B.
    pub fn b(mut self, src: Src) -> Self {
        self.src[1] = src;
        self
    }
    /// Builder: set source C.
    pub fn c(mut self, src: Src) -> Self {
        self.src[2] = src;
        self
    }
    /// Builder: set the literal.
    pub fn lit(mut self, lit: Lit) -> Self {
        self.lit = lit;
        self
    }

    /// Encode this instruction, appending words.
    pub fn encode_into(self, out: &mut Vec<u32>) -> Result<(), IsaError> {
        validate_instr(&self, None)?;
        let mut word: u64 = self.op as u64;
        word |= (self.dst as u64 & 0x1F) << 8;
        word |= (self.mask as u64 & 0xF) << 13;
        word |= (self.src[0].reg as u64 & 0x1F) << 17;
        word |= (self.src[1].reg as u64 & 0x1F) << 22;
        word |= (self.src[2].reg as u64 & 0x1F) << 27;
        word |= self.src[0].swizzle.pack() << 32;
        word |= self.src[1].swizzle.pack() << 40;
        word |= self.src[2].swizzle.pack() << 48;
        let flags = (self.src[0].negate as u64)
            | ((self.src[1].negate as u64) << 1)
            | ((self.src[2].negate as u64) << 2)
            | ((self.src[0].abs as u64) << 3)
            | ((self.src[1].abs as u64) << 4)
            | ((self.src[2].abs as u64) << 5);
        word |= flags << 56;
        let (mode, payload): (u64, u32) = match self.lit {
            Lit::None => (0, 0),
            Lit::Imm(v) => (1, v.to_bits()),
            Lit::Target(t) => (2, t),
            Lit::Slot(s) => (3, s as u32),
            Lit::Tex(s) => (3, s as u32),
        };
        word |= mode << 62;
        out.push(word as u32);
        out.push((word >> 32) as u32);
        if mode != 0 {
            out.push(payload);
        }
        Ok(())
    }

    /// Decode one instruction from words at `*pos`; advances `*pos`.
    pub fn decode_from(words: &[u32], pos: &mut usize) -> Result<Self, IsaError> {
        if *pos + 2 > words.len() {
            return Err(IsaError::Truncated);
        }
        let lo = words[*pos] as u64;
        let hi = words[*pos + 1] as u64;
        let word = lo | (hi << 32);
        *pos += 2;
        let op_byte = (word & 0xFF) as u8;
        let op = Op::from_u8(op_byte).ok_or(IsaError::UnknownOpcode(op_byte))?;
        let dst = ((word >> 8) & 0x1F) as u8;
        let mask = ((word >> 13) & 0xF) as u8;
        let regs = [
            ((word >> 17) & 0x1F) as u8,
            ((word >> 22) & 0x1F) as u8,
            ((word >> 27) & 0x1F) as u8,
        ];
        let swizzles = [
            Swizzle::unpack((word >> 32) & 0xFF),
            Swizzle::unpack((word >> 40) & 0xFF),
            Swizzle::unpack((word >> 48) & 0xFF),
        ];
        let flags = (word >> 56) & 0x3F;
        let mode = (word >> 62) & 0x3;
        let mut src = [Src::default(); 3];
        for i in 0..3 {
            src[i] = Src {
                reg: regs[i],
                swizzle: swizzles[i],
                negate: flags & (1 << i) != 0,
                abs: flags & (1 << (3 + i)) != 0,
            };
        }
        let mut payload = 0u32;
        if mode != 0 {
            if *pos >= words.len() {
                return Err(IsaError::Truncated);
            }
            payload = words[*pos];
            *pos += 1;
        }
        let lit = match mode {
            0 => Lit::None,
            1 => Lit::Imm(f32::from_bits(payload)),
            2 => Lit::Target(payload),
            3 => {
                let slot = payload as u16;
                if matches!(op, Op::Tex | Op::TexLod) {
                    Lit::Tex(slot)
                } else {
                    Lit::Slot(slot)
                }
            }
            _ => unreachable!(),
        };
        let instr = Instr { op, dst, mask, src, lit };
        validate_instr(&instr, None)?;
        Ok(instr)
    }
}

/// A validated program ready for execution.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    /// Stage this program belongs to.
    pub stage: Stage,
    /// Debug name (usually the shader function or file stem).
    pub name: String,
    /// Decoded instructions.
    pub instructions: Vec<Instr>,
    /// Original assembly or source text (for the Studio).
    pub source: String,
}

/// Errors produced while encoding, decoding or validating code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IsaError {
    /// Code ended in the middle of a core or literal word.
    Truncated,
    /// Unknown opcode byte.
    UnknownOpcode(u8),
    /// A register index is outside 0..REG_COUNT.
    BadRegister(u8),
    /// A write mask was zero.
    EmptyMask,
    /// A literal was present where the opcode forbids one, or missing.
    LiteralMismatch(Op),
    /// Branch target outside the program.
    BadTarget(u32),
    /// Input/output slot outside 0..INPUT_SLOTS.
    BadSlot(u16),
    /// Discard used in a vertex shader.
    DiscardInVertex,
    /// Code exceeds [`MAX_CODE_WORDS`].
    CodeTooLarge,
    /// The program has no instructions.
    EmptyProgram,
    /// Assembly syntax error.
    Asm { line: u32, col: u32, message: String },
}

impl fmt::Display for IsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IsaError::Truncated => write!(f, "truncated instruction encoding"),
            IsaError::UnknownOpcode(v) => write!(f, "unknown opcode {v}"),
            IsaError::BadRegister(r) => write!(f, "register r{r} is out of range"),
            IsaError::EmptyMask => write!(f, "destination write mask is empty"),
            IsaError::LiteralMismatch(op) => {
                write!(f, "literal payload mismatch for {}", op.mnemonic())
            }
            IsaError::BadTarget(t) => write!(f, "branch target {t} is outside the program"),
            IsaError::BadSlot(s) => write!(f, "slot {s} is outside 0..{INPUT_SLOTS}"),
            IsaError::DiscardInVertex => write!(f, "discard is only valid in fragment shaders"),
            IsaError::CodeTooLarge => write!(f, "encoded program is too large"),
            IsaError::EmptyProgram => write!(f, "program has no instructions"),
            IsaError::Asm { line, col, message } => {
                write!(f, "assembly {line}:{col}: {message}")
            }
        }
    }
}

impl std::error::Error for IsaError {}

impl Program {
    /// Validate instruction operands and branch targets.
    pub fn validate(&self) -> Result<(), IsaError> {
        if self.instructions.is_empty() {
            return Err(IsaError::EmptyProgram);
        }
        let len = self.instructions.len() as u32;
        for (i, instr) in self.instructions.iter().enumerate() {
            validate_instr(instr, Some(len))?;
            if instr.op == Op::Discard && self.stage != Stage::Fragment {
                return Err(IsaError::DiscardInVertex);
            }
            let _ = i;
        }
        Ok(())
    }

    /// Encode to a sequence of 32-bit words.
    pub fn encode(&self) -> Result<Vec<u32>, IsaError> {
        let mut out = Vec::new();
        for instr in &self.instructions {
            instr.encode_into(&mut out)?;
            if out.len() > MAX_CODE_WORDS {
                return Err(IsaError::CodeTooLarge);
            }
        }
        Ok(out)
    }

    /// Decode from 32-bit words.
    pub fn decode(stage: Stage, name: &str, words: &[u32]) -> Result<Self, IsaError> {
        if words.is_empty() {
            return Err(IsaError::EmptyProgram);
        }
        if words.len() > MAX_CODE_WORDS {
            return Err(IsaError::CodeTooLarge);
        }
        let mut pos = 0;
        let mut instructions = Vec::new();
        while pos < words.len() {
            instructions.push(Instr::decode_from(words, &mut pos)?);
        }
        let program = Self {
            stage,
            name: name.to_string(),
            instructions,
            source: String::new(),
        };
        program.validate()?;
        Ok(program)
    }

    /// Decode from little-endian bytes.
    pub fn from_bytes(stage: Stage, name: &str, bytes: &[u8]) -> Result<Self, IsaError> {
        if bytes.len() % 4 != 0 {
            return Err(IsaError::Truncated);
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Self::decode(stage, name, &words)
    }

    /// Encode to little-endian bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, IsaError> {
        let words = self.encode()?;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Ok(bytes)
    }
}

fn validate_instr(instr: &Instr, code_len: Option<u32>) -> Result<(), IsaError> {
    if instr.src[0].reg >= REG_COUNT as u8
        || instr.src[1].reg >= REG_COUNT as u8
        || instr.src[2].reg >= REG_COUNT as u8
    {
        return Err(IsaError::BadRegister(
            [instr.src[0].reg, instr.src[1].reg, instr.src[2].reg]
                .into_iter()
                .find(|&r| r >= REG_COUNT as u8)
                .unwrap_or(0),
        ));
    }
    if instr.dst >= REG_COUNT as u8 {
        return Err(IsaError::BadRegister(instr.dst));
    }
    if instr.op.writes_dst() && instr.mask == 0 {
        return Err(IsaError::EmptyMask);
    }
    let wanted = instr.op.literal_kind();
    let actual = match instr.lit {
        Lit::None => LitKind::None,
        Lit::Imm(_) => LitKind::Imm,
        Lit::Target(_) => LitKind::Target,
        Lit::Slot(_) => LitKind::Slot,
        Lit::Tex(_) => LitKind::Tex,
    };
    let ok = match wanted {
        LitKind::Imm => actual == LitKind::Imm,
        LitKind::Target => actual == LitKind::Target,
        LitKind::Slot => actual == LitKind::Slot,
        LitKind::Tex => actual == LitKind::Tex,
        LitKind::None => actual == LitKind::None,
    };
    if !ok {
        return Err(IsaError::LiteralMismatch(instr.op));
    }
    match instr.lit {
        Lit::Target(t) => {
            if let Some(len) = code_len {
                if t >= len {
                    return Err(IsaError::BadTarget(t));
                }
            }
        }
        Lit::Slot(s) => {
            let limit = if instr.op == Op::LdUnif {
                1024
            } else {
                INPUT_SLOTS
            };
            if s as usize >= limit {
                return Err(IsaError::BadSlot(s));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Convenience: lane mask bits.
pub const MASK_X: u8 = 0b0001;
pub const MASK_Y: u8 = 0b0010;
pub const MASK_Z: u8 = 0b0100;
pub const MASK_W: u8 = 0b1000;
pub const MASK_XY: u8 = MASK_X | MASK_Y;
pub const MASK_XYZ: u8 = MASK_X | MASK_Y | MASK_Z;
pub const MASK_ALL: u8 = 0xF;

/// Mask for a vector width.
pub fn mask_for_width(width: usize) -> u8 {
    match width {
        0 => 0,
        1 => MASK_X,
        2 => MASK_XY,
        3 => MASK_XYZ,
        _ => MASK_ALL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_program() -> Program {
        let code = vec![
            Instr::new(Op::Ldi)
                .dst(0, MASK_ALL)
                .lit(Lit::Imm(2.5)),
            Instr::new(Op::Ldi)
                .dst(1, MASK_ALL)
                .lit(Lit::Imm(4.0)),
            Instr::new(Op::Add)
                .dst(2, MASK_ALL)
                .a(Src::reg(0))
                .b(Src::reg(1)),
            Instr::new(Op::Mul)
                .dst(2, MASK_XYZ)
                .a(Src::swz(2, [0, 1, 2, 0]).neg())
                .b(Src::swz(0, [0, 0, 0, 0])),
            Instr::new(Op::StOut)
                .a(Src::reg(2))
                .lit(Lit::Slot(0)),
            Instr::new(Op::End),
        ];
        Program {
            stage: Stage::Vertex,
            name: "sample".into(),
            instructions: code,
            source: String::new(),
        }
    }

    #[test]
    fn binary_roundtrip() {
        let program = sample_program();
        program.validate().unwrap();
        let words = program.encode().unwrap();
        let decoded = Program::decode(Stage::Vertex, "sample", &words).unwrap();
        assert_eq!(program.instructions, decoded.instructions);
        let bytes = program.to_bytes().unwrap();
        let from_bytes = Program::from_bytes(Stage::Vertex, "sample", &bytes).unwrap();
        assert_eq!(program.instructions, from_bytes.instructions);
    }

    #[test]
    fn rejects_bad_register() {
        let instr = Instr::new(Op::Mov).dst(40, MASK_ALL);
        assert_eq!(instr.encode_into(&mut Vec::new()), Err(IsaError::BadRegister(40)));
    }

    #[test]
    fn rejects_empty_mask() {
        let instr = Instr::new(Op::Mov).dst(0, 0);
        assert_eq!(instr.encode_into(&mut Vec::new()), Err(IsaError::EmptyMask));
    }

    #[test]
    fn rejects_bad_opcode() {
        let mut words = sample_program().encode().unwrap();
        words[0] = (words[0] & !0xFF) | 0xEE;
        assert!(matches!(
            Program::decode(Stage::Vertex, "x", &words),
            Err(IsaError::UnknownOpcode(0xEE))
        ));
    }

    #[test]
    fn rejects_truncated() {
        let words = sample_program().encode().unwrap();
        assert_eq!(
            Program::decode(Stage::Vertex, "x", &words[..1]),
            Err(IsaError::Truncated)
        );
        assert_eq!(
            Program::decode(Stage::Vertex, "x", &[]),
            Err(IsaError::EmptyProgram)
        );
    }

    #[test]
    fn rejects_bad_target() {
        let code = vec![Instr::new(Op::Jmp).lit(Lit::Target(99)), Instr::new(Op::End)];
        let program = Program {
            stage: Stage::Vertex,
            name: "branch".into(),
            instructions: code,
            source: String::new(),
        };
        assert_eq!(program.validate(), Err(IsaError::BadTarget(99)));
    }

    #[test]
    fn swizzle_parse() {
        assert_eq!(Swizzle::parse("xyz"), Some(Swizzle([0, 1, 2, 0])));
        assert_eq!(Swizzle::parse("rgba"), Some(Swizzle([0, 1, 2, 3])));
        assert_eq!(Swizzle::parse("x"), Some(Swizzle::X));
        assert_eq!(Swizzle::parse(""), None);
        assert_eq!(Swizzle::parse("xyzzz"), None);
        assert_eq!(Swizzle::parse("k"), None);
    }

    #[test]
    fn mask_widths() {
        assert_eq!(mask_for_width(1), MASK_X);
        assert_eq!(mask_for_width(2), MASK_XY);
        assert_eq!(mask_for_width(3), MASK_XYZ);
        assert_eq!(mask_for_width(4), MASK_ALL);
    }
}
