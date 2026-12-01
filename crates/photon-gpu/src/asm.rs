//! Textual GPU assembly and disassembly.
//!
//! Assembly is intentionally small: labels, comments, registers with swizzles,
//! numeric literals, branch targets, slots and texture indices. It is used by
//! ISA tests, examples and the Studio's compiled-output pane.

use crate::isa::{
    Instr, IsaError, Lit, Op, Program, Src, Stage, Swizzle, MASK_ALL, REG_COUNT,
};

const MAX_INSTRUCTIONS: usize = 100_000;

struct Pending {
    instr: Instr,
    target: Option<TargetRef>,
    line: u32,
}

enum TargetRef {
    Label(String),
    Absolute(u32),
}

/// Assemble GPU source into a validated program.
pub fn assemble(stage: Stage, source: &str) -> Result<Program, IsaError> {
    if source.len() > 1_048_576 {
        return Err(err(1, 1, "assembly source exceeds 1 MiB"));
    }
    let mut labels: Vec<(String, u32)> = Vec::new();
    let mut pending: Vec<Pending> = Vec::new();

    for (line_index, raw) in source.lines().enumerate() {
        let line_no = line_index as u32 + 1;
        let raw = strip_comment(raw);
        if raw.trim().is_empty() {
            continue;
        }
        let mut text = raw;
        // A label may prefix an instruction on the same line.
        loop {
            let trimmed = text.trim_start();
            if let Some(colon) = trimmed.find(':') {
                let candidate = &trimmed[..colon];
                if !candidate.is_empty() && is_label(candidate) {
                    let name = candidate.to_string();
                    if labels.iter().any(|(n, _)| *n == name) {
                        return Err(err(line_no, 1, &format!("duplicate label `{name}`")));
                    }
                    labels.push((name, pending.len() as u32));
                    let rest = &trimmed[colon + 1..];
                    text = rest;
                    continue;
                }
            }
            break;
        }
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if pending.len() >= MAX_INSTRUCTIONS {
            return Err(err(line_no, 1, "too many instructions"));
        }
        let (instr, target) = parse_instruction(text, line_no)?;
        pending.push(Pending { instr, target, line: line_no });
    }

    if pending.is_empty() {
        return Err(IsaError::EmptyProgram);
    }
    let mut instructions = Vec::with_capacity(pending.len());
    for p in pending {
        let mut instr = p.instr;
        if let Some(target) = p.target {
            let t = match target {
                TargetRef::Absolute(v) => v,
                TargetRef::Label(name) => labels
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, v)| *v)
                    .ok_or_else(|| err(p.line, 1, &format!("unknown label `{name}`")))?,
            };
            if t as usize >= MAX_INSTRUCTIONS {
                return Err(err(p.line, 1, "branch target is too large"));
            }
            instr.lit = Lit::Target(t);
        }
        instructions.push(instr);
    }
    let program = Program {
        stage,
        name: "asm".to_string(),
        instructions,
        source: source.to_string(),
    };
    program.validate()?;
    Ok(program)
}

fn is_label(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c == '_' || c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c == '_' || c.is_ascii_alphanumeric() || c == '.')
}

fn strip_comment(line: &str) -> &str {
    for (i, ch) in line.char_indices() {
        if ch == '#' || ch == ';' {
            return &line[..i];
        }
        if ch == '/' && line[i..].starts_with("//") {
            return &line[..i];
        }
    }
    line
}

fn parse_instruction(text: &str, line: u32) -> Result<(Instr, Option<TargetRef>), IsaError> {
    let (mnemonic, rest) = split_word(text);
    let op = Op::from_mnemonic(mnemonic)
        .ok_or_else(|| err(line, 1, &format!("unknown opcode `{mnemonic}`")))?;
    let operands = if rest.trim().is_empty() {
        Vec::new()
    } else {
        rest.split(',').map(|s| s.trim()).collect::<Vec<_>>()
    };
    for operand in &operands {
        if operand.is_empty() {
            return Err(err(line, 1, "empty operand"));
        }
    }
    let mut instr = Instr::new(op);
    let mut target = None;

    use Op::*;
    match op {
        Nop | End | Ret | Discard => {
            if !operands.is_empty() {
                return Err(err(line, 1, "instruction takes no operands"));
            }
        }
        Ldi => {
            need(line, &operands, 2, "ldi rN, imm")?;
            let (reg, mask) = parse_dst_reg(operands[0], line)?;
            let value: f32 = parse_float(operands[1])
                .ok_or_else(|| err(line, 1, "expected an FP32 literal"))?;
            instr = instr.dst(reg, mask).lit(Lit::Imm(value));
        }
        Mov | Abs | Floor | Frac | Sqrt | Rsq | Exp2 | Log2 | Sin | Cos | Not => {
            need(line, &operands, 2, "op dst, src")?;
            let (reg, mask) = parse_dst_reg(operands[0], line)?;
            let a = parse_src(operands[1], line)?;
            instr = instr.dst(reg, mask).a(a);
        }
        Add | Sub | Mul | Div | Min | Max | Pow | Lt | Le | Gt | Ge | Eq | Ne | And | Or
        | Dot2 | Dot3 | Dot4 | Cross => {
            need(line, &operands, 3, "op dst, srcA, srcB")?;
            let (reg, mask) = parse_dst_reg(operands[0], line)?;
            let a = parse_src(operands[1], line)?;
            let b = parse_src(operands[2], line)?;
            instr = instr.dst(reg, mask).a(a).b(b);
        }
        Mad => {
            need(line, &operands, 4, "mad dst, srcA, srcB, srcC")?;
            let (reg, mask) = parse_dst_reg(operands[0], line)?;
            let a = parse_src(operands[1], line)?;
            let b = parse_src(operands[2], line)?;
            let c = parse_src(operands[3], line)?;
            instr = instr.dst(reg, mask).a(a).b(b).c(c);
        }
        Tex | TexLod => {
            need(line, &operands, 3, "tex dst, coord, tN")?;
            let (reg, mask) = parse_dst_reg(operands[0], line)?;
            let a = parse_src(operands[1], line)?;
            let sampler = operands[2]
                .strip_prefix('t')
                .and_then(|v| v.parse::<u16>().ok())
                .ok_or_else(|| err(line, 1, "expected a texture sampler `tN`"))?;
            if sampler > 255 {
                return Err(err(line, 1, "sampler slot exceeds 255"));
            }
            instr = instr.dst(reg, mask).a(a).lit(Lit::Tex(sampler));
        }
        LdIn | LdUnif => {
            need(line, &operands, 2, "ldin rN, slot")?;
            let (reg, mask) = parse_dst_reg(operands[0], line)?;
            let slot = parse_slot(operands[1], line)?;
            instr = instr.dst(reg, mask).lit(Lit::Slot(slot));
        }
        StOut => {
            need(line, &operands, 2, "stout slot, src")?;
            let slot = parse_slot(operands[0], line)?;
            let a = parse_src(operands[1], line)?;
            instr = instr.a(a).lit(Lit::Slot(slot));
        }
        Jmp | Call => {
            need(line, &operands, 1, "jmp target")?;
            target = Some(parse_target(operands[0], line)?);
        }
        Jz | Jnz => {
            need(line, &operands, 2, "jnz src, target")?;
            let a = parse_src(operands[0], line)?;
            target = Some(parse_target(operands[1], line)?);
            instr = instr.a(a);
        }
    }
    Ok((instr, target))
}

fn need(line: u32, ops: &[&str], n: usize, example: &str) -> Result<(), IsaError> {
    if ops.len() != n {
        return Err(err(
            line,
            1,
            &format!("expected {n} operands, e.g. `{example}`"),
        ));
    }
    Ok(())
}

fn split_word(text: &str) -> (&str, &str) {
    let text = text.trim();
    match text.find(char::is_whitespace) {
        Some(i) => (&text[..i], &text[i..]),
        None => (text, ""),
    }
}

fn parse_dst_reg(text: &str, line: u32) -> Result<(u8, u8), IsaError> {
    let (reg, suffix) = parse_reg_text(text, line)?;
    let mask = match suffix {
        None => MASK_ALL,
        Some(s) => {
            if s.len() > 4 {
                return Err(err(line, 1, "destination mask is too long"));
            }
            let swz = Swizzle::parse(s)
                .ok_or_else(|| err(line, 1, "invalid destination mask"))?;
            // A destination suffix is a mask, not a swizzle. Each lane may
            // appear at most once; order is ignored except for validation.
            let mut seen = [false; 4];
            let mut mask = 0u8;
            for c in s.chars() {
                let lane = match c {
                    'x' | 'r' | 's' => 0,
                    'y' | 'g' | 't' => 1,
                    'z' | 'b' | 'p' => 2,
                    'w' | 'a' | 'q' => 3,
                    _ => return Err(err(line, 1, "invalid destination mask")),
                };
                if seen[lane] {
                    return Err(err(line, 1, "duplicate lane in destination mask"));
                }
                seen[lane] = true;
                mask |= 1 << lane;
            }
            let _ = swz;
            mask
        }
    };
    if mask == 0 {
        return Err(err(line, 1, "empty destination mask"));
    }
    Ok((reg, mask))
}

fn parse_src(text: &str, line: u32) -> Result<Src, IsaError> {
    let mut text = text.trim();
    let mut negate = false;
    let mut abs = false;
    if let Some(rest) = text.strip_prefix('-') {
        negate = true;
        text = rest.trim();
    }
    if text.starts_with('|') && text.ends_with('|') && text.len() >= 2 {
        abs = true;
        text = &text[1..text.len() - 1];
    }
    let (reg, suffix) = parse_reg_text(text, line)?;
    let swizzle = match suffix {
        None => Swizzle::IDENTITY,
        Some(s) => Swizzle::parse(s).ok_or_else(|| err(line, 1, "invalid source swizzle"))?,
    };
    let mut src = Src {
        reg,
        swizzle,
        negate,
        abs,
    };
    if src.negate {
        src.negate = true;
    }
    Ok(src)
}

fn parse_reg_text(text: &str, line: u32) -> Result<(u8, Option<&str>), IsaError> {
    let rest = text
        .strip_prefix('r')
        .ok_or_else(|| err(line, 1, "expected a register `rN`"))?;
    let (num, suffix) = match rest.find('.') {
        Some(i) => (&rest[..i], Some(&rest[i + 1..])),
        None => (rest, None),
    };
    let reg: u8 = num
        .parse()
        .map_err(|_| err(line, 1, "expected a register number"))?;
    if reg as usize >= REG_COUNT {
        return Err(err(
            line,
            1,
            &format!("register r{reg} is out of range (0..{REG_COUNT})"),
        ));
    }
    Ok((reg, suffix.filter(|s| !s.is_empty())))
}

fn parse_float(text: &str) -> Option<f32> {
    let text = text.trim();
    let value: f64 = text.parse().ok()?;
    if !value.is_finite() {
        return None;
    }
    Some(value as f32)
}

fn parse_slot(text: &str, line: u32) -> Result<u16, IsaError> {
    let slot: u16 = text
        .parse()
        .map_err(|_| err(line, 1, "expected a numeric slot"))?;
    if slot as usize >= 1024 {
        return Err(err(line, 1, &format!("slot {slot} is too large")));
    }
    Ok(slot)
}

fn parse_target(text: &str, line: u32) -> Result<TargetRef, IsaError> {
    if let Ok(v) = text.parse::<u32>() {
        return Ok(TargetRef::Absolute(v));
    }
    if is_label(text) {
        return Ok(TargetRef::Label(text.to_string()));
    }
    Err(err(line, 1, "expected a label or numeric target"))
}

fn err(line: u32, col: u32, message: &str) -> IsaError {
    IsaError::Asm {
        line,
        col,
        message: message.to_string(),
    }
}

/// Disassemble a program with labels for all branch targets.
pub fn disassemble(program: &Program) -> String {
    let mut targets = std::collections::BTreeSet::new();
    for instr in &program.instructions {
        if let Lit::Target(t) = instr.lit {
            targets.insert(t);
        }
    }
    let mut labels = std::collections::BTreeMap::new();
    let mut label_id = 0usize;
    for &t in &targets {
        labels.insert(t, format!("L{label_id}"));
        label_id += 1;
    }
    let mut out = String::new();
    for (i, instr) in program.instructions.iter().enumerate() {
        if let Some(label) = labels.get(&(i as u32)) {
            out.push_str(label);
            out.push_str(":\n");
        }
        out.push_str(&format_instr(instr, &labels));
        out.push('\n');
    }
    out
}

fn format_instr(instr: &Instr, labels: &std::collections::BTreeMap<u32, String>) -> String {
    let m = instr.op.mnemonic();
    use Op::*;
    match instr.op {
        Nop | End | Ret | Discard => format!("  {m}"),
        Ldi => {
            let value = match instr.lit {
                Lit::Imm(v) => v,
                _ => 0.0,
            };
            format!(
                "  {m} r{}{}, {}",
                instr.dst,
                mask_suffix(instr.mask),
                format_float(value)
            )
        }
        Mov | Abs | Floor | Frac | Sqrt | Rsq | Exp2 | Log2 | Sin | Cos | Not => format!(
            "  {m} r{}{}, {}",
            instr.dst,
            mask_suffix(instr.mask),
            fmt_src(instr.src[0])
        ),
        Add | Sub | Mul | Div | Min | Max | Pow | Lt | Le | Gt | Ge | Eq | Ne | And | Or
        | Dot2 | Dot3 | Dot4 | Cross => format!(
            "  {m} r{}{}, {}, {}",
            instr.dst,
            mask_suffix(instr.mask),
            fmt_src(instr.src[0]),
            fmt_src(instr.src[1])
        ),
        Mad => format!(
            "  {m} r{}{}, {}, {}, {}",
            instr.dst,
            mask_suffix(instr.mask),
            fmt_src(instr.src[0]),
            fmt_src(instr.src[1]),
            fmt_src(instr.src[2])
        ),
        Tex | TexLod => {
            let sampler = match instr.lit {
                Lit::Tex(s) => s,
                _ => 0,
            };
            format!(
                "  {m} r{}{}, {}, t{}",
                instr.dst,
                mask_suffix(instr.mask),
                fmt_src(instr.src[0]),
                sampler
            )
        }
        LdIn | LdUnif => {
            let slot = match instr.lit {
                Lit::Slot(s) => s,
                _ => 0,
            };
            format!("  {m} r{}{}, {}", instr.dst, mask_suffix(instr.mask), slot)
        }
        StOut => {
            let slot = match instr.lit {
                Lit::Slot(s) => s,
                _ => 0,
            };
            format!("  {m} {slot}, {}", fmt_src(instr.src[0]))
        }
        Jmp | Call => {
            let target = match instr.lit {
                Lit::Target(t) => fmt_target(t, labels),
                _ => "?".to_string(),
            };
            format!("  {m} {target}")
        }
        Jz | Jnz => {
            let target = match instr.lit {
                Lit::Target(t) => fmt_target(t, labels),
                _ => "?".to_string(),
            };
            format!("  {m} {}, {target}", fmt_src(instr.src[0]))
        }
    }
}

fn fmt_target(t: u32, labels: &std::collections::BTreeMap<u32, String>) -> String {
    labels.get(&t).cloned().unwrap_or_else(|| t.to_string())
}

fn format_float(v: f32) -> String {
    if v == v.trunc() && v.is_finite() && v.abs() < 1e9 {
        format!("{v:.1}")
    } else {
        format!("{v:?}")
    }
}

fn mask_suffix(mask: u8) -> String {
    if mask == MASK_ALL {
        return String::new();
    }
    let mut s = String::from(".");
    for (i, ch) in ['x', 'y', 'z', 'w'].iter().enumerate() {
        if mask & (1 << i) != 0 {
            s.push(*ch);
        }
    }
    s
}

fn fmt_src(src: Src) -> String {
    let mut s = String::new();
    if src.negate {
        s.push('-');
    }
    if src.abs {
        s.push('|');
    }
    s.push_str(&format!("r{}", src.reg));
    if src.swizzle != Swizzle::IDENTITY {
        s.push('.');
        s.push_str(&src.swizzle.to_swz_string());
    }
    if src.abs {
        s.push('|');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{MASK_X, MASK_XYZ};

    #[test]
    fn assembles_labels_and_ops() {
        let src = r#"
            # add two values
            ldi r0, 2.0
            ldi r1, 3.5
            add r2, r0, r1
            jnz r2.x, done
            ldi r3, 9.0
        done:
            stout 0, r2
            end
        "#;
        let p = assemble(Stage::Vertex, src).unwrap();
        assert_eq!(p.instructions.len(), 7);
        assert_eq!(p.instructions[3].op, Op::Jnz);
        assert_eq!(p.instructions[3].lit, Lit::Target(5));
    }

    #[test]
    fn roundtrip_disassembly_labels() {
        let src = "jmp end\nldi r1, 1.0\nend:\nend\n";
        let p = assemble(Stage::Vertex, src).unwrap();
        let text = disassemble(&p);
        assert!(text.contains("L0:"));
        assert!(text.contains("jmp L0"));
    }

    #[test]
    fn parse_swizzle_mask_and_flags() {
        let p = assemble(
            Stage::Fragment,
            "mul r1.xyz, -r2.xxxx, |r3.yzwx|\nend\n",
        )
        .unwrap();
        assert_eq!(p.instructions[0].mask, MASK_XYZ);
        assert!(p.instructions[0].src[0].negate);
        assert!(p.instructions[0].src[1].abs);
    }

    #[test]
    fn bad_assembly_errors_have_positions() {
        let e = assemble(Stage::Vertex, "mov r99, r0\nend\n").unwrap_err();
        match e {
            IsaError::Asm { line, .. } => assert_eq!(line, 1),
            other => panic!("unexpected {other:?}"),
        }
        let e = assemble(Stage::Vertex, "add r0, r1\nend").unwrap_err();
        assert!(matches!(e, IsaError::Asm { line: 1, .. }));
        let e = assemble(Stage::Vertex, "jmp nowhere\nend").unwrap_err();
        assert!(matches!(e, IsaError::Asm { line: 1, .. }));
    }

    #[test]
    fn dst_mask_parsing() {
        let p = assemble(Stage::Fragment, "mov r0.x, r1.y\nend").unwrap();
        assert_eq!(p.instructions[0].mask, MASK_X);
        assert_eq!(p.instructions[0].src[0].swizzle, Swizzle::Y);
    }

    #[test]
    fn ldi_disassembly() {
        let p = assemble(Stage::Vertex, "ldi r4, 1.5\nend\n").unwrap();
        let text = disassemble(&p);
        assert!(text.contains("ldi r4, 1.5"));
    }
}
