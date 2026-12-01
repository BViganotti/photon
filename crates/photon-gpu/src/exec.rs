//! Deterministic GPU program execution.
//!
//! Registers are vec4 FP32 lanes. Every instruction is decoded before execution
//! and every input, uniform, output slot, branch target and register is bounds
//! checked. A step limit and call-depth limit make hostile programs terminate
//! with a typed error.

use std::fmt;

use photon_math::Vec4;

use crate::isa::{Instr, Lit, Op, Program, Src, Stage, OUTPUT_SLOTS, REG_COUNT};
use crate::mathfn;

/// A source of texture samples for the `TEX`/`TEXLOD` instructions.
pub trait TextureSource {
    /// Sample sampler slot `sampler` at normalized `(u, v)` with an optional
    /// explicit level of detail. Implementations must be deterministic and
    /// bounded.
    fn sample(&self, sampler: u16, u: f32, v: f32, lod: Option<f32>) -> [f32; 4];
}

/// Texture source used when no textures are bound.
pub struct NoTextures;

impl TextureSource for NoTextures {
    fn sample(&self, _sampler: u16, _u: f32, _v: f32, _lod: Option<f32>) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Inputs and resources for one shader invocation.
pub struct Inputs<'a> {
    /// Vertex attributes (vertex stage) or varyings (fragment stage).
    pub values: &'a [Vec4],
    /// Uniform vec4 slots.
    pub uniforms: &'a [Vec4],
    /// Bound texture samplers.
    pub textures: &'a dyn TextureSource,
}

impl<'a> Inputs<'a> {
    /// Inputs with no textures.
    pub fn new(values: &'a [Vec4], uniforms: &'a [Vec4]) -> Self {
        Self {
            values,
            uniforms,
            textures: &NoTextures,
        }
    }
}

/// Execution limits.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum executed instructions per invocation.
    pub max_steps: u32,
    /// Maximum nested `CALL` depth.
    pub max_call_depth: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_steps: 65_536,
            max_call_depth: 32,
        }
    }
}

/// Result of one shader invocation.
#[derive(Clone, Debug, PartialEq)]
pub struct Execution {
    /// Output slots; only slots present in `written` are meaningful.
    pub outputs: [Vec4; OUTPUT_SLOTS],
    /// Bit `i` is set when output slot `i` was written.
    pub written: u16,
    /// Whether the fragment executed `DISCARD`.
    pub discarded: bool,
    /// Number of instructions executed.
    pub steps: u32,
    /// Number of texture samples performed.
    pub texture_samples: u32,
}

impl Default for Execution {
    fn default() -> Self {
        Self {
            outputs: [Vec4::ZERO; OUTPUT_SLOTS],
            written: 0,
            discarded: false,
            steps: 0,
            texture_samples: 0,
        }
    }
}

impl Execution {
    /// Output at a slot, if written.
    pub fn output(&self, slot: u16) -> Option<Vec4> {
        if slot as usize >= OUTPUT_SLOTS || self.written & (1 << slot) == 0 {
            None
        } else {
            Some(self.outputs[slot as usize])
        }
    }
}

/// Typed execution error.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecError {
    /// Step limit exhausted.
    StepLimit(u32),
    /// Program counter left the instruction array.
    BadPc(u32),
    /// Branch or call target is invalid at runtime.
    BadTarget(u32),
    /// Register index invalid (should have been caught at validation).
    BadRegister(u8),
    /// Input slot has no value.
    MissingInput(u16),
    /// Uniform slot has no value.
    MissingUniform(u16),
    /// Output slot outside `0..OUTPUT_SLOTS`.
    BadOutput(u16),
    /// `RET` with an empty call stack.
    RetWithoutCall,
    /// Call depth limit exhausted.
    CallDepth(u32),
    /// `DISCARD` in a vertex shader.
    DiscardInVertex,
    /// Program ended without executing `END`.
    MissingEnd,
    /// Program counter loop with no progress guard.
    PcOverflow,
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecError::StepLimit(n) => write!(f, "shader exceeded the {n}-step limit"),
            ExecError::BadPc(pc) => write!(f, "program counter {pc} is out of range"),
            ExecError::BadTarget(t) => write!(f, "branch target {t} is out of range"),
            ExecError::BadRegister(r) => write!(f, "register r{r} is out of range"),
            ExecError::MissingInput(s) => write!(f, "input slot {s} is not bound"),
            ExecError::MissingUniform(s) => write!(f, "uniform slot {s} is not bound"),
            ExecError::BadOutput(s) => write!(f, "output slot {s} is out of range"),
            ExecError::RetWithoutCall => write!(f, "ret without a matching call"),
            ExecError::CallDepth(n) => write!(f, "call depth exceeded {n}"),
            ExecError::DiscardInVertex => write!(f, "discard is not valid in a vertex shader"),
            ExecError::MissingEnd => write!(f, "program ended without `end`"),
            ExecError::PcOverflow => write!(f, "program counter overflow"),
        }
    }
}

impl std::error::Error for ExecError {}

/// Execute a validated program.
pub fn execute(
    program: &Program,
    inputs: &Inputs<'_>,
    limits: Limits,
) -> Result<Execution, ExecError> {
    let mut regs = [Vec4::ZERO; REG_COUNT];
    let mut out = Execution::default();
    let mut pc: usize = 0;
    let mut stack: Vec<u32> = Vec::new();

    loop {
        if out.steps >= limits.max_steps {
            return Err(ExecError::StepLimit(limits.max_steps));
        }
        if pc >= program.instructions.len() {
            return Err(ExecError::MissingEnd);
        }
        let instr = program.instructions[pc];
        out.steps = out.steps.saturating_add(1);
        let next = pc + 1;
        let mut jumped = false;
        let mut stop = false;

        use Op::*;
        match instr.op {
            Nop => {}
            End => stop = true,
            Ldi => {
                let v = match instr.lit {
                    Lit::Imm(v) => v,
                    _ => 0.0,
                };
                write_masked(&mut regs, instr.dst, instr.mask, Vec4::splat(v))?;
            }
            Mov => {
                let a = read_src(&regs, instr.src[0]);
                write_masked(&mut regs, instr.dst, instr.mask, a)?;
            }
            Add | Sub | Mul | Div | Min | Max | Pow => {
                let a = read_src(&regs, instr.src[0]);
                let b = read_src(&regs, instr.src[1]);
                let v = match instr.op {
                    Add => a + b,
                    Sub => a - b,
                    Mul => a * b,
                    Div => a / b,
                    Min => a.min(b),
                    Max => a.max(b),
                    Pow => Vec4::new(
                        mathfn::pow(a.x, b.x),
                        mathfn::pow(a.y, b.y),
                        mathfn::pow(a.z, b.z),
                        mathfn::pow(a.w, b.w),
                    ),
                    _ => unreachable!(),
                };
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            Mad => {
                let a = read_src(&regs, instr.src[0]);
                let b = read_src(&regs, instr.src[1]);
                let c = read_src(&regs, instr.src[2]);
                write_masked(&mut regs, instr.dst, instr.mask, a * b + c)?;
            }
            Abs | Floor | Frac | Sqrt | Rsq | Exp2 | Log2 | Sin | Cos | Not => {
                let a = read_src(&regs, instr.src[0]);
                let v = match instr.op {
                    Abs => Vec4::new(
                        mathfn::abs(a.x),
                        mathfn::abs(a.y),
                        mathfn::abs(a.z),
                        mathfn::abs(a.w),
                    ),
                    Floor => Vec4::new(
                        mathfn::floor(a.x),
                        mathfn::floor(a.y),
                        mathfn::floor(a.z),
                        mathfn::floor(a.w),
                    ),
                    Frac => Vec4::new(
                        mathfn::fract(a.x),
                        mathfn::fract(a.y),
                        mathfn::fract(a.z),
                        mathfn::fract(a.w),
                    ),
                    Sqrt => Vec4::new(
                        mathfn::sqrt(a.x),
                        mathfn::sqrt(a.y),
                        mathfn::sqrt(a.z),
                        mathfn::sqrt(a.w),
                    ),
                    Rsq => Vec4::new(
                        mathfn::rsqrt(a.x),
                        mathfn::rsqrt(a.y),
                        mathfn::rsqrt(a.z),
                        mathfn::rsqrt(a.w),
                    ),
                    Exp2 => Vec4::new(
                        mathfn::exp2(a.x),
                        mathfn::exp2(a.y),
                        mathfn::exp2(a.z),
                        mathfn::exp2(a.w),
                    ),
                    Log2 => Vec4::new(
                        mathfn::log2(a.x),
                        mathfn::log2(a.y),
                        mathfn::log2(a.z),
                        mathfn::log2(a.w),
                    ),
                    Sin => Vec4::new(
                        mathfn::sin(a.x),
                        mathfn::sin(a.y),
                        mathfn::sin(a.z),
                        mathfn::sin(a.w),
                    ),
                    Cos => Vec4::new(
                        mathfn::cos(a.x),
                        mathfn::cos(a.y),
                        mathfn::cos(a.z),
                        mathfn::cos(a.w),
                    ),
                    Not => Vec4::new(
                        bool_f(a.x == 0.0),
                        bool_f(a.y == 0.0),
                        bool_f(a.z == 0.0),
                        bool_f(a.w == 0.0),
                    ),
                    _ => unreachable!(),
                };
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            Dot2 | Dot3 | Dot4 => {
                let a = read_src(&regs, instr.src[0]);
                let b = read_src(&regs, instr.src[1]);
                let d = match instr.op {
                    Dot2 => a.x * b.x + a.y * b.y,
                    Dot3 => a.x * b.x + a.y * b.y + a.z * b.z,
                    Dot4 => a.dot(b),
                    _ => unreachable!(),
                };
                write_masked(&mut regs, instr.dst, instr.mask, Vec4::splat(d))?;
            }
            Cross => {
                let a = read_src(&regs, instr.src[0]);
                let b = read_src(&regs, instr.src[1]);
                let c = a.xyz().cross(b.xyz());
                write_masked(&mut regs, instr.dst, instr.mask, c.extend(0.0))?;
            }
            Lt | Le | Gt | Ge | Eq | Ne => {
                let a = read_src(&regs, instr.src[0]);
                let b = read_src(&regs, instr.src[1]);
                let mut v = Vec4::ZERO;
                for i in 0..4 {
                    let x = a[i];
                    let y = b[i];
                    let truth = match instr.op {
                        Lt => x < y,
                        Le => x <= y,
                        Gt => x > y,
                        Ge => x >= y,
                        Eq => x == y,
                        Ne => x != y,
                        _ => unreachable!(),
                    };
                    v[i] = bool_f(truth);
                }
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            And | Or => {
                let a = read_src(&regs, instr.src[0]);
                let b = read_src(&regs, instr.src[1]);
                let mut v = Vec4::ZERO;
                for i in 0..4 {
                    let truth = match instr.op {
                        And => a[i] != 0.0 && b[i] != 0.0,
                        Or => a[i] != 0.0 || b[i] != 0.0,
                        _ => unreachable!(),
                    };
                    v[i] = bool_f(truth);
                }
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            Tex | TexLod => {
                let coord = read_src(&regs, instr.src[0]);
                let sampler = match instr.lit {
                    Lit::Tex(s) => s,
                    _ => 0,
                };
                let lod = if instr.op == Op::TexLod {
                    Some(sanitize(coord.z))
                } else {
                    None
                };
                let sample = inputs
                    .textures
                    .sample(sampler, sanitize(coord.x), sanitize(coord.y), lod);
                let v = Vec4::new(
                    sanitize(sample[0]),
                    sanitize(sample[1]),
                    sanitize(sample[2]),
                    sanitize(sample[3]),
                );
                out.texture_samples = out.texture_samples.saturating_add(1);
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            LdIn => {
                let slot = match instr.lit {
                    Lit::Slot(s) => s,
                    _ => 0,
                };
                let v = inputs
                    .values
                    .get(slot as usize)
                    .copied()
                    .ok_or(ExecError::MissingInput(slot))?;
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            LdUnif => {
                let slot = match instr.lit {
                    Lit::Slot(s) => s,
                    _ => 0,
                };
                let v = inputs
                    .uniforms
                    .get(slot as usize)
                    .copied()
                    .ok_or(ExecError::MissingUniform(slot))?;
                write_masked(&mut regs, instr.dst, instr.mask, v)?;
            }
            StOut => {
                let slot = match instr.lit {
                    Lit::Slot(s) => s,
                    _ => 0,
                };
                if slot as usize >= OUTPUT_SLOTS {
                    return Err(ExecError::BadOutput(slot));
                }
                let v = read_src(&regs, instr.src[0]);
                let existing = out.outputs[slot as usize];
                out.outputs[slot as usize] = merge_masked(existing, v, instr.mask);
                out.written |= 1 << slot;
            }
            Jmp => {
                let target = target_of(instr)?;
                pc = target;
                jumped = true;
            }
            Jz | Jnz => {
                let cond = read_src(&regs, instr.src[0]).x;
                let take = if instr.op == Jz {
                    cond == 0.0
                } else {
                    cond != 0.0
                };
                if take {
                    pc = target_of(instr)?;
                    jumped = true;
                }
            }
            Call => {
                let target = target_of(instr)?;
                if stack.len() >= limits.max_call_depth as usize {
                    return Err(ExecError::CallDepth(limits.max_call_depth));
                }
                let ret = u32::try_from(next).map_err(|_| ExecError::PcOverflow)?;
                stack.push(ret);
                pc = target;
                jumped = true;
            }
            Ret => {
                let ret = stack.pop().ok_or(ExecError::RetWithoutCall)?;
                pc = ret as usize;
                jumped = true;
            }
            Discard => {
                if program.stage != Stage::Fragment {
                    return Err(ExecError::DiscardInVertex);
                }
                out.discarded = true;
                stop = true;
            }
        }

        if stop {
            return Ok(out);
        }
        if !jumped {
            pc = next;
        }
        if pc > program.instructions.len() {
            return Err(ExecError::BadPc(pc as u32));
        }
    }
}

fn target_of(instr: Instr) -> Result<usize, ExecError> {
    match instr.lit {
        Lit::Target(t) => Ok(t as usize),
        _ => Err(ExecError::BadTarget(0)),
    }
}

fn read_src(regs: &[Vec4; REG_COUNT], src: Src) -> Vec4 {
    let r = regs[src.reg as usize];
    let mut v = Vec4::new(
        r[src.swizzle.0[0] as usize],
        r[src.swizzle.0[1] as usize],
        r[src.swizzle.0[2] as usize],
        r[src.swizzle.0[3] as usize],
    );
    if src.abs {
        v = Vec4::new(
            mathfn::abs(v.x),
            mathfn::abs(v.y),
            mathfn::abs(v.z),
            mathfn::abs(v.w),
        );
    }
    if src.negate {
        v = -v;
    }
    v
}

fn merge_masked(existing: Vec4, value: Vec4, mask: u8) -> Vec4 {
    let mut v = existing;
    for i in 0..4 {
        if mask & (1 << i) != 0 {
            v[i] = value[i];
        }
    }
    v
}

fn write_masked(
    regs: &mut [Vec4; REG_COUNT],
    dst: u8,
    mask: u8,
    value: Vec4,
) -> Result<(), ExecError> {
    if dst as usize >= REG_COUNT {
        return Err(ExecError::BadRegister(dst));
    }
    regs[dst as usize] = merge_masked(regs[dst as usize], value, mask);
    Ok(())
}

fn bool_f(v: bool) -> f32 {
    if v {
        1.0
    } else {
        0.0
    }
}

fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::assemble;

    fn run(src: &str, values: &[Vec4], uniforms: &[Vec4]) -> Execution {
        let p = assemble(Stage::Vertex, src).unwrap();
        execute(&p, &Inputs::new(values, uniforms), Limits::default()).unwrap()
    }

    #[test]
    fn arithmetic_and_swizzle() {
        let e = run(
            "ldi r0, 2.0\nldi r1, 3.0\nmul r2, r0, r1\nadd r2.xyz, r2, r0\nstout 0, r2\nend\n",
            &[],
            &[],
        );
        assert_eq!(e.output(0), Some(Vec4::new(8.0, 8.0, 8.0, 6.0)));
    }

    #[test]
    fn branches_and_mad() {
        let e = run(
            "ldi r0, 1.0\nldi r1, 2.0\nldi r2, 3.0\nmad r3, r0, r1, r2\njz r0.x, skip\nstout 0, r3\nend\nskip:\nldi r4, 9.0\nstout 0, r4\nend\n",
            &[],
            &[],
        );
        assert_eq!(e.output(0).unwrap().x, 5.0);
    }

    #[test]
    fn loop_and_step_limit() {
        let src = "ldi r0, 0.0\nloop:\nadd r0, r0, r0\njmp loop\n";
        let p = assemble(Stage::Vertex, src).unwrap();
        let err = execute(&p, &Inputs::new(&[], &[]), Limits::default()).unwrap_err();
        assert!(matches!(err, ExecError::StepLimit(_)));
    }

    #[test]
    fn call_and_ret() {
        let src = "ldi r0, 4.0\ncall twice\nstout 0, r0\nend\ntwice:\nadd r0, r0, r0\nret\n";
        let e = run(src, &[], &[]);
        assert_eq!(e.output(0).unwrap().x, 8.0);
    }

    #[test]
    fn varying_and_uniform_loads() {
        let values = [Vec4::new(1.0, 2.0, 3.0, 4.0)];
        let uniforms = [Vec4::new(10.0, 20.0, 30.0, 40.0)];
        let e = run(
            "ldin r0, 0\nldunif r1, 0\nadd r2, r0, r1\nstout 0, r2\nend\n",
            &values,
            &uniforms,
        );
        assert_eq!(e.output(0), Some(Vec4::new(11.0, 22.0, 33.0, 44.0)));
    }

    #[test]
    fn missing_bindings_are_errors() {
        let p = assemble(Stage::Vertex, "ldin r0, 3\nstout 0, r0\nend\n").unwrap();
        assert_eq!(
            execute(&p, &Inputs::new(&[], &[]), Limits::default()),
            Err(ExecError::MissingInput(3))
        );
        let p = assemble(Stage::Vertex, "ldunif r0, 2\nstout 0, r0\nend\n").unwrap();
        assert_eq!(
            execute(&p, &Inputs::new(&[], &[]), Limits::default()),
            Err(ExecError::MissingUniform(2))
        );
    }

    #[test]
    fn discard_only_in_fragment() {
        assert!(assemble(Stage::Vertex, "discard\nend\n").is_err());
        let p = assemble(Stage::Fragment, "discard\nend\n").unwrap();
        let e = execute(&p, &Inputs::new(&[], &[]), Limits::default()).unwrap();
        assert!(e.discarded);
    }

    #[test]
    fn comparisons_and_logic() {
        let e = run(
            "ldi r0, 2.0\nldi r1, 3.0\nlt r2, r0, r1\ngt r3, r0, r1\nand r4, r2, r3\nne r5, r2, r3\nstout 0, r4\nstout 1, r5\nend\n",
            &[],
            &[],
        );
        assert_eq!(e.output(0).unwrap().x, 0.0);
        assert_eq!(e.output(1).unwrap().x, 1.0);
    }

    #[test]
    fn texture_reads_are_counted() {
        struct Fixed;
        impl TextureSource for Fixed {
            fn sample(&self, _s: u16, _u: f32, _v: f32, _l: Option<f32>) -> [f32; 4] {
                [0.25, 0.5, 0.75, 1.0]
            }
        }
        let p = assemble(
            Stage::Fragment,
            "ldi r0, 0.5\nldi r0.z, 2.0\ntexlod r1, r0, t3\nstout 0, r1\nend\n",
        )
        .unwrap();
        let textures = Fixed;
        let e = execute(
            &p,
            &Inputs {
                values: &[],
                uniforms: &[],
                textures: &textures,
            },
            Limits::default(),
        )
        .unwrap();
        assert_eq!(e.texture_samples, 1);
        assert_eq!(e.output(0), Some(Vec4::new(0.25, 0.5, 0.75, 1.0)));
    }

    #[test]
    fn deterministic_repeat() {
        let src = "ldi r0, 0.5\nsin r1, r0\ncos r2, r0\nexp2 r3, r0\nstout 0, r1\nstout 1, r2\nstout 2, r3\nend\n";
        let a = run(src, &[], &[]);
        let b = run(src, &[], &[]);
        assert_eq!(a.outputs, b.outputs);
        assert_eq!(a.steps, b.steps);
    }
}
