# Photon GPU instruction set

Photon's GPU is a scalar-vector machine built around **32 vec4 registers** of
FP32 lanes. An instruction operates on four lanes at a time. Sources can be
swizzled, negated or made absolute independently; destinations have a 4-lane
write mask. There is one code path, no hidden state, and every instruction is
validated before execution.

## Machine model

| Resource | Count | Notes |
|---|---:|---|
| vec4 registers | 32 | `r0`..`r31`, each four FP32 lanes |
| input slots | 16 | vertex attributes or fragment varyings |
| output slots | 16 | `gl_Position`, varyings, `gl_FragColor` |
| uniform vec4 slots | 64 per stage | stage-local; matrices use one slot per column |
| texture samplers | 16 | stage-local names mapped to sampler indices |
| call stack | bounded | `CALL`/`RET`, max depth enforced by the executor |
| recursion | disallowed in GLSL | `CALL` still exists and is tested |

Execution is deterministic: the interpreter runs one instruction at a time with
checked register, slot and target indices. No instruction can access memory
outside its validated program.

## Encoding

Each instruction is a 64-bit core word, optionally followed by a 32-bit literal
word. The decoder reads little-endian words and rejects truncation.

| Bits | Field |
|---|---|
| 0..7 | opcode |
| 8..12 | destination register |
| 13..16 | destination write mask |
| 17..21 | source A register |
| 22..26 | source B register |
| 27..31 | source C register |
| 32..39 | source A swizzle (four 2-bit lanes) |
| 40..47 | source B swizzle |
| 48..55 | source C swizzle |
| 56..61 | negate/abs flags |
| 62..63 | literal mode |

Literal modes:

| Mode | Payload | Used by |
|---|---|---|
| none | — | most arithmetic |
| `f32` | 32-bit float bits | `ldi` |
| target | instruction index | `jmp`, `jz`, `jnz`, `call` |
| slot | 0..15 | `ldin`, `ldunif`, `stout` |
| texture | sampler slot | `tex`, `texlod` |

Branch targets count **instructions**, not 64-bit words. `Program::encode`
produces the word stream; `Program::decode`/`from_bytes` validate it and return
typed `IsaError`s. `Program::validate` checks every branch target, register,
slot and stage restriction.

## Assembly syntax

```
; comments start with ';'
ldi    r0, 1.0
mul    r1.xy, r0, r2.yx
add    r3, -r1, |r4|          ; negate and absolute value
stout  0, r3                  ; output slot 0 (gl_Position / gl_FragColor)
end
```

- Registers: `r0` .. `r31`.
- Destination masks: `.x`, `.y`, `.z`, `.w`, `.xy`, `.xyz`, `.xyzw` (any
  non-empty subset). A source swizzle may repeat lanes: `r0.xxyy`.
- A short source swizzle repeats its first lane into the missing lanes, so
  `r0.x` means `r0.xxxx`, which is how scalar broadcasts are written.
- `-r0` negates; `|r0|` takes absolute value; combined `-|r0|` is accepted.
- Labels are supported on their own line (`L0:`), and branch instructions use
  labels or instruction indices.
- Immediates are decimal floats (`1`, `-0.5`, `2.5e-3`).

The assembler is intentionally strict: unknown opcodes, too few arguments,
out-of-range registers/slots, invalid masks and bad targets are errors with a
source line and column.

## Opcodes

### Data movement

| Mnemonic | Semantics |
|---|---|
| `nop` | do nothing |
| `mov dst, a` | component-wise copy |
| `ldi dst, imm` | load a float literal into the masked lanes |
| `ldin dst, slot` | read a vertex attribute or fragment varying |
| `ldunif dst, slot` | read a uniform vec4 slot |
| `stout slot, src` | write an output slot |

### Arithmetic

| Mnemonic | Semantics |
|---|---|
| `add dst, a, b` | `a + b` |
| `sub dst, a, b` | `a - b` |
| `mul dst, a, b` | `a * b` |
| `div dst, a, b` | `a / b` |
| `mad dst, a, b, c` | `a * b + c` |
| `min dst, a, b` | component-wise minimum |
| `max dst, a, b` | component-wise maximum |
| `abs dst, a` | absolute value |
| `floor dst, a` | floor |
| `frac dst, a` | fractional part |
| `sqrt dst, a` | square root |
| `rsq dst, a` | reciprocal square root |

### Deterministic transcendentals

`exp2`, `log2`, `sin`, `cos` and `pow` are implemented in
`photon-gpu::mathfn` using range reduction and polynomial approximation. They do
not call libm, so results are stable across runs and platforms for the same
inputs. Accuracy is tested against `std` math within a small tolerance.

### Vector operations

| Mnemonic | Semantics |
|---|---|
| `dot2 dst.x, a, b` | two-lane dot product into lane x |
| `dot3 dst.x, a, b` | three-lane dot product |
| `dot4 dst.x, a, b` | four-lane dot product |
| `cross dst.xyz, a, b` | three-lane cross product |

The compiler lowers `normalize` to `dot3` + `rsq` + `mul`, and matrix products
to dot products.

### Comparison and booleans

`lt`, `le`, `gt`, `ge`, `eq`, `ne` write `1.0` or `0.0` per lane. `and`, `or`
and `not` operate on numeric truthiness (`0.0` is false). Comparisons assume the
same float semantics as the rest of the machine; NaN comparisons are false
except `ne`, which is true, matching IEEE-754 behavior.

### Texture

| Mnemonic | Semantics |
|---|---|
| `tex dst, coord, tN` | sample sampler N at `coord.xy` |
| `texlod dst, coord, tN` | sample using `coord.z` as the level of detail |

Both forms take a coordinate register and a sampler slot. `texlod` reads the
LOD from `coord.z`; `tex` leaves the LOD implicit. Texture sampling is delegated
to the `TextureSource` trait, keeping the GPU independent of image formats.

### Control flow

| Mnemonic | Semantics |
|---|---|
| `jmp label` | unconditional branch |
| `jz src, label` | branch if `src.x == 0` |
| `jnz src, label` | branch if `src.x != 0` |
| `call label` | push return address and branch |
| `ret` | return from `call` |
| `discard` | fragment-only: drop the fragment |
| `end` | stop the invocation |

The executor maintains a bounded call stack and a configurable instruction
budget. Exceeding either produces a typed `ExecError`; it cannot hang the
renderer. `discard` in a vertex program is rejected during validation.

## Shader-stage conventions

| Output slot | Vertex | Fragment |
|---|---|---|
| 0 | `gl_Position` (vec4 clip position) | `gl_FragColor` (RGBA) |
| 1..8 | user varyings | user varyings |
| 15 | — | `gl_FragCoord` input |

The vertex stage reads attributes from input slots 0..3 (`a_position`,
`a_normal`, `a_uv`, `a_color`). The fragment stage reads linked varyings in the
same slots and `gl_FragCoord` in slot 15. Uniform slots are stage-local; the
linker/code generator assigns packed vec4 slots, with a mat4 occupying four.

## Example

A typical vertex shader compiles to:

```
  ldin r0, 0
  ldin r1, 1
  ldunif r2, 0
  ldunif r3, 1
  ldunif r4, 2
  ldunif r5, 3
  mov r6.xyz, r0
  ldi r7, 1.0
  mov r6.w, r7
  dot4 r7.x, r2, r6
  dot4 r7.y, r3, r6
  dot4 r7.z, r4, r6
  dot4 r7.w, r5, r6
  stout 0, r7
  stout 1, r1
  end
```

## Limits and validation

- 32 registers; a write to `r32` is rejected at assembly/validation time.
- Destination masks must be non-empty.
- Branch and call targets must be inside the instruction array.
- `ldin`/`ldunif`/`stout` slot numbers must be less than 16.
- Sampler indices are encoded in a literal; the shader language exposes at most 16 samplers per stage.
- Programs must be non-empty and end with `end` in generated code.
- The executor checks inputs and uniforms at runtime and returns
  `ExecError::MissingInput`/`MissingUniform` rather than reading garbage.
- Execution steps and call depth are bounded per invocation.

## Why a vector ISA?

A scalar ISA would need four instructions for every color, position and matrix
operation. A vec4 ISA maps naturally to graphics data, keeps register pressure
low, and makes the compiler's lowering visible and inspectable. The cost is an
extra layer of validation and a small interpreter; both are exercised by the
differential corpus and the 100-case malformed-bytecode test.
