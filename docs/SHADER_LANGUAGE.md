# The Photon shader language

Photon accepts a deliberately small, GLSL-like language. It is not a GLSL
implementation: there are no structs, arrays, preprocessor directives,
interfaces, samplers in function parameters or `#version` lines. The subset that
exists is fully parsed, type-checked, lowered to the vec4 ISA and covered by
diagnostics with exact line and column numbers.

```glsl
attribute vec3 a_position;
attribute vec3 a_normal;
attribute vec2 a_uv;

uniform mat4 u_mvp;
uniform sampler2D u_tex;
uniform vec3 u_light;

varying vec2 v_uv;
varying vec3 v_normal;

void main() {
    v_uv = a_uv;
    v_normal = a_normal;
    gl_Position = u_mvp * vec4(a_position, 1.0);
}
```

## Types

| Type | Components | Notes |
|---|---:|---|
| `void` | 0 | function return only |
| `bool` | 1 | conditions, comparisons |
| `int` | 1 | stored as FP32 in the GPU |
| `float` | 1 | FP32 |
| `vec2`, `vec3`, `vec4` | 2/3/4 | component-wise arithmetic |
| `mat2`, `mat3`, `mat4` | 4/9/16 | column-major |
| `sampler2D` | — | global uniforms only |

Implicit conversion is limited to **int → float**. Everything else needs an
explicit constructor. Constructors follow GLSL rules:

- `vec4(1.0)` fills all lanes; `vec4(v3, 1.0)` combines a vector and scalar;
  `vec4(v2, v2)` combines vectors.
- Matrix constructors accept a scalar diagonal, the matching number of column
  vectors, or all components.
- `sampler2D` and `void` cannot be constructed.

Matrix multiplication is column-major: `m * v` treats `v` as a column vector;
`a * b` composes matrices. Matrix indexing and mutating individual swizzle
components are rejected where they would require dynamic indexing or partial
writes the ISA cannot express.

## Declarations

Only four global qualifiers exist:

| Qualifier | Stages | Rules |
|---|---|---|
| `attribute` | vertex | fixed names/types: `a_position` vec3, `a_normal` vec3, `a_uv` vec2, `a_color` vec4 |
| `uniform` | both | stage-local vec4 slots; `mat4` consumes 4 slots |
| `varying` | both | must match by name and type between stages; max 8 |
| `const` | both | compile-time initializer, no builtins |

Locals are function-scoped and **zero-initialized** (deterministic, unlike
undefined GLSL locals). Globals may not have initializers except `const`.
Recursion is rejected. Functions can have up to 8 parameters and 32 functions
are allowed per stage.

## Statements

```
{ ... }
float x = 1.0;
if (condition) { ... } else { ... }
for (int i = 0; i < 4; i = i + 1) { ... }
while (condition) { ... }
break;
continue;
return;            // void functions
return expression; // non-void functions
discard;           // fragment stage only
```

`for` and `while` compile to branches and labels, not unrolled code. Loop bodies
still execute under the per-invocation instruction budget, so a hostile shader
terminates with `ExecError::StepLimit`.

## Expressions and operators

- Arithmetic: `+ - * /`, unary `-`.
- Comparisons: `< <= > >= == !=`, producing `bool`.
- Logic: `&& || !`.
- Swizzles: `xyzw`, `rgba`, `stpq`; reads may repeat or reorder lanes.
- Assignment and compound forms such as `x += 1.0` are supported for whole
  values and compatible swizzles.
- `?:` is not supported.
- No bitwise operators, shifts or integer division semantics beyond float
  storage.

## Built-in functions

| Function | Result |
|---|---|
| `dot(a, b)` | scalar dot product |
| `cross(a, b)` | vec3 cross product |
| `normalize(v)` | unit vector |
| `length(v)` | Euclidean length |
| `distance(a, b)` | `length(a - b)` |
| `reflect(i, n)` | reflected vector |
| `min(a, b)`, `max(a, b)` | component-wise |
| `abs(x)`, `floor(x)`, `fract(x)`, `sign(x)` | component-wise |
| `sqrt(x)`, `inversesqrt(x)` | square root / reciprocal square root |
| `pow(x, y)`, `mod(x, y)` | component-wise with scalar broadcasting |
| `sin(x)`, `cos(x)`, `tan(x)` | deterministic approximations |
| `exp(x)`, `log(x)` | natural exponential/logarithm |
| `step(edge, x)` | 0 or 1 |
| `smoothstep(e0, e1, x)` | Hermite interpolation |
| `clamp(x, lo, hi)` | component-wise |
| `mix(a, b, t)` | linear interpolation |
| `texture(sampler, uv)` | bilinear/mipmapped sample |
| `textureLod(sampler, uv, lod)` | explicit level of detail |

Vector widths must match unless the built-in explicitly accepts a scalar (for
example `step` and `pow`). `normalize`/`length` are lowered to `dot` + `rsq` so
the GPU path and the AST interpreter agree.

## Stage interface

| Name | Stage | Direction |
|---|---|---|
| `gl_Position` | vertex | output `vec4` clip position (required) |
| `gl_FragColor` | fragment | output `vec4` RGBA (required unless every path discards) |
| `gl_FragCoord` | fragment | input `vec4`: `(x+0.5, y+0.5, depth, 1/w)` |
| user varyings | vertex → fragment | matched by name/type, slots 1..8 |

Varyings are declared in the vertex stage in declaration order; the fragment
stage must declare the same names and types. A vertex may declare extra
varyings the fragment ignores. The linker reports mismatches as stage-tagged
errors.

## Compilation pipeline

1. **Lexer** — tokens with spans; rejects >256 KiB sources and unknown
   characters.
2. **Parser** — recursive descent, max nesting 64; reports the unexpected token.
3. **Checker** — scopes, types, constructors, function signatures, recursion,
   required outputs, uniform/varying/sampler limits.
4. **Codegen** — lowers expressions to vec4 operations, allocates registers,
   inlines user functions, assigns uniforms and varyings, patches branches.
5. **Linker** — compiles both stages, matches varyings, checks output slots.

The compiled result is a `Program` of Photon ISA instructions. The same
type-checked AST can be executed by the independent interpreter
(`photon_shader::eval`) for oracle tests and the Studio's reference view.

## Limits

| Limit | Value |
|---|---:|
| Source bytes per stage | 262,144 |
| Parser nesting | 64 |
| Checked expression/statement nodes | 200,000 |
| Functions per stage | 32 |
| Parameters per function | 8 |
| Uniform vec4 slots per stage | 64 |
| Varyings | 8 |
| Samplers per stage | 16 |
| Registers | 32 vec4 |
| Instructions per invocation | 65,536 (default executor limit) |
| Call depth | 32 |

## Error locations

Every diagnostic is a `ShaderError` with a stage, 1-based line, 1-based column
(Unicode scalar position) and message. For example:

```
fragment 2:23: undeclared identifier `missing_name`
```

The Studio displays these diagnostics directly and the shader test suite asserts
exact positions for lexer, parser, checker and linker failures.

## Differences from GLSL worth knowing

- `attribute`/`varying` instead of `in`/`out`.
- `gl_FragColor` instead of user-defined fragment outputs.
- No structs, arrays, preprocessor, `switch`, `do/while`, `?:` or bit
  operations.
- No samplers as function parameters; sample a uniform directly.
- Locals are zero-initialized.
- Recursion is rejected; `CALL`/`RET` still exist in the ISA and are tested
  directly.
- Integer values are stored as FP32.
- The fixed attribute set is the only vertex input layout.

These restrictions keep the compiler small enough to audit while still
supporting real shaders: the 100-program differential corpus, the Studio
playground and Photon Run all use this language.
