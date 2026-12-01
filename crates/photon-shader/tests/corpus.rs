//! Differential corpus: 100 shader programs compiled to the GPU ISA and
//! executed against the independent AST reference interpreter.
//!
//! Each program is a complete fragment shader with deterministic uniforms and
//! inputs. The reference interpreter shares the parser and checker but none of
//! the code generator or GPU executor.

use std::collections::BTreeMap;

use photon_gpu::{execute, Inputs, Limits, Stage, TextureSource};
use photon_math::Vec4;
use photon_shader::{
    compile_stage, evaluate, TextureBinding, Type, Value,
};

struct CorpusTextures {
    units: Vec<String>,
}

impl CorpusTextures {
    fn sample_named(&self, sampler: &str, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
        let level = lod.unwrap_or(0.0);
        let seed = sampler.len() as f32 * 0.037;
        [
            fract(u * 8.0 + level * 0.125 + seed),
            fract(v * 8.0 - level * 0.0625 + seed),
            fract((u + v) * 4.0 + 0.25),
            1.0,
        ]
    }
}

impl TextureBinding for CorpusTextures {
    fn sample(&self, sampler: &str, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
        self.sample_named(sampler, u, v, lod)
    }
}

impl TextureSource for CorpusTextures {
    fn sample(&self, sampler: u16, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
        let name = self
            .units
            .get(sampler as usize)
            .map(String::as_str)
            .unwrap_or("u_tex");
        self.sample_named(name, u, v, lod)
    }
}

fn fract(v: f32) -> f32 {
    v - v.floor()
}

/// Deterministic value in roughly `[-1, 1]`.
fn wobble(seed: u32) -> f32 {
    let n = (seed.wrapping_mul(2_654_435_761).wrapping_add(1_013_904_223)) % 10_000;
    n as f32 / 5_000.0 - 1.0
}

fn unit(seed: u32) -> f32 {
    (wobble(seed) + 1.0) * 0.5
}

fn standard_uniforms(variant: u32) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    map.insert(
        "u_a".to_string(),
        Value::vec4(
            wobble(variant * 7 + 1),
            wobble(variant * 7 + 2),
            wobble(variant * 7 + 3),
            wobble(variant * 7 + 4),
        ),
    );
    map.insert(
        "u_b".to_string(),
        Value::vec4(
            0.25 + unit(variant * 5 + 1),
            0.25 + unit(variant * 5 + 2),
            0.25 + unit(variant * 5 + 3),
            0.25 + unit(variant * 5 + 4),
        ),
    );
    map.insert(
        "u_t".to_string(),
        Value::float(0.15 + unit(variant * 3 + 1) * 1.7),
    );
    map.insert(
        "u_n".to_string(),
        Value::vec3(
            wobble(variant * 11 + 1),
            0.4 + unit(variant * 11 + 2),
            wobble(variant * 11 + 3),
        ),
    );
    map.insert(
        "u_l".to_string(),
        Value::vec3(
            0.3 + unit(variant * 13 + 1),
            0.2 + unit(variant * 13 + 2),
            0.5 + unit(variant * 13 + 3),
        ),
    );
    map.insert(
        "u_uvoff".to_string(),
        Value::vec2(wobble(variant * 17 + 1) * 0.2, wobble(variant * 17 + 2) * 0.2),
    );
    let scale = 0.4 + unit(variant) * 0.3;
    let m = photon_math::Mat4 {
        cols: [
            Vec4::new(scale, 0.1 * wobble(variant + 3), 0.0, 0.0),
            Vec4::new(0.0, scale, 0.2 * wobble(variant + 4), 0.0),
            Vec4::new(0.1 * wobble(variant + 5), 0.0, scale, 0.0),
            Vec4::new(
                0.1 * wobble(variant + 6),
                0.05 * wobble(variant + 7),
                0.1 * wobble(variant + 8),
                1.0,
            ),
        ],
    };
    map.insert("u_m".to_string(), Value::from_mat4(m));
    map
}

fn inputs(variant: u32) -> (BTreeMap<String, Value>, Vec4) {
    let mut globals = BTreeMap::new();
    let uv = (unit(variant * 19 + 1), unit(variant * 19 + 2));
    globals.insert(
        "v_uv".to_string(),
        Value::vec2(uv.0, uv.1),
    );
    let frag = Vec4::new(
        0.5 + unit(variant * 23 + 1) * 95.0,
        0.5 + unit(variant * 23 + 2) * 63.0,
        0.25 + unit(variant * 23 + 3) * 0.5,
        1.0,
    );
    globals.insert("gl_FragCoord".to_string(), Value::from_vec4(frag));
    (globals, frag)
}

fn template(case: u32) -> String {
    let variant = case / 10;
    let k = case % 10;
    let c1 = wobble(case * 31 + 5) * 0.75;
    let c2 = 0.5 + unit(case * 31 + 6);
    let c3 = 0.25 + unit(case * 31 + 7) * 1.5;
    let count = 2 + (variant % 5) as i32;
    let split = 1 + (variant as i32 % 3);
    match k {
        0 => format!(
            r#"
            uniform float u_t;
            uniform vec4 u_a;
            varying vec2 v_uv;
            void main() {{
                vec3 p = vec3(v_uv * 2.0 - 1.0, u_t * 0.5 + 0.125) * {c1:.6};
                float r = sin(p.x * {c2:.6} + u_t) + cos(p.y * {c3:.6} - u_t);
                r += exp(-abs(p.z)) + log(1.0 + dot(p, p));
                gl_FragColor = vec4(r, pow(max(abs(p.x), 0.001), 1.5), fract(u_t * p.y + u_a.x), 1.0);
            }}
            "#
        ),
        1 => format!(
            r#"
            uniform mat4 u_m;
            uniform vec4 u_a;
            varying vec2 v_uv;
            void main() {{
                vec4 p = u_m * vec4(v_uv - 0.5, u_a.z, 1.0);
                vec4 q = u_m * p;
                mat4 r = u_m * u_m;
                gl_FragColor = vec4(p.xy + q.xy * {c1:.6}, r[2].xy * {c2:.6});
            }}
            "#
        ),
        2 => format!(
            r#"
            uniform float u_t;
            varying vec2 v_uv;
            void main() {{
                float s = 0.0;
                for (int i = 0; i < {count}; i++) {{
                    float fi = float(i);
                    if (i == {split}) {{ continue; }}
                    s += sin(fi * 0.7 + u_t) * (v_uv.x + 0.25) / (fi + 1.0);
                    if (i == {count} - 1) {{ s *= {c1:.6}; }} else {{ s += 0.01; }}
                }}
                gl_FragColor = vec4(s, fract(s * 3.0 + {c2:.6}), clamp(s, 0.0, 1.0), 1.0);
            }}
            "#
        ),
        3 => format!(
            r#"
            uniform sampler2D u_tex;
            uniform float u_t;
            uniform vec2 u_uvoff;
            varying vec2 v_uv;
            void main() {{
                vec2 uv = v_uv * {c1:.6} + u_uvoff + u_t * 0.1;
                vec4 a = texture(u_tex, uv);
                vec4 b = textureLod(u_tex, uv.yx + vec2(0.05), {c2:.6} + u_t);
                gl_FragColor = a * 0.6 + b * 0.4 + vec4(0.0, 0.0, {c3:.6} * 0.25, 0.0);
            }}
            "#
        ),
        4 => format!(
            r#"
            uniform vec4 u_a;
            uniform vec4 u_b;
            varying vec2 v_uv;
            void main() {{
                vec4 c = u_a.wzyx;
                c.yz = u_b.xz * {c1:.6};
                vec2 d = c.zw + v_uv.xy;
                vec4 e;
                e.xy = d;
                e.zw = c.xy;
                e.x += c.y * {c2:.6};
                e.w -= d.x * {c3:.6};
                gl_FragColor = e.wzyx * vec4(1.0, {c1:.6}, 0.5, 1.0);
            }}
            "#
        ),
        5 => format!(
            r#"
            uniform vec3 u_n;
            uniform vec3 u_l;
            uniform float u_t;
            void main() {{
                vec3 n = normalize(u_n + vec3({c3:.6}, {c3:.6} * 0.5, 0.0));
                vec3 l = normalize(u_l);
                float d = max(dot(n, l), 0.0);
                vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));
                float spec = pow(max(dot(n, h), 0.0), 16.0 + u_t * {c1:.6});
                vec3 r = reflect(-l, n);
                gl_FragColor = vec4(d + spec, length(r) * {c2:.6}, distance(n, l), smoothstep(0.1, 0.9, d));
            }}
            "#
        ),
        6 => format!(
            r#"
            uniform float u_t;
            uniform sampler2D u_tex;
            varying vec2 v_uv;
            void main() {{
                float x = v_uv.x - 0.5;
                float y = v_uv.y - 0.5;
                bool inside = dot(vec2(x, y), vec2(x, y)) < {c1:.6};
                float band = abs(fract((x + y) * {c2:.6} + u_t) - 0.5) * 2.0;
                vec4 a = texture(u_tex, v_uv + vec2({c3:.6} * 0.1));
                gl_FragColor = inside ? vec4(1.0 - band, band, a.x * a.y, 1.0) : vec4(0.1, 0.2, 0.3, 1.0);
            }}
            "#
        ),
        7 => format!(
            r#"
            uniform float u_t;
            float hash(float n) {{ return fract(sin(n * 0.37) * 7.13); }}
            float noise1(float x) {{
                float i = floor(x);
                float f = fract(x);
                return mix(hash(i), hash(i + 1.0), f * f * (3.0 - 2.0 * f));
            }}
            void main() {{
                vec2 p = gl_FragCoord.xy * 0.01 + u_t;
                float n = noise1(p.x * {c1:.6}) + noise1(p.y * {c2:.6}) * 0.5;
                gl_FragColor = vec4(n, fract(n * 8.0 + {c3:.6}), 0.5 + 0.5 * sin(n * 6.2831), 1.0);
            }}
            "#
        ),
        8 => format!(
            r#"
            const float K = {c1:.6};
            uniform float u_t;
            void main() {{
                mat3 m = mat3(vec3(1.0, 0.2, 0.1), vec3(-0.2, 1.0, 0.0), vec3(0.1, 0.0, 1.0));
                vec3 p = m * vec3(u_t, {c2:.6}, {c3:.6} * 0.5);
                int k = {count};
                float acc = 0.0;
                for (int i = 0; i < k; i++) {{
                    acc += (p.x + p.y * 0.5 + p.z * 0.25) * K + float(i) * 0.125;
                }}
                gl_FragColor = vec4(acc, p.z, m[1][2], 1.0);
            }}
            "#
        ),
        _ => format!(
            r#"
            uniform float u_t;
            varying vec2 v_uv;
            void main() {{
                vec2 p = v_uv - 0.5;
                float r = length(p);
                if (r > {c1:.6} * 0.1 + 0.44) {{ discard; }}
                float rings = step(0.5, fract(r * {c2:.6} + u_t));
                vec2 safe = normalize(p + vec2(0.001, 0.002));
                float a = clamp(dot(safe, vec2(1.0, 0.0)), -1.0, 1.0);
                float edge = smoothstep(0.0, {c3:.6}, r);
                gl_FragColor = vec4(rings, a * 0.5 + 0.5, edge, 1.0);
            }}
            "#
        ),
    }
}

fn gpu_uniforms(
    analyzed: &photon_shader::Analyzed,
    values: &BTreeMap<String, Value>,
) -> Vec<Vec4> {
    let count = analyzed
        .uniforms
        .iter()
        .map(|u| u.slot + u.ty.matrix_size().unwrap_or(1))
        .max()
        .unwrap_or(0);
    let mut slots = vec![Vec4::ZERO; count];
    for uniform in &analyzed.uniforms {
        let value = values
            .get(&uniform.name)
            .unwrap_or_else(|| panic!("missing uniform {}", uniform.name));
        let columns = uniform.ty.matrix_size().unwrap_or(1);
        for column in 0..columns {
            let mut lane = [0.0f32; 4];
            for row in 0..4 {
                lane[row] = value.component(column * 4 + row);
            }
            slots[uniform.slot + column] = Vec4::new(lane[0], lane[1], lane[2], lane[3]);
        }
    }
    slots
}

fn gpu_values(
    analyzed: &photon_shader::Analyzed,
    globals: &BTreeMap<String, Value>,
    frag: Vec4,
) -> [Vec4; 16] {
    let mut values = [Vec4::ZERO; 16];
    // Varying slots are derived from the stage layout, which for a standalone
    // stage starts at 1 in declaration order.
    for (index, varying) in analyzed.varyings.iter().enumerate() {
        let value = globals
            .get(&varying.name)
            .unwrap_or_else(|| panic!("missing varying {}", varying.name));
        values[index + 1] = Vec4::new(
            value.component(0),
            value.component(1),
            value.component(2),
            value.component(3),
        );
    }
    values[15] = frag;
    values
}

fn close(a: f32, b: f32) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        return a == b;
    }
    let tolerance = 2.0e-3 + 2.0e-3 * a.abs().max(b.abs());
    (a - b).abs() <= tolerance
}

#[test]
fn hundred_programs_match_reference() {
    let mut cases = 0;
    for case in 0..100u32 {
        let source = template(case);
        let stage = compile_stage(Stage::Fragment, &source).unwrap_or_else(|error| {
            panic!("case {case} failed to compile: {error}\n{source}");
        });
        let analyzed = &stage.analyzed;
        let uniforms_by_name = standard_uniforms(case / 10);
        let (mut globals, frag) = inputs(case);
        for uniform in &analyzed.uniforms {
            let value = uniforms_by_name
                .get(&uniform.name)
                .unwrap_or_else(|| panic!("case {case}: no value for {}", uniform.name));
            globals.insert(uniform.name.clone(), value.clone());
        }
        let sampler_names: Vec<String> = analyzed.samplers.clone();
        let textures = CorpusTextures {
            units: sampler_names,
        };
        let uniforms = gpu_uniforms(analyzed, &globals);
        let values = gpu_values(analyzed, &globals, frag);
        let inputs = Inputs {
            values: &values,
            uniforms: &uniforms,
            textures: &textures,
        };
        let execution = execute(&stage.program, &inputs, Limits::default())
            .unwrap_or_else(|error| panic!("case {case}: GPU execution failed: {error}"));
        let execution_again = execute(&stage.program, &inputs, Limits::default())
            .unwrap_or_else(|error| panic!("case {case}: GPU execution failed: {error}"));
        assert_eq!(
            execution, execution_again,
            "case {case}: GPU execution is not deterministic"
        );

        let globals: BTreeMap<String, Value> = globals;
        let reference = evaluate(analyzed, globals, &textures)
            .unwrap_or_else(|error| panic!("case {case}: reference failed: {error}"));
        assert_eq!(
            execution.discarded, reference.discarded,
            "case {case}: discard mismatch\n{source}"
        );
        if reference.discarded {
            cases += 1;
            continue;
        }
        let gpu = execution.output(0).unwrap_or(Vec4::ZERO);
        let reference_color = reference
            .global("gl_FragColor")
            .unwrap_or_else(|| panic!("case {case}: reference did not write gl_FragColor"));
        assert_eq!(
            reference_color.ty,
            Type::Vec4,
            "case {case}: reference color type"
        );
        for lane in 0..4 {
            assert!(
                close(gpu[lane], reference_color.component(lane)),
                "case {case} lane {lane}: gpu {} reference {}\nsource:\n{source}",
                gpu[lane],
                reference_color.component(lane)
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 100);
}
