//! Public-API coverage for assembly, execution, control flow and math.

use photon_gpu::asm::{assemble, disassemble};
use photon_gpu::{execute, mathfn, Inputs, Limits, Stage, TextureSource};
use photon_math::Vec4;

fn run(source: &str) -> photon_gpu::Execution {
    let program = assemble(Stage::Vertex, source).expect("assemble");
    execute(&program, &Inputs::new(&[], &[]), Limits::default()).expect("execute")
}

// @@TEST assembled_program_roundtrips_through_disassembly
#[test]
fn assembled_program_roundtrips_through_disassembly() {
    let source = "ldi r0, 0.25\nldi r1, 2.0\nmul r2, r0, r1\nstout 0, r2\nend\n";
    let program = assemble(Stage::Vertex, source).expect("assemble");
    let listing = disassemble(&program);
    assert!(listing.contains("ldi r0, 0.25"), "{listing}");
    assert!(listing.contains("stout 0, r2"), "{listing}");
    let rebuilt = assemble(Stage::Vertex, &listing).expect("disassembly assembles");
    assert_eq!(program.instructions.len(), rebuilt.instructions.len());
}

// @@TEST executor_follows_conditional_branches
#[test]
fn executor_follows_conditional_branches() {
    let execution = run(
        "ldi r0, 1.0\n\
         jz r0, skip\n\
         ldi r1, 5.0\n\
         jmp done\n\
         skip:\n\
         ldi r1, 7.0\n\
         done:\n\
         stout 0, r1\n\
         end\n",
    );
    let out = execution.output(0).expect("output");
    assert_eq!(out, Vec4::splat(5.0));
}

// @@TEST executor_supports_call_and_ret
#[test]
fn executor_supports_call_and_ret() {
    let execution = run(
        "call make\n\
         stout 0, r0\n\
         end\n\
         make:\n\
         ldi r0, 3.5\n\
         add r0, r0, r0\n\
         ret\n",
    );
    assert_eq!(execution.output(0), Some(Vec4::splat(7.0)));
}

// @@TEST executor_enforces_the_step_limit
#[test]
fn executor_enforces_the_step_limit() {
    let program = assemble(Stage::Vertex, "loop:\njmp loop\nend\n").expect("assemble");
    let error = execute(
        &program,
        &Inputs::new(&[], &[]),
        Limits {
            max_steps: 50,
            max_call_depth: 4,
        },
    )
    .unwrap_err();
    assert!(matches!(error, photon_gpu::ExecError::StepLimit(50)), "{error:?}");
}

// @@TEST missing_input_slot_is_a_typed_error
#[test]
fn missing_input_slot_is_a_typed_error() {
    let program = assemble(Stage::Vertex, "ldin r0, 5\nend\n").expect("assemble");
    let error = execute(&program, &Inputs::new(&[], &[]), Limits::default()).unwrap_err();
    assert!(matches!(error, photon_gpu::ExecError::MissingInput(5)), "{error:?}");
}

// @@TEST write_masks_and_swizzles_are_independent
#[test]
fn write_masks_and_swizzles_are_independent() {
    let execution = run(
        "ldi r0, 2.0\n\
         mov r1.xy, r0\n\
         ldi r2, 1.0\n\
         sub r1.xy, r1, r2\n\
         stout 0, r1\n\
         end\n",
    );
    assert_eq!(execution.output(0), Some(Vec4::new(1.0, 1.0, 0.0, 0.0)));
}

// @@TEST texture_instructions_call_the_bound_source
#[test]
fn texture_instructions_call_the_bound_source() {
    struct Echo;
    impl TextureSource for Echo {
        fn sample(&self, sampler: u16, u: f32, v: f32, lod: Option<f32>) -> [f32; 4] {
            assert_eq!(sampler, 0);
            assert_eq!(lod, None);
            [u, v, 0.5, 1.0]
        }
    }
    let program = assemble(Stage::Vertex, "ldin r0, 0\ntex r1, r0, t0\nstout 0, r1\nend\n")
        .expect("assemble");
    let values = [Vec4::new(0.25, 0.75, 0.0, 0.0)];
    let execution = execute(
        &program,
        &Inputs {
            values: &values,
            uniforms: &[],
            textures: &Echo,
        },
        Limits::default(),
    )
    .expect("execute");
    assert_eq!(execution.output(0), Some(Vec4::new(0.25, 0.75, 0.5, 1.0)));
    assert_eq!(execution.texture_samples, 1);
}

// @@TEST deterministic_math_matches_std_within_tolerance
#[test]
fn deterministic_math_matches_std_within_tolerance() {
    for value in [-2.5f32, -0.5, 0.0, 0.25, 1.0, 3.0] {
        assert!((mathfn::sin(value) - value.sin()).abs() < 2e-4, "sin {value}");
        assert!((mathfn::cos(value) - value.cos()).abs() < 2e-4, "cos {value}");
        assert!((mathfn::exp2(value) - value.exp2()).abs() < 2e-4, "exp2 {value}");
    }
    assert!((mathfn::log2(8.0) - 3.0).abs() < 1e-3);
    assert!((mathfn::pow(2.0, 5.0) - 32.0).abs() < 1e-2);
    assert_eq!(mathfn::sin(0.0), 0.0);
    assert_eq!(mathfn::cos(0.0), 1.0);
}
