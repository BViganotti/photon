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

