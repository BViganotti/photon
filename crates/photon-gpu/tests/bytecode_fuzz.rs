//! Decoder and executor robustness against malformed bytecode.

use std::panic::{catch_unwind, AssertUnwindSafe};

use photon_gpu::{asm::assemble, execute, Limits, Program, Stage};

fn sample() -> Program {
    assemble(
        Stage::Vertex,
        r#"
        ldi r0, 0.5
        mul r1.x, r0, r0
        end
        "#,
    )
    .expect("sample program")
}

fn mutated_words(case: usize) -> Vec<u32> {
    let base = sample().encode().expect("encode");
    let mut words = base.clone();
    match case % 5 {
        0 => {
            let len = case % base.len() + 1;
            words.truncate(len);
        }
        1 => {
            let index = case % words.len();
            words[index] ^= 0x8000_0000;
        }
        2 => {
            let index = case % words.len();
            words[index] = (words[index] & !0xFF) | ((case as u32 * 37 + 3) & 0xFF);
        }
        3 => {
            words = (0..=case % 8)
                .map(|index| (index as u32).wrapping_mul(0x9E37_79B9) ^ case as u32)
                .collect();
        }
        _ => {
            words.insert(case % (words.len() + 1), 0xFFFF_FFFF);
        }
    }
    words
}

#[test]
fn a_hundred_malformed_streams_never_panic() {
    let mut decoded = 0usize;
    let mut rejected = 0usize;
    for case in 0..100 {
        let words = mutated_words(case);
        let result = catch_unwind(AssertUnwindSafe(|| {
            Program::decode(Stage::Vertex, "fuzz", &words)
        }))
        .unwrap_or_else(|_| panic!("decoder panicked on case {case}"));
        match result {
            Err(_) => rejected += 1,
            Ok(program) => {
                decoded += 1;
                if program.validate().is_ok() {
                    let inputs = photon_gpu::Inputs::new(&[], &[]);
                    let execution = catch_unwind(AssertUnwindSafe(|| {
                        execute(&program, &inputs, Limits::default())
                    }))
                    .unwrap_or_else(|_| panic!("executor panicked on case {case}"));
                    let _ = execution;
                }
            }
        }
    }
    assert_eq!(decoded + rejected, 100);
    assert!(rejected > 50, "only {rejected} streams were rejected");
}
