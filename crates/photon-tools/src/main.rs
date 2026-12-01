//! Photon development CLI: fuzz, benchmark and golden-image tooling.

use std::path::PathBuf;
use std::process::ExitCode;

use photon_tools::{bench, fuzz, golden};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("help");
    match command {
        "fuzz" => run_fuzz(&args[1..]),
        "bench" => run_bench(&args[1..]),
        "goldens" => run_goldens(&args[1..]),
        "help" | "--help" | "-h" => {
            print_help();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("photon-tools: unknown command `{other}`");
            print_help();
            ExitCode::from(2)
        }
    }
}

fn print_help() {
    println!("photon-tools {}", env!("CARGO_PKG_VERSION"));
    println!("usage:");
    println!("  photon-tools fuzz [--cases N]");
    println!("  photon-tools bench [--json]");
    println!("  photon-tools goldens [--out DIR] [--check]");
    println!();
    println!("Release builds are recommended for bench and goldens.");
}

fn run_fuzz(args: &[String]) -> ExitCode {
    let cases = flag_value(args, "--cases")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(fuzz::CASES);
    if cases == 0 || cases > 100_000 {
        eprintln!("photon-tools: --cases must be within 1..=100000");
        return ExitCode::from(2);
    }
    let started = std::time::Instant::now();
    let (shaders, scenes) = fuzz::run(cases);
    for report in [&shaders, &scenes] {
        println!(
            "{:<20} {:>6}/{:<6} rejected cleanly  accepted={} panics={}  {:.1} ms",
            report.name,
            report.rejected,
            report.cases,
            report.accepted,
            report.panics,
            started.elapsed().as_secs_f64() * 1000.0
        );
        for sample in &report.samples {
            println!("  ! {sample}");
        }
    }
    if shaders.clean() && scenes.clean() {
        ExitCode::SUCCESS
    } else {
        eprintln!("photon-tools: malformed-input fuzzing found unclean failures");
        ExitCode::FAILURE
    }
}

fn run_bench(args: &[String]) -> ExitCode {
    let started = std::time::Instant::now();
    let report = bench::run();
    if has_flag(args, "--json") {
        println!("{}", report.to_json());
    } else {
        report.print_table();
        println!("total {:.2} s", started.elapsed().as_secs_f64());
        if cfg!(debug_assertions) {
            println!("note: debug build; use --release for representative numbers");
        }
    }
    ExitCode::SUCCESS
}

fn run_goldens(args: &[String]) -> ExitCode {
    let directory = flag_value(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/goldens"));
    let manifest = directory.join("manifest.txt");
    if has_flag(args, "--check") {
        match golden::verify(&manifest) {
            Ok(report) => {
                println!(
                    "verified {}/{} scenes from {}",
                    report.matched,
                    report.rows,
                    report.manifest.display()
                );
                for row in &report.mismatched {
                    println!(
                        "  ! scene {:02}: color {:016x} depth {:016x}",
                        row.index, row.color, row.depth
                    );
                }
                if report.mismatched.is_empty() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(error) => {
                eprintln!("photon-tools: {error}");
                ExitCode::FAILURE
            }
        }
    } else {
        match golden::generate(&directory) {
            Ok(report) => {
                println!(
                    "wrote {} scenes and {}",
                    report.rows,
                    report.manifest.display()
                );
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("photon-tools: {error}");
                ExitCode::FAILURE
            }
        }
    }
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|argument| argument == name)
}

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|argument| argument == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}
