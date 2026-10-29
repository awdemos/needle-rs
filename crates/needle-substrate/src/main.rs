//! `needle-substrate` CLI: compile the substrate weights, attach them to a
//! `.cact` archive, run exact calculations through them, and self-test.

use clap::{Parser, Subcommand};
use needle_format::read_archive;
use needle_substrate::{attach_blob, AluOp, Driver, SubstrateWeights};

#[derive(Parser)]
#[command(name = "needle-substrate", about = "Exact compute substrate for Needle 3")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compile the substrate weights to a blob
    Compile {
        #[arg(long)]
        out: String,
    },
    /// Attach a substrate blob to a .cact archive
    Attach {
        #[arg(long)]
        model: String,
        #[arg(long)]
        substrate: String,
        #[arg(long)]
        out: String,
    },
    /// Run one exact calculation (weights loaded from the archive)
    Calc {
        #[arg(long)]
        model: String,
        #[arg(long, value_parser = parse_op)]
        op: AluOp,
        #[arg(long)]
        a: u64,
        #[arg(long)]
        b: u64,
    },
    /// Property self-test against the u64 reference
    Demo {
        #[arg(long, default_value = "20000")]
        iters: usize,
        #[arg(long)]
        seed: Option<u64>,
    },
}

fn parse_op(s: &str) -> Result<AluOp, String> {
    match s {
        "add" | "+" => Ok(AluOp::Add),
        "sub" | "-" => Ok(AluOp::Sub),
        "mul" | "*" => Ok(AluOp::Mul),
        "div" | "/" => Ok(AluOp::Div),
        other => Err(format!("unknown op {other:?} (add|sub|mul|div)")),
    }
}

/// Small deterministic PRNG (SplitMix64) so `demo` failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn interesting(r: &mut Rng) -> u64 {
    match r.next() % 8 {
        0 => r.next() & 0xFF,
        1 => r.next() & 0xFFFF,
        2 => r.next() & 0xFFFF_FFFF,
        3 => u64::MAX - (r.next() % 4096),
        4 => 1u64 << (r.next() % 64),
        5 => r.next() % 2048,
        6 => r.next() % (1 << 40),
        _ => r.next(),
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Compile { out } => {
            let sw = SubstrateWeights::compile();
            let blob = sw.to_blob();
            std::fs::write(&out, &blob).unwrap();
            println!(
                "compiled {} tensors, {} params, {} bytes -> {out}",
                sw.tensor_names().count(),
                sw.num_params(),
                blob.len()
            );
        }
        Cmd::Attach { model, substrate, out } => {
            let blob = std::fs::read(&substrate).unwrap();
            attach_blob(std::path::Path::new(&model), &blob, std::path::Path::new(&out))
                .unwrap();
            let before = std::fs::metadata(&model).unwrap().len();
            let after = std::fs::metadata(&out).unwrap().len();
            println!("attached {} bytes: {model} ({before} B) -> {out} ({after} B)", blob.len());
        }
        Cmd::Calc { model, op, a, b } => {
            let ar = read_archive(std::path::Path::new(&model)).unwrap();
            let sw = SubstrateWeights::from_archive(&ar)
                .unwrap_or_else(|| panic!("no substrate attached to {model}"));
            let mut d = Driver::new(sw);
            match d.execute(op, a, b) {
                Ok(r) => println!(
                    "{a} {op:?} {b} = {} (remainder {}, overflow {}, {} trace steps)",
                    r.result, r.remainder, r.overflow, r.trace_steps
                ),
                Err(e) => println!("error: {e}"),
            }
        }
        Cmd::Demo { iters, seed } => {
            let mut r = Rng(seed.unwrap_or(0x5EED_5EED_5EED_5EED));
            let mut d = Driver::new(SubstrateWeights::compile());
            let mut fails = 0usize;
            let mut total_steps = 0usize;
            for i in 0..iters {
                let (a, b) = (interesting(&mut r), interesting(&mut r));
                for op in [AluOp::Add, AluOp::Sub, AluOp::Mul, AluOp::Div] {
                    if op == AluOp::Div && b == 0 {
                        continue;
                    }
                    let got = d.execute(op, a, b).unwrap();
                    total_steps += got.trace_steps;
                    let want = match op {
                        AluOp::Add => (a.wrapping_add(b), 0, (a as u128 + b as u128) > u64::MAX as u128),
                        AluOp::Sub => (a.wrapping_sub(b), (a < b) as u64, false),
                        AluOp::Mul => (
                            ((a as u128 * b as u128) & u64::MAX as u128) as u64,
                            ((a as u128 * b as u128) >> 64) as u64,
                            (a as u128 * b as u128) > u64::MAX as u128,
                        ),
                        AluOp::Div => (a / b, a % b, false),
                    };
                    if (got.result, got.remainder, got.overflow) != want {
                        fails += 1;
                        eprintln!("MISMATCH {op:?}: {a} {op:?} {b} -> got {:?}, want {want:?}", (got.result, got.remainder, got.overflow));
                        if fails > 5 {
                            eprintln!("too many failures, stopping at iter {i}");
                            std::process::exit(1);
                        }
                    }
                }
            }
            println!("{iters} iterations x 4 ops: {fails} mismatches, {total_steps} total trace steps");
            if fails > 0 {
                std::process::exit(1);
            }
        }
    }
}
