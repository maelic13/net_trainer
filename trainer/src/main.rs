//! NNUE trainer for the `.bin` network contract (see docs/nnue_format.md).
//!
//! Three subcommands cover the packed-data half of the pipeline:
//!
//!   convert  <in.txt> <out.bf>   text ("FEN | cp white-POV | result white-POV")
//!                                -> 32-byte bulletformat records
//!   shuffle  <in.bf> <out.bf>    Fisher-Yates over the 32-byte records (in RAM;
//!                                for files larger than RAM use bullet-utils)
//!   train    <data.bf> [flags]   (768 -> H)x2 -> 1x8 output buckets,
//!                                SCReLU, quantised i16, QA=255 QB=64
//!                                SCALE=400 (docs/architecture.md)
//!
//! The network file engines consume is `<out>/<id>-<n>/quantised.bin`.

use std::io::{BufRead, BufWriter, Write};

use bullet::{
    game::{
        formats::bulletformat::{BulletFormat, ChessBoard},
        inputs::Chess768,
        outputs::MaterialCount,
    },
    nn::optimiser::AdamW,
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{loader::DirectSequentialDataLoader, ValueTrainerBuilder},
};

const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;
const OUTPUT_BUCKETS: usize = 8;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("convert") => convert(&args[1..]),
        Some("shuffle") => shuffle(&args[1..]),
        Some("train") => train(&args[1..]),
        _ => {
            eprintln!("usage: net-trainer <convert|shuffle|train> ...");
            eprintln!("  convert <in.txt> <out.bf>");
            eprintln!("  shuffle <in.bf> <out.bf> [--seed N]");
            eprintln!("  train   <data.bf> [--hidden 1024] [--id net] [--out checkpoints]");
            eprintln!("          [--superbatches 160] [--wdl 0.3] [--lr 0.001]");
            eprintln!("          [--lr-final <lr * 0.3^5>] [--save-rate 10]");
            eprintln!("          [--batch-size 16384] [--batches-per-superbatch 6104]");
            eprintln!("          [--threads 4] [--test-fens]");
            std::process::exit(1);
        }
    }
}

fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Text -> bulletformat. One position per line: `<FEN> | <score> | <result>`
/// with score in centipawns and result in {1.0, 0.5, 0.0}, both white-POV
/// (exactly what tools/extract_nnue.py emits). Malformed lines are reported
/// and skipped.
fn convert(args: &[String]) {
    let [inp, out] = args else {
        eprintln!("usage: net-trainer convert <in.txt> <out.bf>");
        std::process::exit(1);
    };

    let file = std::io::BufReader::new(std::fs::File::open(inp).expect("cannot open input"));
    let mut output = BufWriter::new(std::fs::File::create(out).expect("cannot create output"));

    let mut data = Vec::with_capacity(16384);
    let (mut kept, mut skipped) = (0u64, 0u64);
    let mut results = [0u64; 3];

    for line in file.lines() {
        match line.expect("read error").parse::<ChessBoard>() {
            Ok(pos) => {
                results[pos.result_idx()] += 1;
                kept += 1;
                data.push(pos);
                if data.len() == 16384 {
                    BulletFormat::write_to_bin(&mut output, &data).expect("write failed");
                    data.clear();
                }
            }
            Err(msg) => {
                skipped += 1;
                if skipped <= 10 {
                    eprintln!("skipping line: {msg}");
                }
            }
        }
    }
    BulletFormat::write_to_bin(&mut output, &data).expect("write failed");
    output.flush().expect("flush failed");

    println!("{kept} positions written ({skipped} skipped)");
    println!("white wins {} / draws {} / black wins {}", results[2], results[1], results[0]);
}

/// In-RAM Fisher-Yates shuffle of the 32-byte records. Deterministic for a
/// given --seed. Loads the whole file; for datasets larger than RAM use
/// bullet-utils' chunked shuffle instead.
fn shuffle(args: &[String]) {
    let (Some(inp), Some(out)) = (args.first(), args.get(1)) else {
        eprintln!("usage: net-trainer shuffle <in.bf> <out.bf> [--seed N]");
        std::process::exit(1);
    };
    let seed: u64 = flag(args, "--seed", 42);

    const REC: usize = std::mem::size_of::<ChessBoard>(); // 32
    let mut data = std::fs::read(inp).expect("cannot read input");
    assert_eq!(data.len() % REC, 0, "input is not a whole number of records");
    let n = data.len() / REC;

    // splitmix64
    let mut state = seed;
    let mut rand = move || {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };

    for i in (1..n).rev() {
        let j = (rand() % (i as u64 + 1)) as usize;
        for k in 0..REC {
            data.swap(REC * i + k, REC * j + k);
        }
    }

    std::fs::write(out, &data).expect("cannot write output");
    println!("{n} positions shuffled (seed {seed})");
}

fn train(args: &[String]) {
    let Some(data_path) = args.first().filter(|a| !a.starts_with("--")) else {
        eprintln!("usage: net-trainer train <data.bf> [flags]  (see `net-trainer` for flags)");
        std::process::exit(1);
    };

    let hidden: usize = flag(args, "--hidden", 1024);
    let id: String = flag(args, "--id", "net".to_string());
    let out_dir: String = flag(args, "--out", "checkpoints".to_string());
    let superbatches: usize = flag(args, "--superbatches", 160);
    let wdl_weight: f32 = flag(args, "--wdl", 0.3);
    let lr_initial: f32 = flag(args, "--lr", 0.001);
    let lr_final: f32 = flag(args, "--lr-final", lr_initial * 0.3f32.powi(5));
    let save_rate: usize = flag(args, "--save-rate", 10);
    let batch_size: usize = flag(args, "--batch-size", 16_384);
    let batches_per_superbatch: usize = flag(args, "--batches-per-superbatch", 6104);
    let threads: usize = flag(args, "--threads", 4);

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        // This save format IS the engine-side contract (docs/nnue_format.md):
        // l0w col-major i16*QA, l0b i16*QA, l1w i16*QB transposed to
        // bucket-major for fast inference, l1b i16*QA*QB (one per bucket).
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        // target = wdl * result + (1 - wdl) * sigmoid(score / SCALE)
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", 768, hidden);
            let l1 = builder.new_affine("l1", 2 * hidden, OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    let schedule = TrainingSchedule {
        net_id: id,
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_weight },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: lr_initial,
            final_lr: lr_final,
            final_superbatch: superbatches,
        },
        save_rate,
    };

    let settings = LocalSettings { threads, test_set: None, output_directory: &out_dir, batch_queue_size: 64 };
    let data_loader = DirectSequentialDataLoader::new(&[data_path.as_str()]);

    trainer.run(&schedule, &settings, &data_loader);

    // Quick sanity evals (float model, pre-quantisation), stm-POV centipawns.
    if args.iter().any(|a| a == "--test-fens") {
        for (label, fen) in [
            ("startpos          ", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            ("white up a queen  ", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            ("black up a rook   ", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1"),
        ] {
            println!("eval {label} = {:.0} cp", trainer.eval(fen) * SCALE as f32);
        }
    }
}
