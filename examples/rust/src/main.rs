//! Conformance check: load a net, evaluate every position in a vectors file,
//! require integer-exact agreement (docs/engine_integration.md).
//!
//! Each position is evaluated twice:
//!   1. from scratch  — accumulators rebuilt from the FEN
//!   2. incrementally — accumulators carried over from the previous test
//!      position by add()/sub() of the differing features, exactly like an
//!      engine updates on make/unmake
//! Both must produce the expected eval. This proves add and sub are exact
//! inverses and that the incremental path an engine relies on is sound.
//!
//!   cargo run --release -- <net.bin> <test_vectors.json>

mod nnue;

use nnue::{feature_index, Accumulator, Color, Network, PieceType};

#[derive(Default, Clone)]
struct Position {
    white_features: Vec<usize>, // WHITE-perspective feature indices, sorted
    black_features: Vec<usize>, // BLACK-perspective feature indices, sorted
    white_to_move: bool,
    piece_count: usize,
}

/// Feature sets from the piece-placement and side-to-move fields of a FEN.
/// This doubles as the reference for wiring `feature_index` to a real board:
/// every piece feeds BOTH perspectives, with a different index in each.
fn parse_fen(fen: &str) -> Position {
    let mut pos = Position::default();

    let mut fields = fen.split_whitespace();
    let placement = fields.next().expect("bad FEN");
    let stm = fields.next().expect("bad FEN");

    let (mut rank, mut file) = (7usize, 0usize);
    for c in placement.chars() {
        match c {
            '/' => {
                rank -= 1;
                file = 0;
            }
            '1'..='8' => file += c as usize - '0' as usize,
            _ => {
                let color = if c.is_lowercase() { Color::Black } else { Color::White };
                let piece = match c.to_ascii_lowercase() {
                    'p' => PieceType::Pawn,
                    'n' => PieceType::Knight,
                    'b' => PieceType::Bishop,
                    'r' => PieceType::Rook,
                    'q' => PieceType::Queen,
                    'k' => PieceType::King,
                    _ => panic!("bad FEN piece: {c}"),
                };
                let square = rank * 8 + file;
                pos.white_features.push(feature_index(Color::White, color, piece, square));
                pos.black_features.push(feature_index(Color::Black, color, piece, square));
                file += 1;
                pos.piece_count += 1;
            }
        }
    }
    pos.white_features.sort_unstable();
    pos.black_features.sort_unstable();
    pos.white_to_move = stm == "w";
    pos
}

fn eval(net: &Network, pos: &Position, white_acc: &Accumulator, black_acc: &Accumulator) -> i32 {
    let (us, them) =
        if pos.white_to_move { (white_acc, black_acc) } else { (black_acc, white_acc) };
    nnue::evaluate(net, us, them, pos.piece_count)
}

/// Apply the difference between two sorted feature lists to an accumulator:
/// sub what disappeared, add what appeared — an engine's make/unmake in bulk.
fn apply_diff(net: &Network, acc: &mut Accumulator, from: &[usize], to: &[usize]) {
    for &f in from.iter().filter(|f| to.binary_search(f).is_err()) {
        acc.sub(net, f);
    }
    for &f in to.iter().filter(|f| from.binary_search(f).is_err()) {
        acc.add(net, f);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, net_path, vectors_path] = &args[..] else {
        eprintln!("usage: conformance <net.bin> <test_vectors.json>");
        std::process::exit(2);
    };

    let net = Network::load(net_path).expect("failed to load network");
    let json = std::fs::read_to_string(vectors_path).expect("failed to read vectors");

    // running accumulators for the incremental path
    let mut inc_white = Accumulator::new(&net);
    let mut inc_black = Accumulator::new(&net);
    let mut prev = Position::default(); // empty board

    // Minimal extraction of "fen": "..." / "eval_stm_cp": N pairs, in order.
    let (mut checked, mut failed) = (0, 0);
    let mut rest = json.as_str();
    while let Some(fk) = rest.find("\"fen\"") {
        let after = &rest[fk..];
        let q0 = after.find(": \"").expect("bad vectors json") + 3;
        let q1 = q0 + after[q0..].find('"').expect("bad vectors json");
        let fen = &after[q0..q1];

        let ek = after.find("\"eval_stm_cp\"").expect("bad vectors json");
        let v0 = ek + after[ek..].find(':').expect("bad vectors json") + 1;
        let num: String = after[v0..]
            .chars()
            .skip_while(|c| c.is_whitespace())
            .take_while(|c| *c == '-' || c.is_ascii_digit())
            .collect();
        let expected: i32 = num.parse().expect("bad vectors json");

        let pos = parse_fen(fen);
        checked += 1;

        // 1. from scratch
        let mut white_acc = Accumulator::new(&net);
        let mut black_acc = Accumulator::new(&net);
        for &f in &pos.white_features {
            white_acc.add(&net, f);
        }
        for &f in &pos.black_features {
            black_acc.add(&net, f);
        }
        let got = eval(&net, &pos, &white_acc, &black_acc);
        if got != expected {
            failed += 1;
            println!("MISMATCH (scratch) {fen}: expected {expected}, got {got}");
        }

        // 2. incrementally, from the previous test position
        apply_diff(&net, &mut inc_white, &prev.white_features, &pos.white_features);
        apply_diff(&net, &mut inc_black, &prev.black_features, &pos.black_features);
        let got_inc = eval(&net, &pos, &inc_white, &inc_black);
        if got_inc != expected {
            failed += 1;
            println!("MISMATCH (incremental) {fen}: expected {expected}, got {got_inc}");
        }

        prev = pos;
        rest = &after[v0..];
    }

    if failed > 0 || checked == 0 {
        println!("FAILED: {failed} mismatches over {checked} vectors (hidden={})", net.hidden);
        std::process::exit(1);
    }
    println!("OK: all {checked} vectors match, scratch and incremental (hidden={})", net.hidden);
}
