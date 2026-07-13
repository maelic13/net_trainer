//! Reference NNUE implementation in Rust for the format in docs/nnue_format.md.
//! Dependency-free, scalar (deliberately: get this conformant in your engine
//! first, vectorise after). Hidden size is read from the file at runtime;
//! engines that embed one net typically fix H at compile time and
//! `include_bytes!` the file instead (see bullet's examples/simple.rs).
// `sub` is unused by the conformance check but is half of the incremental
// make/unmake update every engine needs.
#![allow(dead_code)]

pub const NUM_FEATURES: usize = 768;
pub const OUTPUT_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Color {
    White,
    Black,
}

/// Piece types, matching the spec: PAWN=0 .. KING=5.
#[derive(Clone, Copy)]
pub enum PieceType {
    Pawn = 0,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

/// Feature index of one piece from one perspective. Square 0 = a1 .. 63 = h8.
pub fn feature_index(perspective: Color, piece_color: Color, piece: PieceType, square: usize) -> usize {
    let rel_color = usize::from(piece_color != perspective);
    let rel_sq = if perspective == Color::White { square } else { square ^ 56 };
    rel_color * 384 + piece as usize * 64 + rel_sq
}

/// Output bucket from the total piece count (kings included): 2..32 -> 0..7.
pub fn output_bucket(piece_count: usize) -> usize {
    (piece_count - 2) / 4
}

pub struct Network {
    pub hidden: usize,
    pub l0w: Vec<i16>, // NUM_FEATURES * hidden, feature-major columns
    pub l0b: Vec<i16>, // hidden
    pub l1w: Vec<i16>, // OUTPUT_BUCKETS * 2 * hidden, bucket-major
    pub l1b: Vec<i16>, // OUTPUT_BUCKETS
}

impl Network {
    pub fn load(path: &str) -> std::io::Result<Network> {
        let bytes = std::fs::read(path)?;

        // payload = 2 * (785*H + 8) bytes, then padding to a 64-byte multiple
        let hidden = (bytes.len() / 2 - 8) / 785;
        let payload = 2 * (785 * hidden + 8);
        assert!(
            hidden > 0 && payload <= bytes.len() && bytes.len() < payload + 64,
            "file size does not match a (768->H)x2->1x8 net"
        );

        let mut ints = bytes[..payload]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]));
        let mut take = |n: usize| ints.by_ref().take(n).collect::<Vec<i16>>();

        Ok(Network {
            hidden,
            l0w: take(NUM_FEATURES * hidden),
            l0b: take(hidden),
            l1w: take(OUTPUT_BUCKETS * 2 * hidden),
            l1b: take(OUTPUT_BUCKETS),
        })
    }
}

/// One perspective's accumulator. In an engine, keep two (White and Black
/// perspective) in the search stack and update them on make/unmake.
#[derive(Clone)]
pub struct Accumulator {
    pub v: Vec<i16>,
}

impl Accumulator {
    pub fn new(net: &Network) -> Accumulator {
        Accumulator { v: net.l0b.clone() }
    }

    pub fn add(&mut self, net: &Network, feature: usize) {
        let col = &net.l0w[feature * net.hidden..(feature + 1) * net.hidden];
        for (a, w) in self.v.iter_mut().zip(col) {
            *a = a.wrapping_add(*w);
        }
    }

    pub fn sub(&mut self, net: &Network, feature: usize) {
        let col = &net.l0w[feature * net.hidden..(feature + 1) * net.hidden];
        for (a, w) in self.v.iter_mut().zip(col) {
            *a = a.wrapping_sub(*w);
        }
    }
}

fn screlu(x: i16) -> i64 {
    let y = i64::from(x).clamp(0, i64::from(QA));
    y * y
}

/// Centipawns from the side to move's POV. `us` = accumulator of the side to
/// move; `piece_count` = all pieces on the board, kings included. Rust
/// integer division truncates toward zero, as the spec requires. i64
/// accumulation is unconditionally safe (i32 works for real nets and is
/// what SIMD versions use — verify against the conformance vectors).
pub fn evaluate(net: &Network, us: &Accumulator, them: &Accumulator, piece_count: usize) -> i32 {
    let bucket = output_bucket(piece_count);
    let w = &net.l1w[bucket * 2 * net.hidden..(bucket + 1) * 2 * net.hidden];
    let mut s: i64 = 0;
    for i in 0..net.hidden {
        s += screlu(us.v[i]) * i64::from(w[i]);
        s += screlu(them.v[i]) * i64::from(w[net.hidden + i]);
    }
    ((s / i64::from(QA) + i64::from(net.l1b[bucket])) * i64::from(SCALE)
        / (i64::from(QA) * i64::from(QB))) as i32
}
