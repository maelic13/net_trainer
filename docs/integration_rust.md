# Using `.mnn` networks from Rust engines (Rarog, Whitespine)

Same contract as C++ (`docs/mnn_format.md`); the reference implementation and
test vectors are `net_trainer.nnue.inference` / `verify`. Bring-up order:
loader → full-recompute eval validated on a FEN suite → incremental
accumulators → SIMD (optional).

## Loader skeleton

```rust
pub struct MnnNet {
    pub h: usize,
    pub qa: i32, pub qb: i32, pub scale: i32,
    pub ft_w: Vec<i16>,   // [768 * h], feature-major
    pub ft_b: Vec<i16>,   // [h]
    pub out_w: Vec<i16>,  // [2h]
    pub out_b: i32,
}

impl MnnNet {
    pub fn load(bytes: &[u8]) -> Result<Self, &'static str> {
        if &bytes[..4] != b"MNN1" { return Err("bad magic"); }
        let (arch, act) = (bytes[4], bytes[5]);
        if arch != 1 || act != 1 { return Err("unsupported arch"); }
        let h = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        // qa @8, qb @10, scale @12 (u16 LE); weights follow at offset 14
        // ft_w: 768*h i16, ft_b: h i16, out_w: 2h i16, out_b: i32
        todo!()
    }
}
```

Embed with `include_bytes!("../nets/net.mnn")` — no runtime file dependency.

## Feature index

```rust
// perspective/piece color: 0 = white, 1 = black; sq: 0 = a1 .. 63 = h8
// pt: pawn = 0 .. king = 5
fn feature(perspective: usize, color: usize, pt: usize, sq: usize) -> usize {
    let rel_color = (color != perspective) as usize;
    let rel_sq = if perspective == 0 { sq } else { sq ^ 56 };
    rel_color * 384 + pt * 64 + rel_sq
}
```

## Accumulators + evaluation

Maintain `[[i16; H]; 2]` accumulators updated on make/unmake (add/sub the
`ft_w` row of every placed/removed piece, in **both** perspectives — the rows
differ due to the vertical flip). Evaluation:

```rust
pub fn evaluate(net: &MnnNet, acc_us: &[i16], acc_them: &[i16]) -> i32 {
    let mut s: i64 = 0;
    for i in 0..net.h {
        let a = (acc_us[i] as i32).clamp(0, net.qa) as i64;
        s += a * a * net.out_w[i] as i64;
    }
    for i in 0..net.h {
        let a = (acc_them[i] as i32).clamp(0, net.qa) as i64;
        s += a * a * net.out_w[net.h + i] as i64;
    }
    // Contract: FLOORED division (Python // semantics); use div_euclid,
    // plain '/' truncates and is wrong for negative evals.
    ((s.div_euclid(net.qa as i64) + net.out_b as i64) * net.scale as i64)
        .div_euclid(net.qa as i64 * net.qb as i64) as i32
}
```

Output is **centipawns, side-to-move POV** — drop-in for a classical eval in
negamax. Expect exact integer equality with the Python reference on any FEN;
diff against it before trusting the port. SIMD (`std::simd` or intrinsics)
only after the scalar version is verified.
