# The `.mnn` network format (v1) — the cross-engine contract

One trained network file, consumed by every engine (Python, C++, Rust). An
engine that implements this document byte-for-byte and math-exactly will
produce identical evaluations to `net_trainer.nnue.inference.MnnNetwork`
(the reference implementation, verified against the float model by
`net_trainer.nnue.verify`).

## Architecture

`chess768 -> (H x 2, perspective) -> 1`, SCReLU activation. One shared
feature transformer; two accumulators (side to move / other side); a single
output neuron over their concatenation. The output is **centipawns from the
side-to-move's point of view**.

## Feature encoding (chess768)

For perspective `P` (WHITE or BLACK), each piece on the board activates one
feature:

```
rel_color = 0 if piece.color == P else 1        # own pieces first
rel_sq    = square       if P == WHITE
          = square XOR 56 if P == BLACK          # vertical flip
index     = rel_color * 384 + piece_type * 64 + rel_sq
```

- `piece_type`: PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4, KING=5
- `square`: 0 = a1, 1 = b1, …, 63 = h8
- accumulator "us"   uses `P = side to move`
- accumulator "them" uses `P = the other side`

## File layout (little-endian)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | `u8[4]` | magic | `"MNN1"` |
| 4 | `u8` | arch | 1 = chess768-perspective |
| 5 | `u8` | activation | 1 = SCReLU |
| 6 | `u16` | H | hidden size |
| 8 | `u16` | QA | 255 |
| 10 | `u16` | QB | 64 |
| 12 | `u16` | SCALE | 400 |
| 14 | `i16[768][H]` | `ft_w` | feature transformer, **feature-major** (row `f` = H weights of feature `f`) |
| … | `i16[H]` | `ft_b` | transformer bias (× QA) |
| … | `i16[2H]` | `out_w` | output weights: `[0,H)` = us-half, `[H,2H)` = them-half (× QB) |
| … | `i32` | `out_b` | output bias (× QA·QB) |

Quantization from the float model: `ft_w, ft_b` are float × QA rounded;
`out_w` float × QB; `out_b` float × QA·QB.

## Evaluation (integer math)

```
acc[p][h] = ft_b[h] + Σ ft_w[f][h]   for f in active_features(p)   # i32
a_us[h]   = clamp(acc[us][h],   0, QA)
a_th[h]   = clamp(acc[them][h], 0, QA)
s         = Σ_h a_us[h]^2 * out_w[h]  +  Σ_h a_th[h]^2 * out_w[H+h]   # i64 (or guarded i32)
cp_stm    = ((s fdiv QA) + out_b) * SCALE  fdiv  (QA * QB)
```

Notes:
- **`fdiv` is FLOORED integer division (round toward −∞)** — Python's `//`.
  C/C++/Rust `/` truncates toward zero and differs on negative values by 1;
  ports must floor (for a positive divisor `b`:
  `a >= 0 ? a/b : -((-a + b - 1)/b)`, or Rust `i64::div_euclid`). The
  conformance vectors include a negative-eval position precisely to catch
  this.
- `a^2 ≤ 65 025`; with `|out_w| ≤ 32 767` a single term fits i64 comfortably;
  engines using i32 SIMD accumulation should use the standard
  `(a * out_w) * a` ordering with intermediate clamping, or widen to i64.
- Incremental use (C++/Rust): maintain `acc[WHITE]`, `acc[BLACK]` updated on
  make/unmake (add/subtract `ft_w` rows of the moved/captured pieces); at
  eval time pick us/them by side to move. The vertical-flip symmetry means a
  physical piece maps to a *different* feature row in each accumulator.
- Full recompute (Python): just sum the rows; see
  `net_trainer/nnue/inference.py`.

## Version policy

Any change to layout, encoding, quantization constants, or math bumps the
magic (`MNN2`, …). Engines must reject magics they don't know.
