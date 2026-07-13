# Using `.mnn` networks from C++ engines (Basilisk)

The engine owns its optimized implementation; this doc + `docs/mnn_format.md`
are the contract, and `net_trainer.nnue.verify` FEN/eval pairs are the test
vectors. Recommended bring-up order: loader → full-recompute eval (validate
against the reference on a FEN suite) → incremental accumulators → SIMD.

## Loader skeleton

```cpp
struct MnnNet {
    static constexpr int FEATS = 768;
    int h;                       // hidden size
    int qa, qb, scale;
    std::vector<int16_t> ft_w;   // [FEATS][h] feature-major
    std::vector<int16_t> ft_b;   // [h]
    std::vector<int16_t> out_w;  // [2h]
    int32_t out_b;

    static MnnNet load(const uint8_t* p, size_t n);  // check "MNN1", arch=1, act=1
};
```

Embed the file with an `INCBIN`-style approach (or `std::embed` when
available) so releases have no runtime file dependency.

## Feature index (must match the reference exactly)

```cpp
// perspective: WHITE=0, BLACK=1; sq: 0=a1..63=h8; pt: PAWN=0..KING=5
inline int feature(int perspective, int piece_color, int pt, int sq) {
    int rel_color = (piece_color != perspective);
    int rel_sq    = perspective == WHITE ? sq : sq ^ 56;
    return rel_color * 384 + pt * 64 + rel_sq;
}
```

## Incremental accumulators

Keep `std::array<int16_t, H> acc[2]` (one per perspective) in the search
stack or updated on make/unmake:

- init: `acc[p] = ft_b`, then add `ft_w[feature(p, …)]` for every piece;
- quiet move: subtract the from-square row, add the to-square row — in both
  perspectives (the rows differ because of the vertical flip);
- capture adds a subtraction of the captured piece's row; promotions swap the
  piece type; castling moves two pieces; unmake reverses.

## Evaluation

```cpp
int evaluate(const MnnNet& net, const int16_t* acc_us, const int16_t* acc_them) {
    int64_t s = 0;
    for (int i = 0; i < net.h; ++i) {
        int a = std::clamp<int>(acc_us[i], 0, net.qa);
        s += int64_t(a) * a * net.out_w[i];
    }
    for (int i = 0; i < net.h; ++i) {
        int a = std::clamp<int>(acc_them[i], 0, net.qa);
        s += int64_t(a) * a * net.out_w[net.h + i];
    }
    // Contract: FLOORED division (Python // semantics) — plain '/' is wrong
    // for negative evals.
    auto fdiv = [](int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
    return int(fdiv((fdiv(s, net.qa) + net.out_b) * net.scale,
                    int64_t(net.qa) * net.qb));
}
```

SIMD later: AVX2 `_mm256_min_epi16/_mm256_max_epi16` clamp +
`_mm256_madd_epi16` for the squared-clamp dot product — but ship the scalar
version first and diff it against `net_trainer.nnue.inference` on a large FEN
suite (exact integer equality is expected, not approximate).

## Basilisk specifics

- Keep `Evaluator::evaluate(const Board&)` as the boundary; the net becomes
  its implementation behind a compile flag during bring-up (HCE stays as the
  fallback until the SPRT verdict).
- The stm-relative output matches the HCE convention — no search changes.
- Add a debug full-recompute cross-check (like the Texel `--verify` pattern)
  asserting incremental == recomputed accumulators.
