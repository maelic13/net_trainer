# Using a net in your engine

What an engine has to implement to consume nets in this repo's format
(`docs/nnue_format.md` is the authoritative spec; this is the practical
guide). Complete, dependency-free reference implementations live in
`examples/cpp/` and `examples/rust/` — copying one of those and adapting it
to your board representation is the intended workflow.

## The three pieces

**1. Loader.** Read the four tensors in file order (`l0w`, `l0b`, `l1w`,
`l1b`, little-endian i16), ignore the trailing 64-byte-alignment padding.
Engines typically embed the net in the binary (`include_bytes!`, `#embed`,
linker resource) with `H` fixed at compile time; loading from a file path
works too and is what the examples do.

**2. Accumulator pair.** Keep two `int16[H]` accumulators per position —
one per perspective (conventionally indexed by WHITE/BLACK, not us/them, so
they don't swap on every move). Initialise each to `l0b`, then add the
`l0w` column of every active feature for that perspective.

- On **make move**: for each piece removed from a square, subtract its
  feature column from both accumulators (each perspective has its own
  feature index for the same piece!); for each piece placed, add. A quiet
  move is 1 sub + 1 add per accumulator; captures and castling touch more.
- On **unmake**: reverse, or copy-restore from the search stack (most
  engines copy the accumulator into the stack frame — 2·H·2 bytes — and
  restore on unmake; simplest and usually fast enough).
- There are **no king buckets** in this architecture: king moves update
  incrementally like any other move, no full refresh is ever required.
  (A full rebuild is still needed when loading an arbitrary position.)

**3. Evaluation.** Pick the output bucket from the total piece count
(`(popcount(occupancy) - 2) / 4`, kings included), then SCReLU + dot product
with that bucket's `2*H` weights + requantisation, exactly as specified.
`us` = accumulator of the side to move. Truncating integer division, in the
exact order written — do not refactor the math. The bucket affects only the
output layer; accumulators are bucket-independent.

A scalar version is ~15 lines (see examples). For compiled engines the loop
vectorises trivially (AVX2: 16 i16 lanes; `_mm256_madd_epi16` after the
clamp; NEON equivalent) — get the scalar version conformant first, then
verify the SIMD version against the same vectors.

## Verifying your port (do this before trusting a single game)

1. Load `models/test/test_h32.bin`.
2. For every entry in `models/test/test_vectors.json`: set up the FEN,
   build accumulators from scratch, evaluate. The suite spans all 8 output
   buckets and both sides to move.
3. Every eval must equal `eval_stm_cp` **exactly**. One centipawn off = bug.
4. Verify the incremental path: reach each position by add()/sub() feature
   diffs instead of rebuilding, and require the same evals (the example
   runners do exactly this alongside the from-scratch check).
5. In the engine itself, keep a perft-style debug assert for a while:
   after every make/unmake, compare the incrementally-updated accumulators
   against rebuilt-from-scratch ones on random legal move sequences.

Both examples implement steps 1–4 as their `main()`:

```
# C++ (any C++17 compiler)
g++ -O2 -std=c++17 examples/cpp/conformance.cpp -o conformance
./conformance models/test/test_h32.bin models/test/test_vectors.json

# Rust
cargo run --release --manifest-path examples/rust/Cargo.toml -- \
    models/test/test_h32.bin models/test/test_vectors.json
```

## Common bugs (all caught by the vectors)

- Floored division where truncation is required (negative evals shift by 1).
- Missing `^ 56` square flip for the BLACK perspective, or flipping ranks
  with `63 - sq` (that also mirrors files — wrong).
- Swapped us/them halves of a bucket's `l1w` weights, or using the same
  accumulator twice.
- Wrong output bucket: forgetting the kings in the piece count, floored vs
  truncated division (piece_count ≥ 2, so same here — but be exact), or
  reading `l1w` as if it were bucket-interleaved rather than bucket-major.
- Clamping before adding the bias, or squaring before clamping.
- Reading `l0w` as row-major `H × 768` instead of feature-major columns.
- Evaluating from White's POV instead of the side to move's.
