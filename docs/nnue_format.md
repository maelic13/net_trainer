# NNUE network format — the contract

This document fully specifies the network files produced by this repo's
trainer (`trainer/`, built on [bullet](https://github.com/jw1912/bullet)).
Any engine, in any language, can use these nets by implementing exactly what
is written here. The file is bullet's `quantised.bin` checkpoint output for
the architecture below — nothing custom, nothing renamed.

An implementation is correct when it reproduces the conformance vectors
(`models/test/`) **integer-exactly**. See `docs/engine_integration.md` for
the workflow and `examples/` for complete C++ and Rust implementations.

## Architecture

```
chess768 ──▶ (H × 2, perspective) ──▶ 1 × 8 output buckets    activation: SCReLU
```

(The reasoning behind this shape — what was adopted from Stockfish, what was
deferred, and the upgrade path — is in `docs/architecture.md`.)

- `H` — hidden layer size. Not stored in the file; it is published with the
  net (and can be recovered from the file size, see below).
- Two perspectives share one set of feature weights: the same `768 × H`
  matrix feeds a "side to move" accumulator and a "not side to move"
  accumulator, which are concatenated for the output layer.
- The output layer has **8 heads ("output buckets")**; exactly one is used
  per evaluation, selected by the total piece count (see below). The
  accumulators are bucket-independent.
- Output: **centipawns from the side to move's point of view** — a drop-in
  replacement for a classical eval in negamax.

### Quantisation constants

| constant | value | meaning |
|---|---|---|
| `QA` | 255 | feature (l0) weight/bias scale |
| `QB` | 64 | output (l1) weight scale |
| `SCALE` | 400 | eval-to-centipawn scale |

## File layout

Little-endian `int16` throughout. One file, four tensors, in this order:

| tensor | count (i16) | quantised as | layout |
|---|---|---|---|
| `l0w` — feature weights | `768 * H` | `round(w * QA)` | column-major: for each feature index `f` in 0..768, `H` consecutive values (the column added to an accumulator when feature `f` is active) |
| `l0b` — feature bias | `H` | `round(b * QA)` | the accumulator's initial value |
| `l1w` — output weights | `8 * 2 * H` | `round(w * QB)` | **bucket-major**: for each bucket `b` in 0..8, `2*H` consecutive values — first `H` for the side-to-move accumulator, last `H` for the other |
| `l1b` — output bias | `8` | `round(b * QA * QB)` | one per bucket |

Payload size is exactly `2 * (785*H + 8)` bytes. The file is then padded to
the next multiple of 64 bytes with the ASCII text `bullet` repeated —
loaders must read the payload and ignore the tail. `H` can be recovered as
`H = (filesize/2 - 8) / 785` (integer division; validate that the implied
payload + <64 bytes of padding matches the file size).

### Output bucket selection

```
bucket = (piece_count - 2) / 4        # truncating division
```

where `piece_count` counts **all** pieces on the board, kings included
(2..32 → bucket 0..7). This matches bullet's `MaterialCount<8>`.

## Feature encoding (chess768)

For a perspective `P` (WHITE or BLACK), every piece on the board activates
exactly one feature index in `[0, 768)`:

```
rel_color = 0 if piece.color == P else 1      # "our" pieces first
piece_type: PAWN=0 KNIGHT=1 BISHOP=2 ROOK=3 QUEEN=4 KING=5
rel_sq    = square       if P == WHITE
            square ^ 56  if P == BLACK        # vertical flip
index     = rel_color * 384 + piece_type * 64 + rel_sq
```

Squares are 0 = a1 … 63 = h8 (a2 = 8, i.e. rank-major from White's view).
This is identical to bullet's `Chess768` input, and to
`net_trainer/nnue/features.py`.

Only **piece placement and the side to move** affect the evaluation —
castling rights, en passant, and move clocks play no part in it.

Each position needs the active-feature sets of **both** perspectives:
`us` = features with `P` = side to move, `them` = features with the other
`P`. Note the two sets describe the same pieces, so incremental updates
(make/unmake) touch both accumulators symmetrically.

## Evaluation (integer math)

All arithmetic is on integers. `/` is **truncating division (toward zero)**
— C, C++, and Rust `/` do this natively; Python's `//` floors and must be
corrected for negative values.

```
# accumulators: int16, wrapping (trained nets never overflow, see below)
acc[p][i] = l0b[i] + sum over active features f of perspective p: l0w[f][i]

# output bucket (kings included in the count)
b = (piece_count - 2) / 4
w = l1w[b * 2*H ..]                   # this bucket's 2*H weights

# SCReLU + output layer: int32 minimum, int64 always safe
screlu(x) = clamp(x, 0, QA)^2
s = sum(i in 0..H): screlu(acc[us][i])   * w[i]
  + sum(i in 0..H): screlu(acc[them][i]) * w[H + i]

eval_cp = ((s / QA) + l1b[b]) * SCALE / (QA * QB)
```

`eval_cp` is the score in centipawns from the side to move's perspective.

### Value-range guarantees

- The trainer clips float weights to `[-1.98, 1.98]` (AdamW default), so
  `|l0w|, |l0b| ≤ 505` after quantisation. With at most 32 pieces + bias an
  accumulator is bounded by `33 * 505 ≈ 16.7k < 32767`: **int16 cannot
  overflow on a net this trainer produced**.
- `s` is bounded by `2H * QA² * |l1w|max`. For published nets this fits
  int32 comfortably (SIMD-friendly); int64 is safe unconditionally. The
  conformance vectors are the arbiter: if your accumulation width reproduces
  them, it is correct.

## Conformance

`models/test/` contains a small verification net and `test_vectors.json`
with positions and their exact expected evals. A port is trusted only once
it reproduces every vector **integer-exactly** — "off by one centipawn" means
a bug (almost always: floored vs truncated division, a missed `^ 56`,
swapped us/them halves of a bucket's weights, or a wrong bucket index).

The reference implementation is `net_trainer/nnue/inference.py`; regenerate
or extend vectors with `python -m net_trainer.nnue.vectors`.
