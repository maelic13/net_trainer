# Architecture: analysis and decisions

Why the network is shaped the way it is, measured against the strongest
known reference (Stockfish) and the practices of the bullet training
community. Read `nnue_format.md` for the resulting byte-level contract; this
document explains the choices behind it and the planned upgrade path.

## Context and constraints

The nets trained here target **fast compiled engines** doing plain
alpha-beta with incremental accumulators, fed by **self-play data in the
tens of millions of positions** (growing over time, but nowhere near the
tens of billions Stockfish trains on). Two facts follow:

1. **Capacity must match data.** Architecture components pay off only when
   there is enough data to train them. Stockfish's choices are optimal for
   its data regime, not for ours.
2. **Engine-side complexity is the scarce resource.** Every component is
   implemented twice or more (each engine, each language, SIMD variants),
   and every subtle accumulator bug costs weeks of confusing Elo losses.
   The trainer can absorb complexity cheaply; the engines cannot.

## Stockfish (SFNNv9) as the reference, component by component

| component | what Stockfish does | gain | engine cost | verdict here |
|---|---|---|---|---|
| input features | HalfKAv2_hm: ~22.5k inputs per perspective — every (piece, square) × **own-king bucket**, horizontally mirrored | large | high: king moves invalidate a whole accumulator → refresh logic + cached refresh tables ("finny tables") | **defer to v2** |
| first layer width | L1 = 3072 | large (with data to fill it) | linear inference cost | **H = 1024 default** (CLI-tunable) |
| activation | squared clipped ReLU family | — | trivial | **SCReLU, adopted** |
| deeper layers | 2 small dense layers after L1, int8 | moderate | high: second quantisation scheme, more SIMD, main source of quantisation-error bugs | **rejected for now** |
| output buckets | 8, indexed by material count | solid (~15–30 Elo community-reported) | **near zero**: pick one output row by popcount; accumulators untouched | **adopted** |
| dual nets (big + small) | small net for lopsided positions | moderate | engine-side dispatch + two nets | rejected (engine optimisation, not a trainer concern) |
| pairwise multiplication | halves L1 inference cost, enables wider L1 | moderate | moderate SIMD complexity | deferred with multi-layer |

The bullet community's documented progression (bullet
`examples/progression/`) is the same ordering: simple → **output buckets**
→ mirrored king-bucket inputs → multi-layer. Engines at every strength run
each stage; the stages are well-trodden and individually testable.

## The architecture (v1)

```
chess768 ──▶ (H × 2, perspective, SCReLU) ──▶ 1 × 8 material output buckets
H = 1024 default; QA=255, QB=64, SCALE=400
```

This is bullet progression stage 2 exactly — the most common "first serious
net" in the ecosystem, and the strongest architecture whose engine-side
implementation stays trivial:

- **chess768 inputs** (no king buckets): accumulators never need a refresh
  — king moves update incrementally like any move. This makes the first
  engine implementation dramatically easier to get right, and correctness
  here is the foundation everything else builds on.
- **Output buckets are free strength**: the net learns separate output
  weights per material regime (a queen is worth different amounts in a
  middlegame and a pawn endgame). Engine-side cost is three lines:
  `bucket = (popcount(occupancy) - 2) / 4`, then use that row of `l1w`/`l1b`.
- **H = 1024** balances strength against inference speed for engines doing
  a plain SCReLU dot product (no pairwise-mul trick). With < ~20M unique
  positions, train H = 512 instead; the format supports any H, so this is a
  retrain, not a migration.
- **WDL blend** (`--wdl`, default 0.3) and LR schedule (cosine decay) are
  dataset-dependent training knobs, not architecture — tune freely, worth
  real Elo on any given dataset.

## Upgrade path (each step = new net, small engine change, no format break
beyond the documented layout)

- **v2 — mirrored king-bucket inputs** (bullet stage 3): the largest
  remaining gain. Requires engine-side accumulator refresh on king
  bucket/mirror changes, ideally with cached refresh tables. Do this once
  the v1 accumulator code has survived real testing and the dataset has
  grown (input parameters multiply by the bucket count; training uses a
  factoriser). The trainer change is ~20 lines; the contract gains a bucket
  layout table.
- **v3 — pairwise-mul + a second small layer** (bullet stage 4): only
  worthwhile after v2, with strong data; brings int8 quantisation and its
  hazards. Evaluate against the measured v2 baseline before committing.

Both upgrades change the trainer and the format doc together with a new
conformance net — engines are gated by the vectors either way, so a port of
the new format is verifiable the same afternoon it is written.
