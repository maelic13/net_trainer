# Net Trainer

Self-contained, engine-agnostic **NNUE training pipeline** built on
[bullet](https://github.com/jw1912/bullet). Any UCI engine generates its own
training games here; the trainer turns them into a single quantised network
file that **any engine in any language** can load by implementing the small,
fully specified contract in [`docs/nnue_format.md`](docs/nnue_format.md).

```
any UCI engine ──datagen──▶ PGN ──extract──▶ text ──convert+train──▶ net.bin ──▶ engines
                (self-play)       (labels)          (bullet, GPU)     (the contract)
```

**Architecture:** chess768 → (H×2, perspective) → 1×8 material output
buckets, SCReLU, quantised int16 (QA=255, QB=64, SCALE=400) — the
battle-tested recipe of the bullet ecosystem; see
[`docs/architecture.md`](docs/architecture.md) for the analysis behind it
(what was adopted from Stockfish, what was deliberately deferred, and the
upgrade path). Training, quantisation, and the network file layout are
bullet's; this repo adds data generation, packing, the documented contract,
reference implementations, and conformance tests around it.

## Setup

Python side (data tooling + reference inference):

```bash
python -m venv .venv && .venv/Scripts/activate   # or platform equivalent
pip install -e .
```

Rust side (the trainer; needs [Rust](https://rustup.rs) and — for training —
an NVIDIA GPU with the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
installed and `CUDA_PATH` set):

```bash
cd trainer
cargo build --release --features cuda    # data tools work without the flag,
                                         # training requires it (no CPU backend)
```

`tools/datagen.py` additionally needs
[fastchess](https://github.com/Disservin/fastchess/releases) on PATH (or
`--fastchess <path>`).

## How to train a network

```bash
# 0. Build a DIVERSE opening book from any FEN source (one opening per
#    planned game; identical fixed-node engines replay openings
#    deterministically, so book size caps unique games):
python tools/sample_fens.py my_positions.txt --out data/books/openings.epd --count 1000000

# 1. Self-play data generation with YOUR engine (any UCI engine works):
python tools/datagen.py --engine path/to/engine.exe \
    --book data/books/openings.epd --rounds 500000 --out data/pgn/selfplay.pgn

# 2. PGN -> labelled text (quiet-filtered, deduped; keeps BOTH labels:
#    the engine's search score from the PGN comments + the game result):
python tools/extract_nnue.py data/pgn/selfplay.pgn --out data/txt/train.txt

# 3. Pack to bulletformat (32 bytes/position) and shuffle:
./trainer/target/release/net-trainer convert data/txt/train.txt data/txt/train.bf
./trainer/target/release/net-trainer shuffle data/txt/train.bf data/txt/train_shuffled.bf

# 4. Train (target = (1-wdl)*sigmoid(score/SCALE) + wdl*result):
./trainer/target/release/net-trainer train data/txt/train_shuffled.bf \
    --hidden 1024 --id mynet --out trainer/checkpoints --superbatches 160 --wdl 0.3

# 5. The network engines load is:
#    trainer/checkpoints/mynet-160/quantised.bin
python -m net_trainer.nnue.vectors trainer/checkpoints/mynet-160/quantised.bin \
    --out trainer/checkpoints/mynet-160/vectors.json    # conformance vectors
```

Rules of thumb: 30–60M unique positions for a serious net; 10–20 sampled
positions per game; train from the strongest engine you have (data quality =
teacher strength); a net trained on one engine's games works in any other —
retraining on the using engine's own games is an optional refinement.
`--hidden` trades strength for inference speed (1024 default; 512 below
~20M unique positions — see `docs/architecture.md`).

### Verifying the pipeline (~5 minutes, synthetic data)

```bash
python tools/make_tiny_dataset.py --out data/txt/tiny.txt --games 3000
./trainer/target/release/net-trainer convert data/txt/tiny.txt data/txt/tiny.bf
./trainer/target/release/net-trainer shuffle data/txt/tiny.bf data/txt/tiny_shuffled.bf
./trainer/target/release/net-trainer train data/txt/tiny_shuffled.bf --hidden 32 \
    --id tinytest --superbatches 6 --batches-per-superbatch 100 --test-fens
```

The synthetic labels are material counts, so the `--test-fens` sanity evals
should clearly separate "up a queen" from "down a rook".

## Using a net in an engine

**[`docs/nnue_format.md`](docs/nnue_format.md) is the contract** — byte
layout, feature encoding, and integer evaluation math.
**[`docs/engine_integration.md`](docs/engine_integration.md)** is the
practical guide: loader + two incremental accumulators + ~15 lines of
integer eval. Complete, dependency-free reference implementations:

| | |
|---|---|
| C++17 | [`examples/cpp/`](examples/cpp/) — `nnue.h` + conformance runner |
| Rust  | [`examples/rust/`](examples/rust/) — `nnue.rs` + conformance runner |
| Python | [`net_trainer/nnue/`](net_trainer/nnue/) — numpy reference (`NnueNetwork`) |

A port is trusted once it reproduces `models/test/test_vectors.json`
**integer-exactly** against the committed test net (see
`docs/engine_integration.md`).

## Layout

- `trainer/` — Rust trainer on bullet: `convert` (text → bulletformat),
  `shuffle`, `train` (the SavedFormat in `src/main.rs` defines the network
  file contract)
- `net_trainer/nnue/` — engine-side reference: feature encoding, integer-exact
  numpy inference, conformance-vector generator
- `tools/` — `sample_fens.py` (book building), `datagen.py` (engine-agnostic
  self-play), `extract_nnue.py` (PGN → training text), `make_tiny_dataset.py`
  (pipeline verification data)
- `docs/` — architecture analysis, the format contract, engine integration
  guide
- `examples/` — C++ and Rust reference implementations + conformance runners
- `models/` — published networks; `models/test/` = conformance test net +
  vectors
- `net_trainer/infra`, `net_trainer/net_inputs`, `notebooks/` — the legacy
  pre-NNUE Keras→ONNX line (`pip install -e .[legacy]`)
