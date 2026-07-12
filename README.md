# Net Trainer

Self-contained, **engine-agnostic** NNUE training pipeline for the maelic
chess engines. Current NNUE targets:
[Basilisk](https://github.com/maelic13/basilisk) (C++),
[Rarog](https://github.com/maelic13/rarog) (Rust),
[Hydra](https://github.com/maelic13/hydra) (Python).
(Beast and Whitespine stay on their existing evaluations; Beast's original
Keras→ONNX line is preserved under the `[legacy]` extra.)

**The model:** any UCI engine generates its own training games here; the
trainer (Python/PyTorch) never touches engine code; the result is a single
**`.mnn`** network file that any engine in any language can load by
implementing a small, fully specified inference routine.

```
any UCI engine ──datagen──▶ PGN ──extract──▶ text ──pack+train──▶ net.mnn ──▶ engines
                 (self-play)      (labels)        (PyTorch)         (the contract)
```

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate   # or platform equivalent
pip install -e .
```

GPU training (optional, recommended for 30M+ position runs): install the
CUDA build of PyTorch per <https://pytorch.org/get-started/locally/>:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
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

# 3. Pack to the binary training format:
python -m net_trainer.nnue.dataset data/txt/train.txt data/txt/train.bin

# 4. Train (defaults: 768 -> 256x2 -> 1 SCReLU; target = 0.7*score + 0.3*result):
python -m net_trainer.nnue.train data/txt/train.bin --out models/run1 \
    --hidden 256 --batch 16384 --steps 60000

# 5. Gate: the exported .mnn must match the float model arithmetically:
python -m net_trainer.nnue.verify models/run1/checkpoint_final.pt models/run1/net.mnn
```

Rules of thumb: 30–60M unique positions for a serious net; 10–20 sampled
positions per game; train from the strongest engine you have (data quality =
teacher strength); a net trained on engine A's games works in engines B and C
— retraining on the using engine's own games is an optional refinement.

## The network specification (what engines implement)

**[`docs/mnn_format.md`](docs/mnn_format.md) is the contract** — byte layout,
feature encoding, and integer evaluation math. Summary:

- **Architecture:** chess768 → (H×2, perspective) → 1, SCReLU; quantized
  int16 (QA=255, QB=64, SCALE=400).
- **Feature index** for perspective P:
  `(piece.color != P)*384 + piece_type*64 + (sq if P==WHITE else sq^56)`.
- **Output:** centipawns from the **side to move's** point of view — a
  drop-in replacement for a classical eval in negamax.
- **Reference implementation:** `net_trainer/nnue/inference.py` (numpy).
- **Conformance test:** `models/test/test_h16.mnn` +
  `models/test/test_vectors.json` — an engine port must reproduce those
  evaluations **integer-exactly** before it is trusted.

| Engine | Language | How |
|---|---|---|
| Hydra | Python | `from net_trainer.nnue import MnnNetwork` (or vendor `features.py` + `inference.py`) — [guide](docs/integration_python.md) |
| Basilisk | C++ | implement the contract: loader + incremental accumulators — [guide](docs/integration_cpp.md) |
| Rarog | Rust | same contract in Rust — [guide](docs/integration_rust.md) |

## Layout

- `net_trainer/nnue/` — feature encoding (reference), dataset packing, model,
  trainer, `.mnn` export, numpy inference, parity verifier
- `tools/` — `sample_fens.py` (book building), `datagen.py` (engine-agnostic
  self-play), `extract_nnue.py` (PGN → training text)
- `docs/` — the `.mnn` contract + per-language integration guides
- `models/` — published networks; `models/test/` = conformance test net + vectors
- `data/` — local workspace (gitignored): `books/`, `pgn/`, `txt/`
- `net_trainer/infra`, `net_trainer/net_inputs`, `notebooks/` — legacy
  Keras→ONNX line (install `.[legacy]`)

## Requirements

- Python 3.11+, PyTorch 2.4+ (CPU works; CUDA recommended at scale)
- fastchess for `tools/datagen.py`
