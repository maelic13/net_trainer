# Net Trainer

NNUE training workspace for the maelic chess engines:
[Basilisk](https://github.com/maelic13/basilisk) (C++),
[Rarog](https://github.com/maelic13/rarog) (Rust),
[Whitespine](https://github.com/maelic13/whitespine) (Rust),
[Hydra](https://github.com/maelic13/hydra) (Python),
[Beast](https://github.com/maelic13/beast) (Python).

One trainer, one network file format (**`.mnn`**), many engines: the trainer
is Python/PyTorch; each engine implements (or reuses) a small inference layer
against the documented binary contract.

## Layout

- `net_trainer/nnue/` — the NNUE line: feature encoding (the reference),
  dataset packing, PyTorch model + trainer, quantized `.mnn` export, numpy
  reference inference, float/int parity verifier
- `tools/extract_nnue.py` — PGN → `FEN | cp | result` training text
  (parallel; reads engine scores from fastchess/cutechess move comments)
- `docs/` — **`mnn_format.md` is the cross-language contract**, plus
  per-language integration guides (Python / C++ / Rust)
- `models/` — published networks
- `data/` — local training-data workspace (gitignored)
- `net_trainer/infra`, `net_trainer/net_inputs`, `notebooks/` — the legacy
  Keras→ONNX line (Beast's original nets); install with `.[legacy]` to use

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate   # or platform equivalent
pip install -e .
```

GPU training (optional, recommended for full-size runs): install the CUDA
build of PyTorch per <https://pytorch.org/get-started/locally/>, e.g.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## The pipeline

```bash
# 1. Generate self-play games with an engine at fixed nodes, with a DIVERSE
#    opening book, PGN scores on (fastchess default). E.g. Basilisk:
#    tools/datagen.ps1 in the basilisk repo.

# 2. PGN -> training text (quiet-filtered, deduped, score+result labels)
python tools/extract_nnue.py mygames.pgn --out data/txt/train.txt

# 3. Pack to the binary training format
python -m net_trainer.nnue.dataset data/txt/train.txt data/txt/train.bin

# 4. Train (defaults: 768 -> 256x2 -> 1 SCReLU, blended target lam=0.7)
python -m net_trainer.nnue.train data/txt/train.bin --out models/run1 \
    --hidden 256 --batch 16384 --steps 60000

# 5. Verify the exported .mnn matches the float model
python -m net_trainer.nnue.verify models/run1/checkpoint_final.pt models/run1/net.mnn
```

## Using a network in an engine

The output of a run is a single `models/<run>/net.mnn` file. Its byte layout,
feature encoding, and integer evaluation math are specified in
[`docs/mnn_format.md`](docs/mnn_format.md) — that document is the contract;
`net_trainer/nnue/inference.py` is its reference implementation and
`verify.py` its test.

| Engine | Language | How |
|---|---|---|
| Beast, Hydra | Python | `from net_trainer.nnue import MnnNetwork` (or vendor `features.py` + `inference.py`) — [guide](docs/integration_python.md) |
| Basilisk | C++ | implement the contract (loader + incremental accumulators), validate against the reference — [guide](docs/integration_cpp.md) |
| Rarog, Whitespine | Rust | same contract in Rust — [guide](docs/integration_rust.md) |

The network output is **centipawns from the side to move's perspective** —
a drop-in replacement for a classical evaluation in any negamax engine.

## Requirements

- Python 3.11+
- PyTorch 2.4+ (CPU works; CUDA strongly recommended for 30M+ position runs)
