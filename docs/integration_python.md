# Using `.mnn` networks from Python engines (Beast, Hydra)

Python engines don't need incremental accumulators — full-board recompute via
numpy is fast relative to a Python movegen. Use the reference implementation
directly; don't reimplement.

## Option A — depend on net_trainer (recommended)

```bash
pip install -e D:/code/net_trainer        # or add as a git dependency
```

```python
import chess
from net_trainer.nnue import MnnNetwork

net = MnnNetwork("nets/basilisk_v1.mnn")

def evaluate(board: chess.Board) -> int:
    """Centipawns, side-to-move POV — same convention as a classical eval."""
    return net.evaluate(board)
```

## Option B — vendor two files

Copy `net_trainer/nnue/features.py` and `net_trainer/nnue/inference.py` into
the engine (they only need `numpy` + `chess`). Keep them byte-identical to
upstream so parity with `verify.py` holds.

## Integration notes

- The eval is **stm-relative** — plug it in wherever the classical eval was
  called; no negamax sign changes.
- Ship the `.mnn` next to the engine or embed it (`importlib.resources`); load
  once at startup.
- Beast: this replaces the ONNX path in `heuristics/neural_network.py` — the
  `.mnn` file is ~400 KB at H=256 vs ONNX runtime as a dependency, and it's the
  same network every other engine uses.
- Speed: `evaluate()` is ~30–60 µs (numpy, H=256). If the engine evaluates
  every node, batching or caching helps; for Beast/Hydra-style searches this
  is typically fine.
