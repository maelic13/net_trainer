"""NNUE training + inference line (chess768 perspective net, .mnn format).

Pipeline: tools/extract_nnue.py (PGN -> text) -> dataset.pack -> train
-> export (.mnn) -> verify. Engines consume .mnn per docs/mnn_format.md;
Python engines can use `net_trainer.nnue.inference.MnnNetwork` directly.
"""
from .features import NUM_FEATURES, board_features, feature_index
from .inference import MnnNetwork
from .model import QA, QB, SCALE, Nnue

__all__ = ["NUM_FEATURES", "QA", "QB", "SCALE", "MnnNetwork", "Nnue",
           "board_features", "feature_index"]
