"""NNUE reference implementations (chess768 perspective net, bullet quantised.bin).

Training happens in the Rust trainer (trainer/, built on bullet); this package
holds the engine-side reference: feature encoding, integer-exact numpy
inference, and conformance-vector generation. Engines consume nets per
docs/nnue_format.md; Python engines can use `NnueNetwork` directly.
"""
from .features import NUM_FEATURES, board_features, feature_index
from .inference import OUTPUT_BUCKETS, QA, QB, SCALE, NnueNetwork, trunc_div

__all__ = ["NUM_FEATURES", "OUTPUT_BUCKETS", "QA", "QB", "SCALE", "NnueNetwork",
           "board_features", "feature_index", "trunc_div"]
