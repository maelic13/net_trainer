"""Reference inference for bullet `quantised.bin` nets — numpy, integer-exact.

This is the executable form of the contract in docs/nnue_format.md
(architecture rationale in docs/architecture.md). The math mirrors what
compiled engines implement (examples/):

    acc[p]  = l0b + sum(l0w[f] for f in active_features(p))     # int16 wraps
    a       = clamp(acc, 0, QA)
    b       = (piece_count - 2) / 4                              # output bucket
    s       = sum(a[us]^2 * l1w[b][:h]) + sum(a[them]^2 * l1w[b][h:])
    cp_stm  = trunc_div((trunc_div(s, QA) + l1b[b]) * SCALE, QA * QB)

All divisions TRUNCATE TOWARD ZERO (C/C++/Rust `/` on integers) — NOT
Python's floor division. Python engines evaluate full boards (no incremental
accumulator needed at python speeds); compiled engines keep acc[] updated on
make/unmake.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import chess
import numpy as np

from .features import NUM_FEATURES, board_features

if TYPE_CHECKING:
    import os

QA = 255
QB = 64
SCALE = 400
OUTPUT_BUCKETS = 8


def trunc_div(a: int, b: int) -> int:
    """Integer division truncating toward zero, as C/C++/Rust `/` does."""
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _infer_hidden(filesize: int) -> int:
    """Solve filesize = 2*(785*H + 8) rounded up to a 64-byte multiple."""
    h = (filesize // 2 - 8) // 785
    for cand in (h, h - 1):
        payload = 2 * (785 * cand + 8)
        if cand > 0 and (payload == filesize
                         or (payload <= filesize < payload + 64 and filesize % 64 == 0)):
            return cand
    msg = f"file size {filesize} does not match any (768 -> H)x2 -> 1x8 net"
    raise ValueError(msg)


class NnueNetwork:
    """Loads a bullet `quantised.bin` (768 -> H)x2 -> 1x8 SCReLU network."""

    def __init__(self, path: str | os.PathLike) -> None:
        filesize = Path(path).stat().st_size
        self.hidden = h = _infer_hidden(filesize)
        with open(path, "rb") as f:
            # l0w is stored column-major (768 columns of H values), so
            # row i of this (768, H) array is the weight column of feature i.
            self.l0w = np.frombuffer(f.read(NUM_FEATURES * h * 2), "<i2").reshape(
                NUM_FEATURES, h)
            self.l0b = np.frombuffer(f.read(h * 2), "<i2")
            # l1w is stored bucket-major: for each bucket, 2H weights
            # (us half first, then them half).
            self.l1w = np.frombuffer(f.read(OUTPUT_BUCKETS * 2 * h * 2), "<i2").reshape(
                OUTPUT_BUCKETS, 2 * h).astype(np.int64)
            self.l1b = np.frombuffer(f.read(OUTPUT_BUCKETS * 2), "<i2")
            # remainder of the file is 64-byte alignment padding ("bullet...")

    def evaluate(self, board: chess.Board) -> int:
        """Centipawns from the side-to-move's point of view."""
        us, them = board_features(board)
        bucket = (len(us) - 2) // 4
        # accumulate in int16 like engines do (wrapping on overflow)
        acc_us = self.l0b + self.l0w[us].sum(axis=0, dtype=np.int16)
        acc_th = self.l0b + self.l0w[them].sum(axis=0, dtype=np.int16)
        a = np.concatenate([acc_us, acc_th]).clip(0, QA).astype(np.int64)
        s = int((a * a * self.l1w[bucket]).sum())
        return trunc_div((trunc_div(s, QA) + int(self.l1b[bucket])) * SCALE, QA * QB)

    def evaluate_fen(self, fen: str) -> int:
        return self.evaluate(chess.Board(fen))
