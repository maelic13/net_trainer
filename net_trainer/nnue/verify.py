"""Parity check: float checkpoint vs exported .mnn integer inference.

    python -m net_trainer.nnue.verify models/run1/checkpoint_final.pt \
        models/run1/net.mnn [--fens file.txt]

Quantization error should stay within a few centipawns; anything larger
means the export or an engine-side reimplementation diverged.
"""
from __future__ import annotations

import argparse

import chess
import numpy as np
import torch

from .export import load_checkpoint
from .features import board_features
from .inference import MnnNetwork
from .model import SCALE

DEFAULT_FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "8/2k5/3p4/p2P1p2/P2P1P2/8/8/4K3 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
]


def float_eval_cp(model, board: chess.Board) -> float:
    us, them = board_features(board)
    us_t = torch.tensor(us, dtype=torch.int64)
    them_t = torch.tensor(them, dtype=torch.int64)
    off = torch.tensor([0], dtype=torch.int64)
    with torch.no_grad():
        return float(model(us_t, off, them_t)) * SCALE


def requantized(model):
    """Copy of the model whose weights carry the .mnn rounding.

    Integer inference must match THIS model near-exactly (only integer
    truncation remains) — that is the arithmetic-correctness check. The gap
    between this and the raw float model is inherent quantization noise.
    """
    from .model import QA, QB, Nnue
    q = Nnue(hidden=model.hidden)
    q.load_state_dict(model.state_dict())
    with torch.no_grad():
        q.ft.weight.copy_(torch.round(q.ft.weight * QA) / QA)
        q.ft_bias.copy_(torch.round(q.ft_bias * QA) / QA)
        q.out.weight.copy_(torch.round(q.out.weight * QB) / QB)
        q.out.bias.copy_(torch.round(q.out.bias * QA * QB) / (QA * QB))
    q.eval()
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("mnn")
    ap.add_argument("--fens", help="optional file with one FEN per line")
    args = ap.parse_args()

    model = load_checkpoint(args.checkpoint)
    net = MnnNetwork(args.mnn)
    fens = DEFAULT_FENS
    if args.fens:
        fens = [ln.split("|")[0].strip() for ln in open(args.fens, encoding="utf-8")
                if ln.strip()][:1000]

    qmodel = requantized(model)
    arith, qnoise = [], []
    for fen in fens:
        board = chess.Board(fen)
        f = float_eval_cp(model, board)
        rq = float_eval_cp(qmodel, board)
        q = net.evaluate(board)
        arith.append(abs(rq - q))
        qnoise.append(abs(f - q))
        if len(fens) <= 10:
            print(f"  float {f:+9.2f}  requant {rq:+9.2f}  int {q:+6d}  |  {fen}")
    arith, qnoise = np.array(arith), np.array(qnoise)
    print(f"\narithmetic parity (requantized float vs int) over {len(arith)}: "
          f"mean {arith.mean():.3f} cp, max {arith.max():.3f} cp")
    print(f"quantization noise (float vs int): "
          f"mean {qnoise.mean():.2f} cp, max {qnoise.max():.2f} cp  [informational]")
    # The hard gate is arithmetic correctness: int math must match the
    # requantized float model up to integer truncation (~2 cp).
    if arith.max() > 2.0:
        raise SystemExit("FAIL: integer math diverges from the requantized model")
    print("OK")


if __name__ == "__main__":
    main()
