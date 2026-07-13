#!/usr/bin/env python3
"""Synthetic training text for PIPELINE VERIFICATION ONLY (not real training).

Plays random legal moves from the start position and labels every visited
position with a material count (white POV) plus a matching pseudo-result.
A net trained on this should learn material values — enough to check the
whole convert -> shuffle -> train -> load-in-engine chain end to end, fast.

    python tools/make_tiny_dataset.py --out data/txt/tiny.txt --games 2000
"""
from __future__ import annotations

import argparse
import random

import chess

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material_white_cp(board: chess.Board) -> int:
    score = 0
    for piece_type, value in PIECE_CP.items():
        score += value * len(board.pieces(piece_type, chess.WHITE))
        score -= value * len(board.pieces(piece_type, chess.BLACK))
    return score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--max-plies", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        for _ in range(args.games):
            board = chess.Board()
            for _ in range(args.max_plies):
                moves = list(board.legal_moves)
                if not moves or board.is_insufficient_material():
                    break
                board.push(rng.choice(moves))
                if board.is_check() or board.is_game_over():
                    continue
                cp = material_white_cp(board)
                result = 1.0 if cp > 100 else 0.0 if cp < -100 else 0.5
                out.write(f"{board.fen()} | {cp} | {result}\n")
                rows += 1
    print(f"wrote {rows} positions to {args.out}")


if __name__ == "__main__":
    main()
