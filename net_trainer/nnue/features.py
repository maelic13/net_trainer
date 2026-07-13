"""chess768 perspective feature encoding — THE reference implementation.

Every engine integration (Python, C++, Rust) must reproduce these indices
exactly; `docs/nnue_format.md` documents the same rules in prose. This is
identical to bullet's `Chess768` input (what the nets are trained with).

For a given perspective P (WHITE or BLACK), each piece on the board maps to
one feature index in [0, 768):

    rel_color = 0 if piece.color == P else 1        # "ours" first
    rel_sq    = square if P == WHITE else square ^ 56  # vertical flip
    index     = rel_color * 384 + piece_type * 64 + rel_sq

piece_type: PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4, KING=5.
square: 0=a1 .. 63=h8 (python-chess convention).

The network evaluates from the side-to-move's point of view:
  accumulator "us"   = features with P = side to move
  accumulator "them" = features with P = other side
"""
from __future__ import annotations

import chess

NUM_FEATURES = 768


def feature_index(perspective: chess.Color, piece: chess.Piece, square: chess.Square) -> int:
    rel_color = 0 if piece.color == perspective else 1
    rel_sq = square if perspective == chess.WHITE else square ^ 56
    return rel_color * 384 + (piece.piece_type - 1) * 64 + rel_sq


def board_features(board: chess.Board) -> tuple[list[int], list[int]]:
    """(us, them) active-feature index lists, us = side to move."""
    us: list[int] = []
    them: list[int] = []
    stm = board.turn
    for square, piece in board.piece_map().items():
        us.append(feature_index(stm, piece, square))
        them.append(feature_index(not stm, piece, square))
    return us, them
