"""Pack `FEN | cp | result` text into a fixed-record binary, and batch it.

Record layout (numpy structured dtype, little-endian):
    codes   u8[32]   piece code = color*6 + (ptype-1); 0xFF = empty slot
    squares u8[32]   0=a1 .. 63=h8
    stm     u8       1 = white to move
    score   i16      search score, centipawns, WHITE point of view
    result  u8       game result, WHITE pov: 0 loss / 1 draw / 2 win

Score/result are converted to side-to-move pov at batch-build time, matching
the network's stm-relative output.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

RECORD = np.dtype([
    ("codes", np.uint8, 32),
    ("squares", np.uint8, 32),
    ("stm", np.uint8),
    ("score", np.int16),
    ("result", np.uint8),
])

_PIECE = {c: i for i, c in enumerate("PNBRQK")}  # ptype-1


def _encode_fen(fen: str, codes: np.ndarray, squares: np.ndarray) -> tuple[int, bool]:
    """Fill 32-slot arrays from a FEN. Returns (piece_count, white_to_move)."""
    placement, stm = fen.split(" ", 2)[:2]
    n = 0
    sq = 56  # a8
    for ch in placement:
        if ch == "/":
            sq -= 16
        elif ch.isdigit():
            sq += int(ch)
        else:
            up = ch.upper()
            codes[n] = (0 if ch.isupper() else 6) + _PIECE[up]
            squares[n] = sq
            n += 1
            sq += 1
    return n, stm == "w"


def pack(text_path: str, out_path: str, chunk: int = 1 << 18) -> int:
    """Stream a `FEN | cp | result` text file into a packed .bin (+ .json meta)."""
    total = 0
    buf = np.zeros(chunk, dtype=RECORD)
    with open(text_path, "r", encoding="utf-8") as src, open(out_path, "wb") as out:
        i = 0
        for line in src:
            try:
                fen, cp_s, res_s = line.rsplit("|", 2)
            except ValueError:
                continue
            rec = buf[i]
            rec["codes"][:] = 0xFF
            n, white = _encode_fen(fen.strip(), rec["codes"], rec["squares"])
            if n < 2:
                continue
            rec["stm"] = 1 if white else 0
            rec["score"] = max(-32000, min(32000, int(cp_s)))
            rec["result"] = int(float(res_s) * 2)  # 0.0/0.5/1.0 -> 0/1/2
            i += 1
            if i == chunk:
                buf.tofile(out)
                total += i
                i = 0
                if total % (1 << 21) == 0:
                    print(f"  packed {total:,}", file=sys.stderr)
        if i:
            buf[:i].tofile(out)
            total += i
    with open(out_path + ".json", "w", encoding="utf-8") as meta:
        json.dump({"format": "mnn-pack-v1", "count": total}, meta)
    return total


def open_packed(path: str) -> np.ndarray:
    """Memory-map a packed .bin as a structured array."""
    count = json.load(open(path + ".json", encoding="utf-8"))["count"]
    return np.memmap(path, dtype=RECORD, mode="r", shape=(count,))


def build_batch(recs: np.ndarray, idx: np.ndarray):
    """Vectorized batch: EmbeddingBag inputs + stm-pov targets.

    Returns (us_idx, offsets, them_idx, targets_cp, targets_wdl) as numpy
    arrays; `offsets` is shared by both perspectives (same piece counts).
    """
    batch = recs[idx]
    codes = batch["codes"].astype(np.int32)        # [B,32]
    squares = batch["squares"].astype(np.int32)
    stm_white = batch["stm"].astype(bool)          # [B]
    mask = codes != 0xFF

    color = codes // 6                              # 0 white / 1 black
    ptype = codes % 6
    stm_col = np.where(stm_white, 0, 1)[:, None]    # [B,1]

    rel_sq_us = np.where(stm_white[:, None], squares, squares ^ 56)
    rel_sq_th = np.where(stm_white[:, None], squares ^ 56, squares)
    us = (color != stm_col).astype(np.int32) * 384 + ptype * 64 + rel_sq_us
    them = (color == stm_col).astype(np.int32) * 384 + ptype * 64 + rel_sq_th

    counts = mask.sum(axis=1)
    offsets = np.zeros(len(idx), dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])

    score = batch["score"].astype(np.float32)
    wdl = batch["result"].astype(np.float32) / 2.0
    flip = ~stm_white
    score[flip] = -score[flip]
    wdl[flip] = 1.0 - wdl[flip]

    return us[mask], offsets, them[mask], score, wdl


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="pack FEN|cp|result text -> .bin")
    ap.add_argument("text")
    ap.add_argument("out")
    args = ap.parse_args()
    n = pack(args.text, args.out)
    size = os.path.getsize(args.out) / 1e9
    print(f"packed {n:,} positions -> {args.out} ({size:.2f} GB)")


if __name__ == "__main__":
    main()
