#!/usr/bin/env python3
"""Engine-agnostic self-play data generation for NNUE training.

Drop in ANY UCI engine: the tool plays the engine against itself at a fixed
node count from a diverse EPD opening book, via fastchess, producing a PGN
whose move comments carry the engine's search scores — exactly what
extract_nnue.py consumes.

    python tools/datagen.py --engine path/to/engine.exe \
        --book data/books/openings.epd --rounds 100000 \
        --out data/pgn/selfplay.pgn

Requirements:
  - fastchess (https://github.com/Disservin/fastchess) on PATH, or --fastchess
  - a DIVERSE opening book: identical engines at fixed nodes are
    deterministic, so distinct games are capped by the book's distinct
    openings. Build one with tools/sample_fens.py; a proven recipe is
    1 book position per game you intend to play. The tool warns when the
    book is smaller than --rounds.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys


def find_fastchess(explicit: str | None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            sys.exit(f"fastchess not found at {explicit}")
        return explicit
    found = shutil.which("fastchess") or shutil.which("fastchess.exe")
    if not found:
        sys.exit("fastchess not found on PATH; pass --fastchess "
                 "(download: https://github.com/Disservin/fastchess/releases)")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="UCI engine executable")
    ap.add_argument("--book", required=True, help="EPD opening book")
    ap.add_argument("--rounds", type=int, required=True,
                    help="opening pairs to play (2 games each, colours swapped)")
    ap.add_argument("--out", required=True, help="output PGN (appended if it exists)")
    ap.add_argument("--nodes", type=int, default=8000,
                    help="fixed nodes per move (default 8000)")
    ap.add_argument("--hash", type=int, default=16, help="hash MB per engine")
    ap.add_argument("--concurrency", type=int, default=0,
                    help="parallel games (default: logical CPUs - 1)")
    ap.add_argument("--fastchess", default=None, help="path to fastchess executable")
    ap.add_argument("--no-adjudication", action="store_true",
                    help="play every game to a natural end")
    args = ap.parse_args()

    fastchess = find_fastchess(args.fastchess)
    engine = os.path.abspath(args.engine)
    book = os.path.abspath(args.book)
    for path, what in ((engine, "engine"), (book, "book")):
        if not os.path.isfile(path):
            sys.exit(f"{what} not found: {path}")

    openings = sum(1 for _ in open(book, encoding="utf-8", errors="replace"))
    if openings < args.rounds:
        print(f"WARNING: book has {openings:,} openings but --rounds is "
              f"{args.rounds:,}; identical fixed-node engines replay openings "
              f"deterministically, so extra rounds mostly produce duplicate "
              f"games. Grow the book (tools/sample_fens.py) or lower --rounds.",
              file=sys.stderr)

    concurrency = args.concurrency or max(1, (os.cpu_count() or 2) - 1)
    name = os.path.splitext(os.path.basename(engine))[0]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cmd = [
        fastchess,
        "-engine", f"cmd={engine}", f"name={name}-a",
        "-engine", f"cmd={engine}", f"name={name}-b",
        "-each", "tc=inf", f"nodes={args.nodes}", f"option.Hash={args.hash}",
        "-openings", f"file={book}", "format=epd", "order=random",
        "-rounds", str(args.rounds), "-games", "2", "-repeat",
        "-concurrency", str(concurrency),
        "-pgnout", f"file={args.out}",
        "-recover",
    ]
    if not args.no_adjudication:
        cmd += ["-draw", "movenumber=40", "movecount=8", "score=10",
                "-resign", "movecount=3", "score=600", "twosided=true"]

    print(f"engine={name}  nodes={args.nodes}  rounds={args.rounds:,} "
          f"(~{2 * args.rounds:,} games)  concurrency={concurrency}")
    print(f"book={book} ({openings:,} openings)")
    print(f"pgn={args.out}\n")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        sys.exit(f"fastchess exited with {proc.returncode}")
    print(f"\nDone. Next: python tools/extract_nnue.py {args.out} "
          f"--out data/txt/train.txt")


if __name__ == "__main__":
    main()
