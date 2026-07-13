"""Generate (or check) conformance test vectors for a quantised.bin net.

    python -m net_trainer.nnue.vectors <net.bin> --out vectors.json
    python -m net_trainer.nnue.vectors <net.bin> --check vectors.json

An engine port is trusted once it reproduces every vector integer-exactly
(see docs/engine_integration.md; examples/ do exactly this check).
"""
from __future__ import annotations

import argparse
import json
import sys

from .inference import NnueNetwork

# Deliberately diverse: both sides to move, material imbalances, endgames,
# castled/uncastled kings, queenless middlegames, and piece counts spanning
# every output bucket (see nnue_format.md: bucket = (piece_count - 2) / 4).
DEFAULT_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkb1r/pp1p1ppp/2p2n2/4p3/2B1P3/2N5/PPPP1PPP/R1BQK1NR w KQkq - 0 4",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/8/8/8/4k3/4p3/4K3 w - - 0 1",
    "8/5k2/8/8/8/8/1K2P3/8 w - - 0 1",
    "8/5k2/8/8/8/8/1K2P3/8 b - - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "q6k/8/8/8/8/8/8/K7 b - - 0 1",
    "4r3/3k4/3p4/8/3P4/3K4/8/4R3 w - - 0 1",
    "2r3k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "r1bqk2r/1ppp1ppp/2n2n2/4p3/4P3/2N2N2/1PPP1PPP/R1BQK2R w KQkq - 0 1",
    "r1b2rk1/5ppp/2n5/8/8/2N5/5PPP/R1B2RK1 b - - 0 1",
    "r1bq1rk1/5ppp/2n5/8/8/2N5/5PPP/R1BQ1RK1 w - - 0 1",
    "r1bq1rk1/1p3ppp/2n2n2/8/8/2N2N2/1P3PPP/R1BQ1RK1 b - - 0 1",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("net", help="path to quantised.bin")
    ap.add_argument("--out", help="write vectors JSON here")
    ap.add_argument("--check", help="verify net against an existing vectors JSON")
    ap.add_argument("--fens", help="optional file with one FEN per line (default: builtin suite)")
    args = ap.parse_args()
    if not args.out and not args.check:
        ap.error("need --out or --check")

    net = NnueNetwork(args.net)

    if args.check:
        with open(args.check, encoding="utf-8") as f:
            vectors = json.load(f)
        bad = 0
        for pos in vectors["positions"]:
            got = net.evaluate_fen(pos["fen"])
            if got != pos["eval_stm_cp"]:
                bad += 1
                print(f"MISMATCH {pos['fen']}: expected {pos['eval_stm_cp']}, got {got}")
        if bad:
            sys.exit(f"{bad}/{len(vectors['positions'])} vectors FAILED")
        print(f"all {len(vectors['positions'])} vectors match")
        return

    if args.fens:
        with open(args.fens, encoding="utf-8") as f:
            fens = [line.strip() for line in f if line.strip()]
    else:
        fens = DEFAULT_FENS

    vectors = {
        "description": "NNUE conformance vectors; evals are centipawns, side-to-move POV, "
                       "and must match integer-exactly (docs/nnue_format.md)",
        "hidden": net.hidden,
        "positions": [{"fen": fen, "eval_stm_cp": net.evaluate_fen(fen)} for fen in fens],
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(vectors, f, indent=2)
        f.write("\n")
    print(f"wrote {len(fens)} vectors to {args.out} (hidden={net.hidden})")


if __name__ == "__main__":
    main()
