"""NNUE trainer CLI.

    python -m net_trainer.nnue.train data/packed.bin --out models/run1 \
        --hidden 256 --batch 16384 --steps 60000 --lam 0.7

Loss: MSE in win-probability space between sigmoid(net_out) and the blended
target  lam * sigmoid(score_cp / SCALE) + (1 - lam) * wdl,  both stm-pov.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from .dataset import build_batch, open_packed
from .export import export_mnn
from .model import SCALE, Nnue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="packed .bin from net_trainer.nnue.dataset")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-drop", type=int, default=0,
                    help="halve lr every N steps (0 = off)")
    ap.add_argument("--lam", type=float, default=0.7,
                    help="score weight in the blended target (1-lam on wdl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=10000)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    recs = open_packed(args.data)
    n = len(recs)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    model = Nnue(hidden=args.hidden).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"positions={n:,}  hidden={args.hidden}  batch={args.batch}  "
          f"steps={args.steps:,}  lam={args.lam}  device={args.device}")

    def save(tag: str) -> None:
        torch.save({"hidden": args.hidden, "state": model.state_dict()},
                   os.path.join(args.out, f"checkpoint_{tag}.pt"))

    perm = rng.permutation(n)
    cursor = 0
    running, t0 = 0.0, time.time()
    for step in range(1, args.steps + 1):
        if cursor + args.batch > n:
            perm = rng.permutation(n)
            cursor = 0
        idx = np.sort(perm[cursor:cursor + args.batch])  # sorted = faster memmap read
        cursor += args.batch

        us, offsets, them, score, wdl = build_batch(recs, idx)
        dev = args.device
        us_t = torch.from_numpy(us.astype(np.int64)).to(dev)
        off_t = torch.from_numpy(offsets).to(dev)
        them_t = torch.from_numpy(them.astype(np.int64)).to(dev)
        target = args.lam * torch.sigmoid(torch.from_numpy(score / SCALE)) \
            + (1.0 - args.lam) * torch.from_numpy(wdl)
        target = target.to(dev)

        pred = torch.sigmoid(model(us_t, off_t, them_t))
        loss = torch.nn.functional.mse_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.clip_weights()

        running += loss.item()
        if args.lr_drop and step % args.lr_drop == 0:
            for g in opt.param_groups:
                g["lr"] *= 0.5
        if step % args.log_every == 0:
            rate = args.log_every * args.batch / (time.time() - t0)
            print(f"step {step:>7,}  loss {running / args.log_every:.6f}  "
                  f"{rate:,.0f} pos/s")
            running, t0 = 0.0, time.time()
        if step % args.save_every == 0:
            save(str(step))

    save("final")
    model.cpu().eval()
    mnn = os.path.join(args.out, "net.mnn")
    export_mnn(model, mnn)
    print(f"done: {mnn}")


if __name__ == "__main__":
    main()
