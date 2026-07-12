"""Quantize a trained model and write the .mnn binary (docs/mnn_format.md)."""
from __future__ import annotations

import struct

import numpy as np
import torch

from .model import QA, QB, SCALE, Nnue

MAGIC = b"MNN1"
ARCH_CHESS768_PERSPECTIVE = 1
ACT_SCRELU = 1


def export_mnn(model: Nnue, path: str) -> None:
    h = model.hidden
    ft_w = np.round(model.ft.weight.detach().cpu().numpy() * QA)
    ft_b = np.round(model.ft_bias.detach().cpu().numpy() * QA)
    out_w = np.round(model.out.weight.detach().cpu().numpy().ravel() * QB)
    out_b = int(round(float(model.out.bias.detach().cpu()) * QA * QB))

    for name, arr in (("ft_w", ft_w), ("ft_b", ft_b), ("out_w", out_w)):
        if np.abs(arr).max() > 32767:
            raise ValueError(f"{name} exceeds int16 after quantization")

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<BBHHHH", ARCH_CHESS768_PERSPECTIVE, ACT_SCRELU,
                            h, QA, QB, SCALE))
        f.write(ft_w.astype("<i2").tobytes())   # [768][h], feature-major
        f.write(ft_b.astype("<i2").tobytes())   # [h]
        f.write(out_w.astype("<i2").tobytes())  # [2h], us-half then them-half
        f.write(struct.pack("<i", out_b))


def load_checkpoint(path: str) -> Nnue:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Nnue(hidden=ckpt["hidden"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="export a checkpoint to .mnn")
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    args = ap.parse_args()
    export_mnn(load_checkpoint(args.checkpoint), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
