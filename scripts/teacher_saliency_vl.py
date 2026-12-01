"""The teacher's attention to each grid cell, for training and validation questions (never test).

    python -m scripts.teacher_saliency_vl --teacher runs/models/vl-teacher_slake_s42 --pools runs/pools/slake

Writes <teacher>/cell_saliency.pt: {qid: [cells]}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cite.vl import PoolData, VLCollator, to_device
from cite.vl.runtime import add_runtime_args, batches, open_baseline, setup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    add_runtime_args(ap, 4)
    args = ap.parse_args()
    amp = setup(args)

    data = PoolData(args.pools)
    model, _ = open_baseline(args.teacher, data, args.device, args.backbone)
    collate = VLCollator(data, image_root=args.image_root)
    out = {}
    for split in ("train", "val"):
        for b in batches(data.split(split)[: args.limit], args.batch_size, collate):
            with amp():
                saliency = model.cell_saliency(to_device(b, args.device))
            out.update({data.rows[i]["qid"]: s.float() for i, s in zip(b["index"], saliency)})
        print(f"{split} done, {len(out)} questions", flush=True)
    torch.save(out, args.teacher / "cell_saliency.pt")
    print(f"wrote {args.teacher / 'cell_saliency.pt'}")


if __name__ == "__main__":
    main()
