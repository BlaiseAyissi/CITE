"""The reader's leave-one-cell-out occlusion of the reference answer: the look policy's training target.

    python -m scripts.occlusion_target --run runs/models/vl-pursuit_slake_s42 --pools runs/pools/slake_ov --split train
    python -m scripts.occlusion_target --run runs/models/vl-pursuit_slake_s42 --pools runs/pools/slake_ov --split val

It reads the whole image, so it is a training target only; test is never read. A rerun resumes.
Writes <run>/cell_occlusion_<split>.pt ({qid: [cells] log-p drops}), .npz (resumable state) and .json (summary).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from cite.config import PURSUIT, VL
from cite.vl import PoolData, VLCollator, to_device
from cite.vl.runtime import add_runtime_args, open_pursuit, setup, write_json

SAVE_EVERY = 10  # batches
SATURATED = 0.99


def summary(lp_full: np.ndarray, drop: np.ndarray) -> dict:
    top = drop.max(1)
    return {"n": int(len(top)), "share_saturated": float((lp_full > np.log(SATURATED)).mean()),
            "median_largest_drop": float(np.median(top)), "min_drop": PURSUIT.occlusion_min_drop,
            "share_with_target": float((top > PURSUIT.occlusion_min_drop).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=("train", "val"))
    add_runtime_args(ap, 16)
    args = ap.parse_args()
    amp = setup(args)

    data = PoolData(args.pools)
    model, run = open_pursuit(args.run, data, args.device, backbone=args.backbone)
    limit = args.limit or (PURSUIT.val_limit if args.split == "val" else None)  # the questions the policy validates on
    idx = data.split(args.split)[:limit]
    idx = [idx[i] for i in np.random.default_rng(run["seed"]).permutation(len(idx))]
    qids = [data.rows[i]["qid"] for i in idx]
    n, bs = len(idx), args.batch_size
    out = args.run / f"cell_occlusion_{args.split}"
    state = out.with_suffix(".npz")
    lp_full, drop, done = np.zeros(n), np.zeros((n, data.layout.n_regions)), 0
    if state.exists():
        z = np.load(state, allow_pickle=False)
        if [str(q) for q in z["qid"]] == [str(q) for q in qids]:
            lp_full, drop, done = z["lp_full"], z["drop"], int(z["done"])
            print(f"resuming: {done}/{n} questions", flush=True)

    collate = VLCollator(data, VL, args.image_root, overview_scale=run.get("overview_scale", PURSUIT.overview_scale))
    t0, start = time.time(), done
    for k, a in enumerate(range(done, n, bs), 1):
        ids = idx[a : a + bs]
        b = to_device(collate(ids), args.device)
        with amp():
            full, d = model.cell_occlusion(b, b["answers"])
        lp_full[a : a + len(ids)], drop[a : a + len(ids)] = full.numpy(), d.numpy()
        done = a + len(ids)
        if k % SAVE_EVERY == 0 or done == n:
            np.savez_compressed(state, qid=np.asarray([str(q) for q in qids]), lp_full=lp_full, drop=drop,
                                done=np.array(done))
            rate = (time.time() - t0) / max(done - start, 1)
            print(f"{done}/{n} questions, {rate:.2f}s each, ~{rate * (n - done) / 3600:.1f} h left", flush=True)
    torch.save({q: torch.tensor(drop[i], dtype=torch.float32) for i, q in enumerate(qids)}, out.with_suffix(".pt"))
    report = {"run": str(args.run), "split": args.split, "seed": run["seed"], "batch_size": bs, **summary(lp_full, drop)}
    write_json(out.with_suffix(".json"), report)
    print(f"wrote {out.with_suffix('.pt')}: {100 * report['share_with_target']:.1f}% of questions carry a target")


if __name__ == "__main__":
    main()
