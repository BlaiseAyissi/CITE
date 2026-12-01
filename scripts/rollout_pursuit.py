"""Roll out a trained pursuit and record every round.

    python -m scripts.rollout_pursuit --run runs/models/vl-pursuit_slake_s42 --pools runs/pools/slake_ov --policy occlusion

--policy names a trained policy (policy_<name>.pt) or "random". Stopping is applied afterwards, so one rollout serves
every threshold. Splits: val and test in full, and PURSUIT.grid_questions training questions, which set the
Learn-then-Test grid and train the leakage probe. Writes <run>/rollouts_<policy>_<split>.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cite.config import PURSUIT, VL
from cite.eval.accuracy import strict_correct
from cite.vl import PoolData, VLCollator, to_device
from cite.vl.runtime import add_runtime_args, batches, open_pursuit, setup


def questions(data: PoolData, split: str, seed: int, limit=None):
    idx = data.split(split)
    if split == "train":
        order = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed)).tolist()
        idx = [idx[i] for i in order][: PURSUIT.grid_questions]
    return idx[:limit]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--policy", default="occlusion")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"], choices=("val", "test", "train"))
    add_runtime_args(ap, 16)
    args = ap.parse_args()
    amp = setup(args)

    data = PoolData(args.pools)
    rand = args.policy == "random"
    model, run = open_pursuit(args.run, data, args.device, None if rand else args.policy, args.backbone)
    collate = VLCollator(data, VL, args.image_root, overview_scale=run.get("overview_scale", PURSUIT.overview_scale))
    gen = torch.Generator().manual_seed(run["seed"])
    for split in args.splits:
        rows = []
        for b in batches(questions(data, split, run["seed"], args.limit), args.batch_size, collate):
            with amp():
                out = model.rollout(to_device(b, args.device), chooser="random" if rand else "policy", gen=gen)
            units = model.card_units(b, torch.zeros(len(b["index"]), data.layout.n_regions, dtype=torch.bool))
            for i, qi in enumerate(b["index"]):
                r = data.rows[qi]
                rows.append({
                    "qid": r["qid"], "split": split, "question": r["question"], "answer": r["answer"],
                    "closed": data.closed(qi), "answer_type": r["answer_type"], "content_type": r["content_type"],
                    "triple": r["triple"], "facts_cases": units[i],
                    "rounds": [{"answer": o["answers"][i], "lp": round(float(o["lp"][i]), 5),
                                "correct": strict_correct(o["answers"][i], r["answer"]),
                                "cells": torch.nonzero(o["revealed"][i]).squeeze(-1).tolist()} for o in out]})
        path = args.run / f"rollouts_{args.policy}_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        first, last = (100 * sum(r["rounds"][t]["correct"] for r in rows) / max(len(rows), 1) for t in (0, -1))
        print(f"wrote {path}: {len(rows)} questions, strict accuracy {first:.1f}% from the overview, "
              f"{last:.1f}% at the last round", flush=True)


if __name__ == "__main__":
    main()
