"""One-shot CITE's deferral score: log p(answer | its cited units), on every split.

    python -m scripts.deferral_scores_vl --cite runs/models/vl-cite_slake_s42 --pools runs/pools/slake

Writes <cite>/deferral_scores_<split>.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cite.config import FAITHFULNESS
from cite.eval.report import read_predictions
from cite.vl import PoolData, VLCollator, to_device
from cite.vl.runtime import add_runtime_args, open_baseline, setup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cite", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    add_runtime_args(ap, FAITHFULNESS.vl_batch_size)
    args = ap.parse_args()
    amp = setup(args)

    data = PoolData(args.pools)
    collate = VLCollator(data, image_root=args.image_root)
    model, _ = open_baseline(args.cite, data, args.device, args.backbone)
    index = {str(r["qid"]): i for i, r in enumerate(data.rows)}
    for split in ("train", "val", "test"):
        preds = list(read_predictions(args.cite / f"predictions_{split}.jsonl").values())[: args.limit]
        out = []
        for a in range(0, len(preds), args.batch_size):
            rows = preds[a : a + args.batch_size]
            read = torch.zeros(len(rows), data.layout.n_units, dtype=torch.bool)
            for j, p in enumerate(rows):
                read[j, p["cited_units"]] = True
            batch = to_device(collate([index[str(p["qid"])] for p in rows]), args.device)
            with amp():
                lp = model.answer_logprob(batch, read, [p["prediction"] for p in rows]).float().cpu()
            out += [{"qid": p["qid"], "lp": round(float(x), 5)} for p, x in zip(rows, lp)]
        path = args.cite / f"deferral_scores_{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
