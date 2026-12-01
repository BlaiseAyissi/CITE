"""Train replayable evidence pursuit: the reader, then the look policy.

    python -m scripts.train_pursuit reader --pools runs/pools/slake_ov --teacher runs/models/vl-teacher_slake_s42 \
        --backbone /path/Lingshu-7B
    python -m scripts.train_pursuit policy --target occlusion ...   (same arguments)

reader  the backbone's adapter, warm-started from the teacher, trained to answer from random cards and distilled from
        the teacher. The checkpoint is chosen by validation Avg over PURSUIT.val_budgets. -> ckpt.pt
policy  the look policy, reader frozen, trained to rank the hidden cells by a target it never sees at inference:
        occlusion  the reader's leave-one-cell-out occlusion (scripts.occlusion_target); the method
        attention  the teacher's centered attention; the ablation
        -> policy_<target>.pt

Both stages write into one run folder (default runs/models/vl-pursuit_<dataset>_s<seed>).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cite.config import PURSUIT, VL
from cite.eval.accuracy import strict_accuracy
from cite.vl import (PoolData, VLCollator, center_saliency, occlusion_relevance, policy_targets_loss, sample_cards,
                     to_device)
from cite.vl.runtime import (MODELS, add_runtime_args, batches, build_pursuit, load_adapter, load_pursuit, peak_gpu_gb,
                             read_json, recorded, seed_everything, setup, trainable_state, write_json)


def card_accuracy(model, data, idx, collate, args, amp) -> dict:
    """Validation Avg with each budget of cells revealed along the teacher's attention (fixed draw)."""
    model.eval()
    out = {}
    for n in model.pcfg.val_budgets:
        gen = torch.Generator().manual_seed(args.seed)
        preds, refs, closed = [], [], []
        for b in batches(idx, args.eval_batch_size, collate):
            cards = sample_cards([n] * len(b["index"]), b["cell_relevance"], data.layout.n_regions, gen, 1.0)
            with torch.no_grad(), amp():
                preds += model.answer(to_device(b, args.device), cards)
            refs += b["answers"]
            closed += b["closed"]
        out[n] = strict_accuracy(preds, refs, closed).avg
    return out


def train_reader(args, data, model, relevance, amp, out) -> None:
    from transformers import get_cosine_schedule_with_warmup

    for p in model.policy.parameters():
        p.requires_grad_(False)
    print(f"warm start: {load_adapter(model, args.teacher / 'ckpt.pt')} adapter tensors from {args.teacher}", flush=True)
    collate = VLCollator(data, VL, args.image_root, torch.load(args.teacher / "teacher_topk.pt"), seed=args.seed,
                         relevance=relevance, overview_scale=PURSUIT.reader_overview_scales)
    eval_collate = VLCollator(data, VL, args.image_root, seed=args.seed, relevance=relevance,
                              overview_scale=PURSUIT.overview_scale)
    train_idx, val_idx = data.split("train")[: args.limit], data.split("val")[: args.limit][: PURSUIT.val_limit]
    epochs = args.epochs or PURSUIT.reader_epochs
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=VL.lr, weight_decay=0.0)
    steps = (len(train_idx) + args.batch_size - 1) // args.batch_size * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(VL.warmup_frac * steps), steps)
    rng, gen = random.Random(args.seed), torch.Generator().manual_seed(args.seed)
    budgets = torch.tensor(PURSUIT.reader_budgets)
    best, bad, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, sums, n = time.time(), {}, 0
        for k, b in enumerate(batches(train_idx, args.batch_size, collate, shuffle=True, rng=rng), 1):
            n_cells = budgets[torch.randint(len(budgets), (len(b["index"]),), generator=gen)].tolist()
            cards = sample_cards(n_cells, b["cell_relevance"], data.layout.n_regions, gen)
            with amp():
                losses = model(to_device(b, args.device), cards)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, VL.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            for key, v in losses.items():
                sums[key] = sums.get(key, 0.0) + float(v.detach())
            n += 1
            if k % VL.log_every == 0:
                means = {key: round(v / n, 4) for key, v in sums.items()}
                print(json.dumps({"epoch": epoch, "batch": k, **means}), flush=True)
        acc = card_accuracy(model, data, val_idx, eval_collate, args, amp)
        score = float(np.mean(list(acc.values())))
        rec = {"epoch": epoch, **{f"train_{key}": round(v / max(n, 1), 4) for key, v in sums.items()},
               "val_avg_by_cells": {str(c): round(a, 2) for c, a in acc.items()}, "val_avg": round(score, 2),
               "seconds": round(time.time() - t0, 1), "peak_gpu_gb": peak_gpu_gb(args.device)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if score > best:
            best, bad = score, 0
            torch.save(trainable_state(model), out / "ckpt.pt")
        else:
            bad += 1
            if bad >= VL.patience:
                print(f"early stop: no improvement for {VL.patience} epochs", flush=True)
                break
    write_json(out / "history.json", history)


def train_policy(args, data, model, relevance, amp, out) -> None:
    load_pursuit(model, out)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("policy."))
    params = list(model.policy.parameters())
    opt = torch.optim.AdamW(params, lr=PURSUIT.policy_lr, weight_decay=0.0)
    collate = VLCollator(data, VL, args.image_root, seed=args.seed, relevance=relevance,
                         overview_scale=PURSUIT.overview_scale)
    train_idx, val_idx = data.split("train")[: args.limit], data.split("val")[: args.limit][: PURSUIT.val_limit]
    epochs = args.epochs or PURSUIT.policy_epochs
    if args.target == "occlusion":  # only some questions carry a target; keep the number of updates
        every = len(train_idx)
        train_idx = [i for i in train_idx if data.rows[i]["qid"] in relevance]
        val_idx = [i for i in val_idx if data.rows[i]["qid"] in relevance]
        if not args.epochs:
            epochs = math.ceil(epochs * every / max(len(train_idx), 1))
        print(f"{len(train_idx)} training and {len(val_idx)} validation questions carry a target; {epochs} epochs",
              flush=True)
    rng, gen = random.Random(args.seed), torch.Generator().manual_seed(args.seed)
    p = model.pcfg

    def run(idx, train: bool, g: torch.Generator) -> float:
        total, n = 0.0, 0
        model.policy.train(train)
        for b in batches(idx, args.batch_size, collate, shuffle=train, rng=rng):
            rounds = int(torch.randint(p.max_rounds, (1,), generator=g))
            n_cells = [rounds * p.cells_per_round] * len(b["index"])
            cards = sample_cards(n_cells, b["cell_relevance"], data.layout.n_regions, g)
            with amp():
                r = model.read(to_device(b, args.device), cards, b["answers"])
                with torch.set_grad_enabled(train):
                    loss = policy_targets_loss(model.policy(r["cell_h"], r["last_h"], cards), b["cell_relevance"], cards)
            if train and loss.requires_grad:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, VL.grad_clip)
                opt.step()
            total += float(loss.detach())
            n += 1
        return total / max(n, 1)

    best, history = float("inf"), []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_ce = run(train_idx, True, gen)
        val_ce = run(val_idx, False, torch.Generator().manual_seed(args.seed))
        rec = {"epoch": epoch, "train_ce": round(train_ce, 4), "val_ce": round(val_ce, 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if val_ce < best:
            best = val_ce
            torch.save(model.policy.state_dict(), out / f"policy_{args.target}.pt")
    write_json(out / f"history_policy_{args.target}.json", history)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("reader", "policy"))
    ap.add_argument("--pools", required=True, type=Path, help="overview pools (scripts.build_overview_pools)")
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--target", default="occlusion", choices=("occlusion", "attention"), help="policy stage")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--eval-batch-size", default=16, type=int)
    ap.add_argument("--out", type=Path)
    add_runtime_args(ap, VL.batch_size, training=True)
    args = ap.parse_args()
    amp = setup(args)
    seed_everything(args.seed)

    data = PoolData(args.pools)
    out = args.out or MODELS / f"vl-pursuit_{data.dataset}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    run = read_json(out / "run.json") if (out / "run.json").exists() else {}
    pcfg = PURSUIT if args.stage == "reader" else recorded(PURSUIT, run.get("pursuit"))
    model = build_pursuit(args.backbone, data, args.device, pcfg, args.tiny)
    if args.stage == "policy" and args.target == "occlusion":
        drops = {}
        for split in ("train", "val"):
            drops.update(torch.load(out / f"cell_occlusion_{split}.pt"))
        relevance = occlusion_relevance(drops, PURSUIT.occlusion_min_drop)
    else:
        relevance = center_saliency(torch.load(args.teacher / "cell_saliency.pt"),
                                    [data.rows[i]["qid"] for i in data.split("train")])
    stage = args.stage if args.stage == "reader" else f"policy_{args.target}"
    run.update({"model_kind": "vl-pursuit", "pools": str(args.pools), "teacher": str(args.teacher),
                "backbone": "tiny" if args.tiny else args.backbone, "seed": args.seed, "vl": asdict(VL),
                "pursuit": asdict(pcfg), "overview_scale": PURSUIT.overview_scale, "policy_layer": model.layer_index,
                f"{stage}_args": {"epochs": args.epochs, "batch_size": args.batch_size, "limit": args.limit}})
    write_json(out / "run.json", run)
    print(f"vl-pursuit {stage} on {data.dataset}: the policy reads decoder layer {model.layer_index}", flush=True)
    (train_reader if args.stage == "reader" else train_policy)(args, data, model, relevance, amp, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
