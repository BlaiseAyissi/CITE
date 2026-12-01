"""Train the full-image teacher or the one-shot CITE baseline.

    python -m scripts.train_vl --model teacher --pools runs/pools/slake --backbone /path/Lingshu-7B
    python -m scripts.train_vl --model cite --pools runs/pools/slake --backbone /path/Lingshu-7B \
        --teacher runs/models/vl-teacher_slake_s42

The checkpoint is chosen by validation Avg. Writes run.json, history.json, ckpt.pt, predictions_<split>.jsonl and
metrics.json; the teacher also writes teacher_topk.pt, the distillation cache (train and validation only). CITE needs
the teacher's teacher_topk.pt and cell_saliency.pt (scripts.teacher_saliency_vl).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from cite.config import VL
from cite.eval.accuracy import strict_accuracy, strict_correct
from cite.vl import PoolData, VLCite, VLCollator, VLTeacher, center_saliency, to_device
from cite.vl.runtime import (MODELS, add_runtime_args, batches, float_trainable, load_adapter, load_backbone,
                             load_trainable_state, peak_gpu_gb, seed_everything, setup, trainable_state, write_json)
from cite.vl.selector import pretrain_region_scorer

SELECTOR = ("encoder.", "igm.", "gate.", "answer_head.", "region_scorer.")


def evaluate(model, data, idx, collate, size, device, amp, split=None, out_path=None) -> dict:
    """Greedy answers (and CITE's citations); writes predictions when out_path is given."""
    model.eval()
    cite = isinstance(model, VLCite)
    rows = []
    with torch.no_grad(), amp():
        for b in batches(idx, size, collate):
            b = to_device(b, device)
            res = model.predict(b) if cite else {"answers": model.generate(b)}
            for j, (i, p) in enumerate(zip(b["index"], res["answers"])):
                r = data.rows[i]
                row = {"qid": r["qid"], "split": split, "question": r["question"], "answer": r["answer"], "prediction": p,
                       "correct": strict_correct(p, r["answer"]), "closed": data.closed(i),
                       "answer_type": r["answer_type"], "content_type": r["content_type"], "triple": r["triple"]}
                if cite:
                    row["cited_units"] = torch.nonzero(res["cited"][j]).squeeze(-1).tolist()
                rows.append(row)
    if out_path:
        out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return asdict(strict_accuracy([r["prediction"] for r in rows], [r["answer"] for r in rows], [r["closed"] for r in rows]))


def optimizer(model, cfg, n_train: int):
    """AdamW with a higher learning rate on the selector; the pretrained region scorer stays frozen."""
    from transformers import get_cosine_schedule_with_warmup

    trains = [(n, p) for n, p in model.named_parameters() if p.requires_grad and not n.startswith("region_scorer.")]
    selector = [p for n, p in trains if n.startswith(SELECTOR)]
    rest = [p for n, p in trains if not n.startswith(SELECTOR)]
    groups = [{"params": rest, "lr": cfg.lr}] + ([{"params": selector, "lr": cfg.selector_lr}] if selector else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = (n_train + cfg.batch_size - 1) // cfg.batch_size * cfg.epochs
    return opt, get_cosine_schedule_with_warmup(opt, int(cfg.warmup_frac * steps), steps), selector + rest


def train(args, cfg, model, data, collate, eval_collate, train_idx, val_idx, amp, out) -> None:
    opt, sched, params = optimizer(model, cfg, len(train_idx))
    rng = random.Random(args.seed)
    best, bad, history = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, sums, n = time.time(), {}, 0
        for k, b in enumerate(batches(train_idx, cfg.batch_size, collate, shuffle=True, rng=rng), 1):
            with amp():
                losses = model(to_device(b, args.device))
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            for key, v in losses.items():
                sums[key] = sums.get(key, 0.0) + float(v.detach())
            n += 1
            if k % cfg.log_every == 0:
                means = {key: round(v / n, 4) for key, v in sums.items()}
                print(json.dumps({"epoch": epoch, "batch": k, **means}), flush=True)
        val = evaluate(model, data, val_idx, eval_collate, args.eval_batch_size, args.device, amp)["avg"]
        rec = {"epoch": epoch, **{f"train_{key}": round(v / max(n, 1), 4) for key, v in sums.items()},
               "val_avg": round(val, 2), "seconds": round(time.time() - t0, 1), "peak_gpu_gb": peak_gpu_gb(args.device)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if val > best:
            best, bad = val, 0
            torch.save(trainable_state(model), out / "ckpt.pt")
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stop: no improvement for {cfg.patience} epochs", flush=True)
                break
    write_json(out / "history.json", history)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("teacher", "cite"), required=True)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--teacher", type=Path, help="CITE: the teacher run it starts from and is distilled from")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--eval-batch-size", default=16, type=int)
    ap.add_argument("--out", type=Path)
    add_runtime_args(ap, VL.batch_size, training=True)
    args = ap.parse_args()
    cite = args.model == "cite"
    if cite and not args.teacher:
        raise SystemExit("--model cite needs --teacher")
    amp = setup(args)
    seed_everything(args.seed)
    cfg = replace(VL, epochs=args.epochs or (VL.cite_epochs if cite else VL.epochs), batch_size=args.batch_size)
    data = PoolData(args.pools)
    out = args.out or MODELS / f"vl-{args.model}_{data.dataset}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    backbone, proc = load_backbone(args.backbone, cfg, args.tiny)
    model = (VLCite(backbone, proc, data.dims, len(data.answer_vocab), data.layout, cfg) if cite
             else VLTeacher(backbone, proc, data.layout, cfg))
    model = float_trainable(model.to(args.device))
    teacher_cache = relevance = None
    if cite:
        print(f"warm start: {load_adapter(model, args.teacher / 'ckpt.pt')} adapter tensors from {args.teacher}")
        teacher_cache = torch.load(args.teacher / "teacher_topk.pt")
        relevance = center_saliency(torch.load(args.teacher / "cell_saliency.pt"),
                                    [data.rows[i]["qid"] for i in data.split("train")])
    collate = VLCollator(data, cfg, args.image_root, teacher_cache, seed=args.seed, relevance=relevance)
    eval_collate = VLCollator(data, cfg, args.image_root, seed=args.seed)
    train_idx, val_idx, test_idx = (data.split(s)[: args.limit] for s in ("train", "val", "test"))
    run = {"model_kind": f"vl-{args.model}", "pools": str(args.pools), "backbone": "tiny" if args.tiny else args.backbone,
           "seed": args.seed, "vl": asdict(cfg), "teacher": str(args.teacher) if cite else None, "limit": args.limit}
    if cite:
        run["region_scorer_pretraining"] = pretrain_region_scorer(model.region_scorer, data, relevance, train_idx, val_idx,
                                                                  cfg, args.device, args.seed)
    write_json(out / "run.json", run)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"vl-{args.model} on {data.dataset}: {len(train_idx)} / {len(val_idx)} / {len(test_idx)} questions, "
          f"{n_params / 1e6:.1f}M trainable parameters, device {args.device}")

    train(args, cfg, model, data, collate, eval_collate, train_idx, val_idx, amp, out)
    load_trainable_state(model, torch.load(out / "ckpt.pt", map_location=args.device))
    splits = {"val": val_idx, "test": test_idx, **({"train": train_idx} if cite else {})}
    metrics = {s: evaluate(model, data, idx, eval_collate, args.eval_batch_size, args.device, amp, s,
                           out / f"predictions_{s}.jsonl") for s, idx in splits.items()}
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=1), flush=True)

    if not cite:
        model.eval()
        cache = {}
        with torch.no_grad(), amp():
            for idx in (train_idx, val_idx):
                for b in batches(idx, args.eval_batch_size, eval_collate):
                    for i, t in zip(b["index"], model.answer_topk(to_device(b, args.device), cfg.kd_topk)):
                        cache[data.rows[i]["qid"]] = t
        torch.save(cache, out / "teacher_topk.pt")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
