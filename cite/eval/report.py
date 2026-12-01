"""Scores shared by the pursuit's and the baseline's evaluation, from prediction and rollout files."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import EVAL
from ..data.kg import fact_supports
from ..data.slake import load_slake_mask_names, slake_target
from ..units import UnitLayout
from .accuracy import Accuracy, strict_accuracy, strict_norm
from .deferral import LTTResult, learn_then_test_adaptive, threshold_grid
from .plausibility import region_iou, target_from_mask


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def read_predictions(path: Path) -> dict:
    return {str(r["qid"]): r for r in read_jsonl(path)}


def accuracy(rows) -> Accuracy:
    return strict_accuracy([r["prediction"] for r in rows], [r["answer"] for r in rows], [r["closed"] for r in rows])


def accuracy_by_type(rows) -> dict:
    out = defaultdict(lambda: [0, 0])
    for r in rows:
        k = f"{r['content_type']} ({'closed' if r['closed'] else 'open'})"
        out[k][0] += r["correct"]
        out[k][1] += 1
    return {k: {"acc": round(100 * c / n, 1), "n": n} for k, (c, n) in sorted(out.items())}


def unit_masks(rows, n_units: int) -> np.ndarray:
    m = np.zeros((len(rows), n_units), dtype=bool)
    for i, r in enumerate(rows):
        m[i, r["cited_units"]] = True
    return m


def plausibility(predictions: dict, pools: dict, layout: UnitLayout, slake_root: Path, seed: int = 0) -> dict:
    names = load_slake_mask_names(slake_root)
    rows = {str(r["qid"]): r for r in pools["questions"]}
    facts = pools["facts"]
    rng = np.random.default_rng(seed)
    res = defaultdict(list)
    for qid, p in predictions.items():
        r = rows[qid]
        cited = np.array(p["cited_units"], dtype=int)
        cells = np.zeros(layout.n_regions, dtype=bool)
        cells[cited[cited < layout.n_regions]] = True
        _, mask = slake_target(slake_root, r["image_id"], r["question"] + " " + r["answer"], names)
        if mask is not None and cells.any():
            t = target_from_mask(mask, layout.grid)
            res["iou"].append(region_iou(cells, t))
            res["any_hit"].append(bool(np.any(t.coverage[cells] > 0)))
            res["any_hit_25"].append(bool(np.any(t.coverage[cells] >= EVAL.hit_coverage)))
            draws = np.argsort(rng.random((EVAL.chance_draws, layout.n_regions)), axis=1)[:, : int(cells.sum())]
            cov, area = t.coverage[draws], t.cell_area[draws]
            inter = (cov * area).sum(1)
            res["chance_iou"].append(float(np.mean(inter / (t.area + area.sum(1) - inter))))
            res["chance_any_hit"].append(float(np.mean((cov > 0).any(1))))
            res["chance_any_hit_25"].append(float(np.mean((cov >= EVAL.hit_coverage).any(1))))
        if r["triple"]:
            supports = [fact_supports(facts[c["fact"]], tuple(r["triple"]), r["answer"]) for c in r["concepts"]]
            if any(supports):
                shown = [u - layout.concepts.start for u in cited if layout.concepts.start <= u < layout.concepts.stop]
                res["concept_precision_at_2"].append(sum(supports[j] for j in shown) / 2)
                res["concept_hit"].append(any(supports[j] for j in shown))
        shown = [u - layout.cases.start for u in cited if u >= layout.cases.start]
        labels = {strict_norm(l) for j in shown for l in r["cases"][j]["labels"]}
        res["case_relevance"].append(strict_norm(r["answer"]) in labels)
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    out["n_with_target"] = len(res["iou"])
    out["n_knowledge_with_supporting_fact"] = len(res["concept_hit"])
    out["pass"] = bool(out.get("iou", 0) > out.get("chance_iou", 1)
                       and out.get("any_hit_25", 0) > out.get("chance_any_hit_25", 1))
    return out


# ---------------------------------------------------------------- pursuit rollouts


def rollout_arrays(rows):
    """([N, rounds] p(answer | card), [N, rounds] correct)."""
    p = np.array([[np.exp(r["lp"]) for r in q["rounds"]] for q in rows])
    ok = np.array([[r["correct"] for r in q["rounds"]] for q in rows], dtype=bool)
    return p, ok


def stopping(run_dir: Path, policy: str):
    rollouts = {s: read_jsonl(run_dir / f"rollouts_{policy}_{s}.jsonl") for s in ("train", "val", "test")}
    probs, correct = {}, {}
    for s, rows in rollouts.items():
        probs[s], correct[s] = rollout_arrays(rows)
    grid = threshold_grid(probs["train"].max(1), len(rollouts["val"]))
    ltt: LTTResult = learn_then_test_adaptive(probs["val"], correct["val"], grid)
    return rollouts, probs, correct, grid, ltt


def answered_at(rows, stop):
    """Each question's answer row: its stopping round, or the last round where it would defer."""
    return [q["rounds"][t if t >= 0 else -1] for q, t in zip(rows, stop)]


def as_predictions(rows, rounds) -> dict:
    return {str(q["qid"]): {**{k: q[k] for k in ("qid", "answer", "closed", "content_type", "triple")},
                            "prediction": a["answer"], "correct": a["correct"],
                            "cited_units": sorted(a["cells"] + q["facts_cases"])} for q, a in zip(rows, rounds)}
