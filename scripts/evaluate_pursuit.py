"""Score a rolled-out pursuit (CPU only).

    python -m scripts.evaluate_pursuit --run runs/models/vl-pursuit_slake_s42 --pools runs/pools/slake_ov \
        --teacher runs/models/vl-teacher_slake_s42 --cite runs/models/vl-cite_slake_s42 \
        --policy occlusion --slake-root data/slake/Slake1.0

H4  adaptive stopping by Learn-then-Test: coverage, selective error, cells read, the bound's test
H1  every question answered, at its stopping round or the last one: accuracy against the teacher and one-shot CITE
H2  leakage: what the pattern on the card adds to a probe that reads the question and the overview
H3  SLAKE: shown cells against expert masks

Writes reports/pursuit_<dataset>_s<seed>_<policy>.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cite.config import EVAL, PURSUIT
from cite.eval import (adaptive_counts, guarantee_test, leakage_probe, mcnemar_exact, noninferiority_power,
                       paired_bootstrap_avg_ci, stop_rounds)
from cite.eval.accuracy import strict_norm
from cite.eval.report import (accuracy, accuracy_by_type, answered_at, as_predictions, plausibility, read_predictions,
                              stopping, unit_masks)
from cite.pools import load_pools
from cite.units import UnitLayout
from cite.vl.runtime import REPORTS, read_json, write_json


def paired(a: dict, b: dict) -> dict:
    """a minus b on the questions both answered."""
    q = sorted(set(a) & set(b))
    ca, cb = [a[k]["correct"] for k in q], [b[k]["correct"] for k in q]
    ci = paired_bootstrap_avg_ci(ca, cb, [a[k]["closed"] for k in q])
    return {"n": len(q), "diff": round(100 * ci.diff, 2), "ci95": [round(100 * ci.low, 2), round(100 * ci.high, 2)],
            "mcnemar": vars(mcnemar_exact(ca, cb)), "pass_margin": bool(100 * ci.low > -EVAL.h1_margin),
            "power": vars(noninferiority_power(100 * ci.low, 100 * ci.high, EVAL.h1_margin, len(q)))}


def deferral(probs, correct, grid, ltt, stop, n_val: int, k: int) -> dict:
    answered = stop >= 0
    n_ans = int(answered.sum())
    n_err = int((~correct["test"][np.arange(len(stop)), np.maximum(stop, 0)][answered]).sum())
    error = n_err / n_ans if n_ans else float("nan")
    bound = guarantee_test(n_err, n_ans, ltt.alpha)
    best = np.quantile(probs["test"].max(1), np.linspace(0, 1, 101))
    thresholds = np.unique(np.concatenate([grid[np.isfinite(grid)], best]))[::-1]
    a, e = adaptive_counts(probs["test"], correct["test"], thresholds)
    return {"alpha": ltt.alpha, "delta": ltt.delta, "threshold": ltt.threshold,
            "calibration": {"n": n_val, "coverage": ltt.calibration_coverage,
                            "selective_error": ltt.calibration_selective_error, "hypotheses_rejected": ltt.n_rejected},
            "test": {"n": len(stop), "answered": n_ans, "coverage": n_ans / len(stop), "selective_error": error,
                     "mean_cells_when_answered": float((stop[answered] * k).mean()) if n_ans else None,
                     "stop_round_counts": {str(t): int((stop == t).sum()) for t in range(-1, probs["test"].shape[1])}},
            "pass": bool(n_ans > 0 and error <= ltt.alpha),
            "guarantee_test": vars(bound), "pass_guarantee": bool(n_ans > 0 and not bound.breach),
            "curve": {"coverage": (a / len(stop)).round(4).tolist(),
                      "selective_error": np.where(a > 0, e / np.maximum(a, 1), 0).round(4).tolist()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path, help="the overview pools the run used")
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--cite", type=Path, help="a one-shot CITE run, for comparison")
    ap.add_argument("--policy", default="occlusion")
    ap.add_argument("--slake-root", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    run = read_json(args.run / "run.json")
    pools = load_pools(args.pools)
    layout = UnitLayout.from_meta(pools["meta"])
    dataset = pools["questions"][0]["dataset"]
    k = int((run.get("pursuit") or {}).get("cells_per_round", PURSUIT.cells_per_round))
    rollouts, probs, correct, grid, ltt = stopping(args.run, args.policy)
    test = rollouts["test"]
    stop = stop_rounds(probs["test"], ltt.threshold)
    h4 = deferral(probs, correct, grid, ltt, stop, len(rollouts["val"]), k)

    forced = as_predictions(test, answered_at(test, stop))
    teacher = read_predictions(args.teacher / "predictions_test.jsonl")
    acc = accuracy(list(forced.values()))
    h1 = {"pursuit": vars(acc), "teacher": vars(accuracy([teacher[q] for q in forced if q in teacher])),
          "pursuit_minus_teacher": paired(forced, teacher), "by_type": accuracy_by_type(list(forced.values())),
          "mean_cells": float(np.mean([len(v["cited_units"]) - len(q["facts_cases"])
                                       for v, q in zip(forced.values(), test)])),
          "avg_by_round": {}}
    for t in range(probs["test"].shape[1]):
        at = as_predictions(test, [q["rounds"][t] for q in test])
        h1["avg_by_round"][str(t)] = {"cells": t * k, "avg": round(accuracy(list(at.values())).avg, 2)}
    if args.cite:
        cite = read_predictions(args.cite / "predictions_test.jsonl")
        h1["one_shot_cite"] = vars(accuracy([cite[q] for q in forced if q in cite]))
        h1["pursuit_minus_one_shot_cite"] = paired(forced, cite)

    row_of = {str(q["qid"]): i for i, q in enumerate(pools["questions"])}
    context = np.hstack([np.asarray(pools["question_emb"], float),
                         np.asarray(pools["image_emb"], float)[[q["image_index"] for q in pools["questions"]]]])
    train = as_predictions(rollouts["train"], answered_at(rollouts["train"], stop_rounds(probs["train"], ltt.threshold)))

    def probe_inputs(preds):
        rows = list(preds.values())
        answers = [strict_norm(v["answer"]) for v in rows]
        return unit_masks(rows, layout.n_units), answers, context[[row_of[q] for q in preds]]

    (m_tr, y_tr, c_tr), (m_te, y_te, c_te) = probe_inputs(train), probe_inputs(forced)
    leak = leakage_probe(m_tr, y_tr, m_te, y_te, type_ids=layout.type_ids(), train_context=c_tr, test_context=c_te)
    report = {"dataset": dataset, "seed": run["seed"], "policy": args.policy, "run": str(args.run),
              "pursuit": run.get("pursuit"), "H4_deferral": h4, "H1_accuracy": h1,
              "H2_leakage": {**vars(leak), "excess": leak.excess, "excess_over_context": leak.excess_over_context,
                             "context": "question embedding + overview image embedding", "n_train": len(train)}}
    if args.slake_root and dataset == "slake":
        report["H3_plausibility"] = plausibility(forced, pools, layout, args.slake_root)
    out = args.out or REPORTS / f"pursuit_{dataset}_s{run['seed']}_{args.policy}.json"
    write_json(out, report)

    d, t, g = h1["pursuit_minus_teacher"], h4["test"], h4["guarantee_test"]
    print(f"{dataset} seed {run['seed']}, policy {args.policy}: Avg {acc.avg:.1f} (open {acc.open:.1f}, "
          f"closed {acc.closed:.1f}), teacher {h1['teacher']['avg']:.1f}"
          + (f", one-shot CITE {h1['one_shot_cite']['avg']:.1f}" if args.cite else ""))
    print(f"H1  pursuit - teacher {d['diff']:+.2f} (95% CI {d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f}), "
          f"within {EVAL.h1_margin}: {d['pass_margin']}")
    print(f"H4  answers {100 * t['coverage']:.1f}% at {100 * t['selective_error']:.1f}% error, "
          f"{t['mean_cells_when_answered'] or 0:.2f} cells each; bound broken: {g['breach']} (p = {g['p_breach']:.3f})")
    print(f"H2  leakage {100 * leak.excess_over_context:+.1f} points")
    if "H3_plausibility" in report:
        p = report["H3_plausibility"]
        print(f"H3  IoU {p['iou']:.3f} against {p['chance_iou']:.3f} by chance ({p['n_with_target']} questions)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
