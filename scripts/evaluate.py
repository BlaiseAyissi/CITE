"""Score one-shot CITE from its prediction files (CPU only).

    python -m scripts.evaluate --teacher runs/models/vl-teacher_slake_s42 --cite runs/models/vl-cite_slake_s42 \
        --pools runs/pools/slake --slake-root data/slake/Slake1.0

H1 accuracy against the teacher, H4 deferral by Learn-then-Test on p(answer | cited units), H2 leakage of the citation
pattern beyond the question, H3 (SLAKE) cited cells against expert masks. Writes reports/eval_<dataset>_s<seed>.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cite.config import DEFERRAL, EVAL
from cite.eval import (aurc, coverage_at_error, expected_calibration_error, guarantee_test, leakage_probe, learn_then_test,
                       mcnemar_exact, noninferiority_power, paired_bootstrap_avg_ci, risk_coverage_curve,
                       selective_metrics, threshold_grid)
from cite.eval.accuracy import strict_norm
from cite.eval.report import accuracy, accuracy_by_type, plausibility, read_predictions, unit_masks
from cite.pools import load_pools
from cite.units import UnitLayout
from cite.vl.runtime import REPORTS, read_json, write_json


def h1(teacher: dict, cite: dict) -> dict:
    qids = sorted(set(teacher) & set(cite))
    t, c = [teacher[q] for q in qids], [cite[q] for q in qids]
    ct, cc = [r["correct"] for r in t], [r["correct"] for r in c]
    ci = paired_bootstrap_avg_ci(cc, ct, [r["closed"] for r in c])
    return {"n": len(qids), "teacher": vars(accuracy(t)), "cite": vars(accuracy(c)),
            "cite_minus_teacher_avg": {"diff": round(100 * ci.diff, 2),
                                       "ci95": [round(100 * ci.low, 2), round(100 * ci.high, 2)]},
            "mcnemar": vars(mcnemar_exact(cc, ct)), "pass_vs_teacher": bool(100 * ci.low > -EVAL.h1_margin),
            "power_vs_teacher": vars(noninferiority_power(100 * ci.low, 100 * ci.high, EVAL.h1_margin, len(qids))),
            "by_type": {"teacher": accuracy_by_type(t), "cite": accuracy_by_type(c)}}


def h4(preds: dict, scores: dict) -> dict:
    """preds and scores: {split: {qid: row}}."""
    p = {s: np.array([float(np.exp(scores[s][q]["lp"])) for q in preds[s]]) for s in preds}
    ok = {s: np.array([r["correct"] for r in preds[s].values()], dtype=bool) for s in preds}
    ltt = learn_then_test(p["val"], ok["val"], threshold_grid(p["train"], len(preds["val"])))
    sel = selective_metrics(p["test"], ok["test"], ltt.threshold)
    bound = guarantee_test(int(np.sum((p["test"] >= ltt.threshold) & ~ok["test"])), sel.answered, ltt.alpha)
    rc = risk_coverage_curve(p["test"], ok["test"])
    n = len(rc.coverage)
    keep = np.unique(np.linspace(0, n - 1, min(EVAL.curve_points, n)).round().astype(int))
    return {"score": "answer_prob", "alpha": ltt.alpha, "delta": ltt.delta, "threshold": ltt.threshold,
            "calibration": {"n": len(preds["val"]), "coverage": ltt.calibration_coverage,
                            "selective_error": ltt.calibration_selective_error, "hypotheses_rejected": ltt.n_rejected},
            "test": {"coverage": sel.coverage, "selective_error": sel.selective_error, "answered": sel.answered,
                     "n": sel.total},
            "test_accuracy_all": float(ok["test"].mean()), "aurc": aurc(p["test"], ok["test"]),
            "coverage_at_alpha_after_the_fact": coverage_at_error(p["test"], ok["test"], DEFERRAL.alpha),
            "ece": expected_calibration_error(p["test"], ok["test"]),
            "pass": bool(sel.answered > 0 and sel.selective_error <= ltt.alpha),
            "guarantee_test": vars(bound), "pass_guarantee": bool(sel.answered > 0 and not bound.breach),
            "curve": {"coverage": rc.coverage[keep].round(4).tolist(),
                      "selective_error": rc.selective_error[keep].round(4).tolist()}}


def leakage(train: dict, test: dict, layout: UnitLayout, pools: dict) -> dict:
    row = {str(r["qid"]): i for i, r in enumerate(pools["questions"])}
    q = np.asarray(pools["question_emb"], dtype=float)

    def probe_inputs(preds):
        rows = list(preds.values())
        context = q[[row[str(r["qid"])] for r in rows]]
        return unit_masks(rows, layout.n_units), [strict_norm(r["answer"]) for r in rows], context

    (m_tr, y_tr, c_tr), (m_te, y_te, c_te) = probe_inputs(train), probe_inputs(test)
    res = leakage_probe(m_tr, y_tr, m_te, y_te, type_ids=layout.type_ids(), train_context=c_tr, test_context=c_te)
    return {**vars(res), "excess": res.excess, "excess_over_context": res.excess_over_context}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--cite", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--slake-root", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    pools = load_pools(args.pools)
    layout = UnitLayout.from_meta(pools["meta"])
    dataset = pools["questions"][0]["dataset"]
    seed = read_json(args.cite / "run.json")["seed"]
    splits = ("train", "val", "test")
    preds = {s: read_predictions(args.cite / f"predictions_{s}.jsonl") for s in splits}
    scores = {s: read_predictions(args.cite / f"deferral_scores_{s}.jsonl") for s in splits}
    report = {"dataset": dataset, "seed": seed, "teacher_run": str(args.teacher), "cite_run": str(args.cite),
              "H1_accuracy": h1(read_predictions(args.teacher / "predictions_test.jsonl"), preds["test"]),
              "H4_deferral": h4(preds, scores), "H2_leakage": leakage(preds["train"], preds["test"], layout, pools)}
    if args.slake_root and dataset == "slake":
        report["H3_plausibility"] = plausibility(preds["test"], pools, layout, args.slake_root)
    out = args.out or REPORTS / f"eval_{dataset}_s{seed}.json"
    write_json(out, report)

    a, h = report["H1_accuracy"], report["H4_deferral"]
    print(f"{dataset} seed {seed}: one-shot CITE Avg {a['cite']['avg']:.1f}, teacher {a['teacher']['avg']:.1f} "
          f"({a['cite_minus_teacher_avg']['diff']:+.2f})")
    print(f"H4  answers {100 * h['test']['coverage']:.1f}% at {100 * h['test']['selective_error']:.1f}% error")
    print(f"H2  leakage {100 * report['H2_leakage']['excess_over_context']:+.1f} points")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
