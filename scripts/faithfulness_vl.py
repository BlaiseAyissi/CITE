"""Are one-shot CITE's citations faithful, compared with post-hoc attributions on the teacher? (GPU)

    python -m scripts.faithfulness_vl --teacher runs/models/vl-teacher_slake_s42 --cite runs/models/vl-cite_slake_s42 \
        --pools runs/pools/slake

Probabilities are of each model's own deployed test answer. Writes reports/faithfulness_vl_<dataset>_s<seed>.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cite.config import FAITHFULNESS, VL
from cite.eval import change_rate, cited_faithfulness, erasure_curves, spearman_rows, swap_donors
from cite.eval.accuracy import strict_norm
from cite.eval.report import read_predictions
from cite.vl import PoolData, VLCollator, to_device
from cite.vl.runtime import REPORTS, add_runtime_args, open_baseline, setup, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, type=Path)
    ap.add_argument("--cite", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    add_runtime_args(ap, FAITHFULNESS.vl_batch_size)
    args = ap.parse_args()
    amp = setup(args)
    bs = args.batch_size

    data = PoolData(args.pools)
    lay = data.layout
    R = lay.n_regions
    idx = data.split("test")[: args.limit]
    n = len(idx)
    item = np.arange(n)
    collate = VLCollator(data, image_root=args.image_root)
    report = {"dataset": data.dataset, "n": n, "ks": list(FAITHFULNESS.aopc_ks), "region_ks": list(FAITHFULNESS.region_ks)}

    def batch_of(ids):
        return to_device(collate([idx[i] for i in ids]), args.device)

    def chunks():
        return (range(a, min(a + bs, n)) for a in range(0, n, bs))

    def answers_of(run_dir):
        p = read_predictions(run_dir / "predictions_test.jsonl")
        return [p[str(data.rows[i]["qid"])]["prediction"] for i in idx]

    # ---------------------------------------------------------------- one-shot CITE
    cite, run = open_baseline(args.cite, data, args.device, args.backbone)
    preds = answers_of(args.cite)

    def cite_prob(ids, keep):
        with torch.no_grad(), amp():
            lp = cite.answer_logprob(batch_of(ids), torch.from_numpy(np.asarray(keep, dtype=bool)), [preds[i] for i in ids])
        return np.exp(lp.float().cpu().numpy())

    def gate_scores():
        with torch.no_grad(), amp():
            return torch.cat([cite.selector(batch_of(ids))[0].float().cpu() for ids in chunks()]).numpy()

    gate = gate_scores()
    avail = np.isfinite(gate)
    cited = cite.gate.select(torch.from_numpy(gate), torch.from_numpy(avail)).numpy()
    cf = cited_faithfulness(cite_prob, item, cited, avail, batch_size=bs)
    curves = erasure_curves(cite_prob, item, np.where(avail, gate + 1e3 * cited, -np.inf), FAITHFULNESS.aopc_ks, avail,
                            batch_size=bs)
    report["cite"] = {"n_cited": float(cited.sum(1).mean()), "p_cited": float(cf.p_cited.mean()),
                      "p_uncited": float(cf.p_uncited.mean()), "sufficiency_cited": float(cf.sufficiency.mean()),
                      "comprehensiveness_cited": float(cf.comprehensiveness.mean()), **curves.report()}

    def cite_cells_prob(ids, keep_cells):  # cells vary; the cited facts and cases stay as cited
        keep = cited[ids].copy()
        keep[:, lay.regions] = keep_cells
        return cite_prob(ids, keep)

    cells_avail = avail[:, lay.regions]
    report["cite_cells"] = erasure_curves(cite_cells_prob, item, np.where(cells_avail, gate[:, lay.regions], -np.inf),
                                          FAITHFULNESS.region_ks, cells_avail, batch_size=bs).report()

    donors = swap_donors([data.rows[i]["image_id"] for i in idx], seed=0, groups=[data.rows[i]["content_type"] for i in idx])
    swapped = list(preds)
    for ids in chunks():
        rows = [r for r in ids if donors[r] >= 0]
        if not rows:
            continue
        b, d = collate([idx[r] for r in rows]), collate([idx[donors[r]] for r in rows])
        keep = torch.from_numpy(cited[rows])
        for key in ("query_images", "facts", "case_images", "case_labels"):
            b[key] = d[key]
        b["avail"] = b["avail"] & (d["avail"] | ~keep)  # a cited slot must exist in the donor too
        with amp():
            out = cite.predict(to_device(b, args.device), read=keep)
        for r, s in zip(rows, out["answers"]):
            swapped[r] = s
    valid = donors >= 0
    report["cite"]["content_swap_change_rate"] = change_rate([strict_norm(p) for p in preds],
                                                             [strict_norm(s) for s in swapped], valid)
    report["cite"]["content_swap_n"] = int(valid.sum())

    heads = [cite.gate.score, cite.region_scorer.mlp[-1]]
    with torch.no_grad():
        saved = [h.weight.clone() for h in heads]
        for h, w in zip(heads, saved):
            torch.nn.init.normal_(h.weight, std=float(w.std()) or VL.gate_init_std)
        randomized = gate_scores()
        for h, w in zip(heads, saved):
            h.weight.copy_(w)
    report["cite"]["gate_randomization_spearman"] = float(np.nanmean(
        spearman_rows(np.where(avail, gate, 0), np.where(avail, randomized, 0))))
    del cite
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- post-hoc attributions on the teacher
    teacher, _ = open_baseline(args.teacher, data, args.device, args.backbone)
    t_preds = answers_of(args.teacher)

    def teacher_prob(ids, keep_cells):
        with torch.no_grad(), amp():
            lp = teacher.answer_logprob(batch_of(ids), [t_preds[i] for i in ids],
                                        keep_regions=torch.from_numpy(np.asarray(keep_cells, dtype=bool)))
        return np.exp(lp.float().cpu().numpy())

    def log_prob(keep):
        p = np.concatenate([teacher_prob(item[ids.start : ids.stop], keep[ids.start : ids.stop]) for ids in chunks()])
        return np.log(np.maximum(p, 1e-30))

    all_cells = np.ones((n, R), dtype=bool)
    log_full = log_prob(all_cells)
    occlusion = np.zeros((n, R))
    for c in range(R):
        keep = all_cells.copy()
        keep[:, c] = False
        occlusion[:, c] = log_full - log_prob(keep)
    saliency = []
    for ids in chunks():
        with amp():
            saliency.append(teacher.cell_saliency(batch_of(ids), [t_preds[i] for i in ids]).float())
    baselines = {"teacher_occlusion": occlusion, "teacher_attention": torch.cat(saliency).numpy(),
                 "teacher_random": np.random.default_rng(0).random((n, R))}
    for name, scores in baselines.items():
        report[name] = erasure_curves(teacher_prob, item, scores, FAITHFULNESS.region_ks, all_cells,
                                      batch_size=bs).report()

    c = report["cite_cells"]

    def beats(others):
        return bool(c["aopc_sufficiency"] < min(x["aopc_sufficiency"] for x in others)
                    and c["aopc_comprehensiveness"] > max(x["aopc_comprehensiveness"] for x in others))

    report["pass_vs_occlusion"] = beats([report["teacher_occlusion"]])
    report["pass_vs_best_posthoc"] = beats([report["teacher_occlusion"], report["teacher_attention"]])
    out = args.out or REPORTS / f"faithfulness_vl_{data.dataset}_s{run['seed']}.json"
    write_json(out, report)
    for name in ("cite", "cite_cells", *baselines):
        y = report[name]
        print(f"{name:18s} AOPC sufficiency {y['aopc_sufficiency']:.3f}, "
              f"comprehensiveness {y['aopc_comprehensiveness']:.3f}")
    print(f"content swap changes {100 * report['cite']['content_swap_change_rate']:.1f}% of answers")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
