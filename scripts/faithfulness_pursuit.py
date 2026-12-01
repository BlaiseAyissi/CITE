"""Is each answer's evidence card faithful? (GPU)

    python -m scripts.faithfulness_pursuit --run runs/models/vl-pursuit_slake_s42 --pools runs/pools/slake_ov \
        --policy occlusion

Probabilities are of the deployed answer: the one at the stopping round, or at the last round where the pursuit defers.

replay  every recorded round re-read from its card alone (exact with the rollout's batch size on an unshared GPU)
card    sufficiency and comprehensiveness of the card, and of its cells alone
cells   erasure curves over the 49 cells: the pursuit's order, the reader's full-image occlusion (post hoc), random
swap    the card's layout with another image's content: the share of answers that change
sanity  rank correlation with a randomized look policy

Writes reports/faithfulness_pursuit_<dataset>_s<seed>_<policy>.json.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from cite.config import FAITHFULNESS, PURSUIT, VL
from cite.eval import (CitedFaithfulness, change_rate, cited_faithfulness, erasure_curves, spearman_rows, stop_rounds,
                       swap_donors)
from cite.eval.accuracy import strict_norm
from cite.eval.report import stopping
from cite.vl import PoolData, PursuitPolicy, VLCollator, reveal_order, to_device
from cite.vl.runtime import REPORTS, add_runtime_args, open_pursuit, setup, write_json


def card_summary(f: CitedFaithfulness, rows: np.ndarray) -> dict:
    def mean(x):
        return float(np.mean(x[rows])) if rows.any() else None

    return {"n": int(rows.sum()), "p_all": mean(f.p_full), "p_card": mean(f.p_cited), "p_rest": mean(f.p_uncited),
            "sufficiency": mean(f.sufficiency), "comprehensiveness": mean(f.comprehensiveness)}


def randomized_policies(model, seed: int, device: str) -> dict:
    """The look policy with its output layer re-drawn, and a freshly initialized one."""
    torch.manual_seed(seed)
    output = copy.deepcopy(model.policy).requires_grad_(False)
    w = output.mlp[-1].weight
    torch.nn.init.normal_(w, std=float(w.std()) or PURSUIT.policy_init_std)
    fresh = PursuitPolicy(model.policy.cell[0].normalized_shape[0], model.layout.n_regions, model.pcfg.policy_dim,
                          model.pcfg.policy_init_std).to(device).requires_grad_(False)
    return {"output_layer": output, "whole_policy": fresh}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--pools", required=True, type=Path)
    ap.add_argument("--policy", default="occlusion")
    ap.add_argument("--out", type=Path)
    add_runtime_args(ap, 16)
    args = ap.parse_args()
    amp = setup(args)
    t0, bs = time.time(), args.batch_size

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    data = PoolData(args.pools)
    lay = data.layout
    R = lay.n_regions
    model, run = open_pursuit(args.run, data, args.device, args.policy, args.backbone)
    collate = VLCollator(data, VL, args.image_root, overview_scale=run.get("overview_scale", PURSUIT.overview_scale))

    # the deployed answers and cards
    rollouts, probs_r, _, _, ltt = stopping(args.run, args.policy)
    rows = rollouts["test"][: args.limit]
    n = len(rows)
    stop = stop_rounds(probs_r["test"][:n], ltt.threshold)
    T = len(rows[0]["rounds"]) - 1
    of_qid = {str(data.rows[i]["qid"]): i for i in data.split("test")}
    idx = [of_qid[str(q["qid"])] for q in rows]
    item = np.arange(n)
    deployed = np.where(stop >= 0, stop, T)
    answers = [q["rounds"][d]["answer"] for q, d in zip(rows, deployed)]
    facts_case = np.zeros((n, lay.n_units), dtype=bool)
    cells = np.zeros((n, lay.n_units), dtype=bool)
    for i, (q, d) in enumerate(zip(rows, deployed)):
        facts_case[i, q["facts_cases"]] = True
        cells[i, q["rounds"][d]["cells"]] = True
    avail = facts_case.copy()
    avail[:, lay.regions] = True
    has_cells, answered = cells.any(1), stop >= 0
    report = {"dataset": data.dataset, "seed": run["seed"], "policy": args.policy, "run": str(args.run), "n": n,
              "lambda": ltt.threshold, "answered": int(answered.sum()), "mean_cells": float(cells.sum(1).mean()),
              "region_ks": list(FAITHFULNESS.region_ks), "batch_size": bs}
    log(f"{n} test questions, lambda {ltt.threshold:.3f}, {int(answered.sum())} answered, "
        f"{int(has_cells.sum())} with a cell")

    def batch_of(ids):
        return to_device(collate([idx[i] for i in ids]), args.device)

    def prob(ids, keep):
        with amp():
            lp = model.unit_logprob(batch_of(ids), torch.from_numpy(np.asarray(keep, dtype=bool)), [answers[i] for i in ids])
        return np.exp(lp.float().cpu().numpy())

    def prob_cells(ids, keep_cells):  # the cells vary; the facts and case stay as on the card
        keep = facts_case[ids].copy()
        keep[:, lay.regions] = keep_cells
        return prob(ids, keep)

    def all_probs(fn, keep):
        return np.concatenate([fn(item[a : a + bs], keep[a : a + bs]) for a in range(0, n, bs)])

    # replay, the pursuit's own cell order, and the randomized policies' first-round scores
    policies = randomized_policies(model, run["seed"], args.device)
    lp_diff, reveal_ok, answer_ok, s0 = [], [], [], []
    s0_rand = {name: [] for name in policies}
    order = np.zeros((n, R))
    for a in range(0, n, bs):
        ids = list(range(a, min(a + bs, n)))
        b = batch_of(ids)
        shown = [[rows[i]["rounds"][t]["cells"] for i in ids] for t in range(T + 1)]
        with amp():
            replayed = model.replay(b, shown, [[rows[i]["rounds"][t]["answer"] for i in ids] for t in range(T + 1)])
            for name, pol in policies.items():
                first = replayed[0]
                s0_rand[name].append(pol(first["cell_h"], first["last_h"], first["revealed"]).float().cpu())
            regenerated = model.answer(b, torch.from_numpy(cells[ids][:, lay.regions]))
        s0.append(replayed[0]["scores"])
        for j, i in enumerate(ids):
            for t in range(T + 1):
                lp_diff.append(abs(float(replayed[t]["lp"][j]) - rows[i]["rounds"][t]["lp"]))
                if t < T:
                    new = set(shown[t + 1][j]) - set(shown[t][j])
                    reveal_ok.append(set(replayed[t]["scores"][j].topk(len(new)).indices.tolist()) == new)
            order[i] = reveal_order([shown[t][j] for t in range(T + 1)], [r["scores"][j] for r in replayed], R).numpy()
            answer_ok.append(regenerated[j] == answers[i])
    report["replay"] = {"rounds": len(lp_diff), "lp_abs_diff_max": float(np.max(lp_diff)),
                        "lp_abs_diff_median": float(np.median(lp_diff)), "reveals_match": float(np.mean(reveal_ok)),
                        "answer_match": float(np.mean(answer_ok))}
    report["policy_randomization_spearman"] = {
        name: float(np.nanmean(spearman_rows(torch.cat(s0).numpy(), torch.cat(s).numpy()))) for name, s in s0_rand.items()}
    log("replay done")

    # the card against every unit, and its cells alone
    cf = cited_faithfulness(prob, item, cells | facts_case, avail, batch_size=bs)
    cells_f = CitedFaithfulness(cf.p_full, cf.p_cited, all_probs(prob, avail & ~cells))
    report["card"] = {"all": card_summary(cf, np.ones(n, dtype=bool)), "answered": card_summary(cf, answered),
                      "with_cells": card_summary(cf, has_cells)}
    report["card_cells"] = {"with_cells": card_summary(cells_f, has_cells),
                            "answered_with_cells": card_summary(cells_f, has_cells & answered)}
    log("card done")

    # erasure curves over the cells
    all_cells = np.ones((n, R), dtype=bool)
    log_all = np.log(np.maximum(cf.p_full, 1e-30))
    occlusion = np.zeros((n, R))
    for c in range(R):
        keep = all_cells.copy()
        keep[:, c] = False
        occlusion[:, c] = log_all - np.log(np.maximum(all_probs(prob_cells, keep), 1e-30))
    orders = {"pursuit": order, "reader_occlusion": occlusion, "random": np.random.default_rng(run["seed"]).random((n, R))}
    for name, scores in orders.items():
        report[f"cells_{name}"] = erasure_curves(prob_cells, item, scores, FAITHFULNESS.region_ks, all_cells,
                                                 batch_size=bs).report()
    log("erasure curves done")

    # content swap
    donors = swap_donors([data.rows[i]["image_id"] for i in idx], seed=run["seed"],
                         groups=[data.rows[i]["content_type"] for i in idx])
    swap_card, swap_cells = list(answers), list(answers)
    for a in range(0, n, bs):
        rs = [r for r in range(a, min(a + bs, n)) if donors[r] >= 0]
        if not rs:
            continue
        b, d = collate([idx[r] for r in rs]), collate([idx[donors[r]] for r in rs])
        revealed = torch.from_numpy(cells[rs][:, lay.regions])
        content = ("query_images", "overview_images", "facts", "case_images", "case_labels")
        whole = dict(b, **{key: d[key] for key in content})
        only_cells = dict(b, query_images=d["query_images"])
        with amp():
            out_card = model.answer(to_device(whole, args.device), revealed)
            out_cells = model.answer(to_device(only_cells, args.device), revealed)
        for r, x, y in zip(rs, out_card, out_cells):
            swap_card[r], swap_cells[r] = x, y
    valid = donors >= 0
    before = [strict_norm(x) for x in answers]
    report["content_swap"] = {
        "card": {"n": int(valid.sum()), "change_rate": change_rate(before, [strict_norm(x) for x in swap_card], valid)},
        "cells": {"n": int((valid & has_cells).sum()),
                  "change_rate": change_rate(before, [strict_norm(x) for x in swap_cells], valid & has_cells)}}

    pursuit = report["cells_pursuit"]
    for name, key in (("reader_occlusion", "pass_vs_occlusion"), ("random", "pass_vs_random")):
        other = report[f"cells_{name}"]
        report[key] = bool(pursuit["aopc_sufficiency"] < other["aopc_sufficiency"]
                           and pursuit["aopc_comprehensiveness"] > other["aopc_comprehensiveness"])
    report["seconds"] = round(time.time() - t0, 1)
    out = args.out or REPORTS / f"faithfulness_pursuit_{data.dataset}_s{run['seed']}_{args.policy}.json"
    write_json(out, report)

    rp, c = report["replay"], report["card"]["all"]
    print(f"replay  reveals match {100 * rp['reveals_match']:.1f}%, answers {100 * rp['answer_match']:.1f}%, "
          f"|d log p| max {rp['lp_abs_diff_max']:.2e}")
    print(f"card    sufficiency {c['sufficiency']:+.3f}, comprehensiveness {c['comprehensiveness']:+.3f}")
    for name in orders:
        print(f"cells   {name:17s} AOPC comprehensiveness {report[f'cells_{name}']['aopc_comprehensiveness']:.3f}")
    print(f"swap    {100 * report['content_swap']['card']['change_rate']:.1f}% of answers change")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
