from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import torch
from torch import nn

from ..config import VL, VLConfig
from ..units import UnitLayout
from .base import VLBase
from .inputs import Item, encode, kd_loss, messages, per_example_lm, sum_logprob
from .pooldata import UNIT_TYPES
from .selector import IterativeGrounding, RegionScorer, UnitEncoder, VLGate, smoothness_loss, step_loss


class VLCite(VLBase):
    def __init__(self, backbone, proc, dims: Mapping[str, int], n_answers: int, layout: UnitLayout, cfg: VLConfig = VL):
        super().__init__(backbone, proc, layout, cfg)
        d, tok = cfg.selector_dim, proc.tokenizer
        self.yes_id = tok("yes", add_special_tokens=False)["input_ids"][0]
        self.no_id = tok("no", add_special_tokens=False)["input_ids"][0]
        self.encoder = UnitEncoder(dims, d, UNIT_TYPES)
        self.igm = IterativeGrounding(layout.n_units + 1, d, cfg.igm_heads, cfg.igm_ffn_mult, cfg.igm_steps)
        self.gate = VLGate(d, layout, (cfg.region_quota, cfg.fact_quota, cfg.case_quota), cfg.gate_init_std,
                           cfg.gate_region_shift)
        self.answer_head = nn.Linear(d, n_answers)
        self.region_scorer = RegionScorer(dims, layout.n_regions, cfg.region_scorer_dim)  # pretrained, then frozen
        self.register_buffer("baseline", torch.zeros(()))
        self.register_buffer("baseline_set", torch.zeros((), dtype=torch.bool))
        self.steps = 0

    # ---------------------------------------------------------------- choosing evidence

    def selector(self, batch):
        avail = batch["avail"]
        full = torch.cat([avail, torch.ones_like(avail[:, :1])], 1)
        states = self.igm(self.encoder(batch["feats"]), full)
        a = self.gate.logits(states[-1][:, : self.layout.n_units], avail).clone()
        R = self.layout.regions
        r = self.region_scorer(batch["feats"]).float().detach()
        a[:, R] = (r + self.gate.type_bias[0]).masked_fill(~avail[:, R], float("-inf"))
        return a, states, full

    def _split(self, read: torch.Tensor):
        lay = self.layout
        return read[:, lay.regions].float(), read[:, lay.concepts], read[:, lay.cases]

    def items(self, batch, facts_on, cases_on, answers=None, support_answers=None, swap=None) -> List[Item]:
        out = []
        support = support_answers is not None
        for i, q in enumerate(batch["questions"]):
            src = i if swap is None else swap[i]
            facts = [t for t, on in zip(batch["facts"][src], facts_on[src].tolist()) if on]
            cases = [j for j, on in enumerate(cases_on[src].tolist()) if on]
            imgs = [batch["query_images"][src]] + ([] if support else [batch["case_images"][src][j] for j in cases])
            labels = [l for j in cases for l in batch["case_labels"][src][j]] if cases else None
            msgs = messages(self.vcfg, q, facts, labels, answer=support_answers[i] if support else None,
                            support=support, n_images=len(imgs))
            out.append(Item(msgs, imgs, None if support or answers is None else answers[i]))
        return out

    def _read(self, enc, items, z):
        return self.logits(enc, *self.pixels(enc, z, self.query_index(items)))

    # ---------------------------------------------------------------- training

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        v = self.vcfg
        a, states, full = self.selector(batch)
        z, disc, logp = self.gate.sample(a, batch["avail"], v.sample_temperature)
        facts_on, cases_on = disc[:, : self.layout.n_concepts], disc[:, self.layout.n_concepts :]
        items = self.items(batch, facts_on, cases_on, answers=batch["answers"])
        enc = encode(self.proc, items, v)
        logits = self._read(enc, items, z)
        labels = enc["labels"].to(self.device)
        per = per_example_lm(logits, labels)
        out = {"lm": per.mean()}
        out["kd"] = kd_loss(logits, labels, batch["teacher"]) if batch.get("teacher") is not None else out["lm"] * 0
        with torch.no_grad():  # moving-average baseline of the score-function term
            m = per.mean()
            if not bool(self.baseline_set):
                self.baseline.copy_(m)
                self.baseline_set.fill_(True)
            adv = per - self.baseline
            self.baseline.mul_(v.baseline_momentum).add_((1 - v.baseline_momentum) * m)
        out["reinforce"] = (adv * logp).mean()
        self.steps += 1
        out["support"] = (self._support_loss(batch, a, z.detach(), facts_on, cases_on)
                          if self.steps % v.support_every == 0 else out["lm"] * 0)
        out["step"] = step_loss(self.answer_head, states, full, batch["answer_class"])
        out["cons"] = smoothness_loss(states, full)
        out["relevance"] = self.relevance_loss(a, batch.get("cell_relevance"))
        out["gate_spread"] = a[:, self.layout.regions].std(-1).mean()
        out["loss"] = (out["lm"] + v.lambda_kd * out["kd"] + v.lambda_sup * out["support"]
                       + v.lambda_reinforce * out["reinforce"] + v.lambda_step * out["step"]
                       + v.lambda_cons * out["cons"] + v.lambda_relevance * out["relevance"])
        return {k: (t if k == "loss" else t.detach()) for k, t in out.items()}

    def relevance_loss(self, a: torch.Tensor, relevance: Optional[torch.Tensor]) -> torch.Tensor:
        if relevance is None:
            return a.new_zeros(())
        rel = relevance.to(a.device).float()
        ok = torch.isfinite(rel).all(-1) & (rel.sum(-1) > 0)
        if not ok.any():
            return a.new_zeros(())
        p = rel[ok] / rel[ok].sum(-1, keepdim=True)
        return -(p * torch.log_softmax(a[ok][:, self.layout.regions], -1)).sum(-1).mean()

    def _support_loss(self, batch, a, z, facts_on, cases_on):
        b = z.size(0)
        kinds = self.vcfg.support_negatives
        draw, pick = torch.rand(b).tolist(), torch.randint(max(len(kinds), 1), (b,)).tolist()
        kind = [kinds[p] if kinds and d < self.vcfg.support_neg_frac else "positive" for d, p in zip(draw, pick)]
        perm = [(i - 1) % b for i in range(b)]
        imgs = batch["image_ids"]
        kind = ["positive" if k == "evidence" and (b < 2 or imgs[perm[i]] == imgs[i]) else k for i, k in enumerate(kind)]
        swap = [perm[i] if k == "evidence" else i for i, k in enumerate(kind)]
        z = z.clone()
        top = torch.where(z > 0, a[:, self.layout.regions], torch.full_like(z, float("-inf"))).argmax(-1)
        for i, k in enumerate(kind):
            if k == "delete":
                z[i, top[i]] = 0.0
        answers = [batch["neg_answers"][i] if k == "answer" else batch["answers"][i] for i, k in enumerate(kind)]
        items = self.items(batch, facts_on, cases_on, support_answers=answers, swap=swap)
        enc = encode(self.proc, items, self.vcfg, left_pad=True)
        last = self._read(enc, items, z[torch.as_tensor(swap, device=z.device)])[:, -1].float()
        logit = last[:, self.yes_id] - last[:, self.no_id]
        target = torch.tensor([1.0 if k == "positive" else 0.0 for k in kind], device=logit.device)
        return nn.functional.binary_cross_entropy_with_logits(logit, target)

    # ---------------------------------------------------------------- inference

    @torch.no_grad()
    def predict(self, batch, read: Optional[torch.Tensor] = None) -> dict:
        a, _, _ = self.selector(batch)
        cited = self.gate.select(a, batch["avail"]) if read is None else read.to(a.device) & batch["avail"]
        z, facts_on, cases_on = self._split(cited)
        items = self.items(batch, facts_on, cases_on)
        enc = encode(self.proc, items, self.vcfg, left_pad=True)
        answers = self.generate_text(enc, *self.pixels(enc, z, self.query_index(items)))
        return {"answers": answers, "cited": cited.cpu()}

    @torch.no_grad()
    def answer_logprob(self, batch, read: torch.Tensor, answers: Sequence[str]) -> torch.Tensor:
        z, facts_on, cases_on = self._split(read.to(self.device) & batch["avail"])
        items = self.items(batch, facts_on, cases_on, answers=list(answers))
        enc = encode(self.proc, items, self.vcfg)
        return sum_logprob(self._read(enc, items, z), enc["labels"].to(self.device))
