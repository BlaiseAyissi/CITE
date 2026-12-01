from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from ..config import PURSUIT, VL, PursuitConfig, VLConfig
from ..units import UnitLayout
from .backbone import cell_token_index, mask_query_images
from .base import VLBase
from .inputs import IMAGE_PAD, Item, encode, kd_loss, messages, per_example_lm, sum_logprob


def sample_cards(n_cells: Sequence[int], relevance: Optional[torch.Tensor], n_regions: int, gen: torch.Generator,
                 saliency_frac: float = PURSUIT.reader_saliency_frac, eps: float = PURSUIT.saliency_eps) -> torch.Tensor:
    b = len(n_cells)
    u = torch.rand(b, n_regions, generator=gen).clamp(1e-9, 1 - 1e-9)
    gumbel = -torch.log(-torch.log(u))
    scores = gumbel.clone()
    use = torch.rand(b, generator=gen) < saliency_frac
    if relevance is not None:
        raw = relevance.float().cpu()
        rel = raw.clamp(min=0)
        ok = use & torch.isfinite(raw).all(-1) & (rel.nan_to_num(0).sum(-1) > 0)
        if ok.any():
            p = rel[ok] / rel[ok].sum(-1, keepdim=True)
            scores[ok] = torch.log(p + eps) + gumbel[ok]
    out = torch.zeros(b, n_regions, dtype=torch.bool)
    for i, n in enumerate(n_cells):
        if n > 0:
            out[i, scores[i].topk(min(int(n), n_regions)).indices] = True
    return out


class PursuitPolicy(nn.Module):

    def __init__(self, hidden: int, n_cells: int, d: int = PURSUIT.policy_dim, init_std: float = PURSUIT.policy_init_std):
        super().__init__()
        self.cell = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d))
        self.query = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d))
        self.pos = nn.Parameter(torch.randn(n_cells, d) * init_std)
        self.seen = nn.Parameter(torch.zeros(d))
        self.mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, cell_h: torch.Tensor, last_h: torch.Tensor, revealed: torch.Tensor) -> torch.Tensor:
        rev = revealed.to(cell_h.device).bool()
        u = self.cell(cell_h) + self.pos + rev.unsqueeze(-1).to(cell_h.dtype) * self.seen
        v = self.query(last_h).unsqueeze(1).expand_as(u)
        s = self.mlp(torch.cat([u, v, u * v], -1)).squeeze(-1).float()
        return s.masked_fill(rev, float("-inf"))


def _decoder_layers(backbone) -> nn.ModuleList:
    found = [m for n, m in backbone.named_modules()
             if isinstance(m, nn.ModuleList) and n.endswith("layers") and "visual" not in n]
    if len(found) != 1:
        raise ValueError(f"expected one decoder layer list, found {len(found)}")
    return found[0]


class VLPursuit(VLBase):
    def __init__(self, backbone, proc, layout: UnitLayout, cfg: VLConfig = VL, pcfg: PursuitConfig = PURSUIT):
        super().__init__(backbone, proc, layout, cfg)
        self.pcfg = pcfg
        layers = _decoder_layers(backbone)
        self.layer_index = min(len(layers) - 1, round(pcfg.policy_layer_frac * (len(layers) - 1)))
        self._layer = [layers[self.layer_index]]  # in a list, so the layer is not registered twice
        hidden = layers[0].input_layernorm.weight.shape[0]
        self.policy = PursuitPolicy(hidden, layout.n_regions, pcfg.policy_dim, pcfg.policy_init_std)
        self.image_token = proc.tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        self.register_buffer("cell_tokens", cell_token_index(cfg.image_size, layout.grid), persistent=False)
        self.n_query_tokens = int(self.cell_tokens.numel())

    # ---------------------------------------------------------------- the card

    def items(self, batch, answers: Optional[Sequence[str]] = None) -> List[Item]:
        p, out = self.pcfg, []
        for i, q in enumerate(batch["questions"]):
            facts = list(batch["facts"][i][: p.n_facts])
            cases = list(range(min(p.n_cases, len(batch["case_images"][i]))))
            imgs = [batch["query_images"][i]] + [batch["case_images"][i][j] for j in cases]
            labels = [l for j in cases for l in batch["case_labels"][i][j]] if cases else None
            msgs = messages(self.vcfg, q, facts, labels, n_images=len(imgs))
            out.append(Item(msgs, imgs, None if answers is None else answers[i]))
        return out

    def card_units(self, batch, revealed: torch.Tensor) -> List[List[int]]:
        lay, p, out = self.layout, self.pcfg, []
        for i in range(len(batch["questions"])):
            cells = torch.nonzero(revealed[i]).squeeze(-1).tolist()
            facts = [lay.concepts.start + j for j in range(min(p.n_facts, len(batch["facts"][i])))]
            cases = [lay.cases.start + j for j in range(min(p.n_cases, len(batch["case_images"][i])))]
            out.append(cells + facts + cases)
        return out

    def overview_rows(self, batch) -> List[torch.Tensor]:
        ip = self.proc.image_processor(images=batch["overview_images"], return_tensors="pt")
        return list(torch.split(ip["pixel_values"], ip["image_grid_thw"].prod(-1).tolist()))

    def _card_pixels(self, enc, items, revealed: torch.Tensor, ov_rows: Sequence[torch.Tensor]):
        pv, thw = self.pixels(enc)
        pv = mask_query_images(pv, thw, self.query_index(items), revealed.float().to(self.device), self.layout.grid,
                               fill_rows=ov_rows)
        return pv, thw

    def _run(self, enc, pv, thw, capture: bool = False):
        store, handle = {}, None
        if capture:
            handle = self._layer[0].register_forward_hook(
                lambda m, i, o: store.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        try:
            logits = self.logits(enc, pv, thw)
        finally:
            if handle is not None:
                handle.remove()
        return logits, store.get("h")

    def _card_states(self, h: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor):
        cells, last = [], []
        for i in range(h.size(0)):
            pos = torch.nonzero(input_ids[i] == self.image_token).squeeze(-1)[: self.n_query_tokens]
            cells.append(h[i, pos][self.cell_tokens].mean(1))
            first = int(torch.nonzero(labels[i] != -100)[0, 0])
            last.append(h[i, first - 1])
        return torch.stack(cells).float(), torch.stack(last).float()

    # ---------------------------------------------------------------- reading

    def forward(self, batch, revealed: torch.Tensor) -> Dict[str, torch.Tensor]:
        items = self.items(batch, batch["answers"])
        enc = encode(self.proc, items, self.vcfg)
        logits, _ = self._run(enc, *self._card_pixels(enc, items, revealed, self.overview_rows(batch)))
        labels = enc["labels"].to(self.device)
        lm = per_example_lm(logits, labels).mean()
        kd = kd_loss(logits, labels, batch["teacher"]) if batch.get("teacher") is not None else lm * 0
        return {"loss": lm + self.vcfg.lambda_kd * kd, "lm": lm.detach(), "kd": kd.detach(),
                "cells": revealed.float().sum(-1).mean()}

    @torch.no_grad()
    def answer(self, batch, revealed: torch.Tensor, ov_rows=None) -> List[str]:
        items = self.items(batch)
        enc = encode(self.proc, items, self.vcfg, left_pad=True)
        ov_rows = self.overview_rows(batch) if ov_rows is None else ov_rows
        return self.generate_text(enc, *self._card_pixels(enc, items, revealed, ov_rows))

    @torch.no_grad()
    def read(self, batch, revealed: torch.Tensor, answers: Sequence[str], ov_rows=None) -> Dict[str, torch.Tensor]:
        items = self.items(batch, list(answers))
        enc = encode(self.proc, items, self.vcfg)
        ov_rows = self.overview_rows(batch) if ov_rows is None else ov_rows
        logits, h = self._run(enc, *self._card_pixels(enc, items, revealed, ov_rows), capture=True)
        labels = enc["labels"].to(self.device)
        cell_h, last_h = self._card_states(h, enc["input_ids"].to(self.device), labels)
        return {"lp": sum_logprob(logits, labels).float(), "cell_h": cell_h, "last_h": last_h}

    # ---------------------------------------------------------------- the pursuit

    @torch.no_grad()
    def rollout(self, batch, chooser: str = "policy", gen: Optional[torch.Generator] = None) -> List[dict]:
        """Per round: the revealed cells, the greedy answer and its log-probability. chooser: "policy" or "random"."""
        if chooser not in ("policy", "random"):
            raise ValueError(f"unknown chooser {chooser!r}")
        b, n_cells, rounds = len(batch["questions"]), self.layout.n_regions, self.pcfg.max_rounds
        ov = self.overview_rows(batch)
        revealed = torch.zeros(b, n_cells, dtype=torch.bool)
        out = []
        for t in range(rounds + 1):
            answers = self.answer(batch, revealed, ov)
            r = self.read(batch, revealed, answers, ov)
            out.append({"answers": answers, "lp": r["lp"].cpu(), "revealed": revealed.clone()})
            n = min(self.pcfg.cells_per_round, int((~revealed).sum(-1).min()))
            if t == rounds or n == 0:
                break
            if chooser == "policy":
                s = self.policy(r["cell_h"], r["last_h"], revealed).float().cpu()
            else:
                s = torch.rand(b, n_cells, generator=gen)
            s = s.masked_fill(revealed, float("-inf"))
            revealed = revealed.clone()
            revealed.scatter_(1, s.topk(n, -1).indices, True)
        return out

    @torch.no_grad()
    def replay(self, batch, cells: Sequence[Sequence[Sequence[int]]], answers: Sequence[Sequence[str]]) -> List[dict]:
        """Re-read a recorded pursuit from its cards alone. cells[t][i], answers[t][i]: question i at round t."""
        b, n = len(batch["questions"]), self.layout.n_regions
        ov = self.overview_rows(batch)
        out = []
        for t in range(len(cells)):
            revealed = torch.zeros(b, n, dtype=torch.bool)
            for i, c in enumerate(cells[t]):
                revealed[i, list(c)] = True
            r = self.read(batch, revealed, answers[t], ov)
            s = self.policy(r["cell_h"], r["last_h"], revealed).float().cpu()
            out.append({"lp": r["lp"].cpu(), "scores": s, "revealed": revealed, "cell_h": r["cell_h"],
                        "last_h": r["last_h"]})
        return out

    # ---------------------------------------------------------------- probing the reader

    def restrict(self, batch, keep_units: torch.Tensor) -> dict:
        """The batch with only the card's facts and case that keep_units [B, n_units] keeps."""
        lay, p = self.layout, self.pcfg
        keep = torch.as_tensor(keep_units, dtype=torch.bool).cpu()
        out = dict(batch, facts=[], case_images=[], case_labels=[])
        for i in range(len(batch["questions"])):
            facts = list(batch["facts"][i][: p.n_facts])
            out["facts"].append([f for j, f in enumerate(facts) if keep[i, lay.concepts.start + j]])
            cases = [j for j in range(min(p.n_cases, len(batch["case_images"][i]))) if keep[i, lay.cases.start + j]]
            out["case_images"].append([batch["case_images"][i][j] for j in cases])
            out["case_labels"].append([batch["case_labels"][i][j] for j in cases])
        return out

    @torch.no_grad()
    def unit_logprob(self, batch, keep_units: torch.Tensor, answers: Sequence[str]) -> torch.Tensor:
        """[B] log p(answer | the card made of keep_units); a removed cell shows the overview."""
        keep = torch.as_tensor(keep_units, dtype=torch.bool).cpu()
        return self.read(self.restrict(batch, keep), keep[:, self.layout.regions], answers)["lp"]

    @torch.no_grad()
    def cell_occlusion(self, batch, answers: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """(log p(answer | every cell) [B], [B, cells] its drop when that cell alone shows the overview).

        Reads the whole image: a training target, never an input to a decision.
        """
        items = self.items(batch, list(answers))
        enc = encode(self.proc, items, self.vcfg)
        ov, labels = self.overview_rows(batch), enc["labels"].to(self.device)

        def lp(revealed: torch.Tensor) -> torch.Tensor:
            return sum_logprob(self._run(enc, *self._card_pixels(enc, items, revealed, ov))[0], labels).float().cpu()

        every = torch.ones(len(items), self.layout.n_regions, dtype=torch.bool)
        full = lp(every)
        drop = torch.empty(len(items), self.layout.n_regions)
        for c in range(self.layout.n_regions):
            card = every.clone()
            card[:, c] = False
            drop[:, c] = full - lp(card)
        return full, drop


def reveal_order(cells: Sequence[Sequence[int]], scores: Sequence, n_cells: int) -> torch.Tensor:
    """[n_cells] one question's cells ranked in the pursuit's own order (higher = earlier): by round, within a round
    by the policy's score, then the never-revealed cells by its scores on the last card."""
    order = list(cells[0])
    seen = set(order)
    for t in range(1, len(cells)):
        new = [c for c in cells[t] if c not in seen]
        order += sorted(new, key=lambda c: -float(scores[t - 1][c]))
        seen.update(new)
    order += sorted((c for c in range(n_cells) if c not in seen), key=lambda c: -float(scores[-1][c]))
    rank = torch.empty(n_cells)
    rank[order] = torch.arange(n_cells, 0, -1, dtype=torch.float)
    return rank


def policy_targets_loss(scores: torch.Tensor, target: torch.Tensor, revealed: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the softmax over hidden cells against a target over them; rows without a target are skipped."""
    hidden = ~revealed.to(scores.device).bool()
    t = target.to(scores.device).float().nan_to_num(0).clamp(min=0) * hidden
    ok = t.sum(-1) > 0
    if not ok.any():
        return scores.new_zeros(())
    p = t[ok] / t[ok].sum(-1, keepdim=True)
    lp = torch.log_softmax(scores[ok].masked_fill(~hidden[ok], float("-inf")), -1)
    return -(p * lp.masked_fill(~hidden[ok], 0)).sum(-1).mean()
