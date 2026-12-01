"""The selector of one-shot CITE: unit encoder, iterative grounding, gate and region scorer."""
from __future__ import annotations

import copy
import math
from typing import List, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..config import VL, VLConfig
from ..units import UnitLayout, select_with_quotas


def masked_mean(x: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    """[B, T, D], [B, T] bool -> [B, D] mean over available rows."""
    w = avail.to(x.dtype).unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


class MLP2(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)


class UnitEncoder(nn.Module):
    """One projector per unit type; outputs units in `order`."""

    def __init__(self, dims: Mapping[str, int], d_model: int, order: Sequence[str]):
        super().__init__()
        self.order = list(order)
        self.proj = nn.ModuleDict({k: MLP2(dims[k], d_model, d_model) for k in self.order})

    def forward(self, feats: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.proj[k](feats[k]) for k in self.order], dim=1)


class IterativeGrounding(nn.Module):
    """Weight-shared refinement steps over the units; keys and values stay the fixed evidence."""

    def __init__(self, n_tokens: int, d_model: int, heads: int, ffn_mult: int, steps: int):
        super().__init__()
        self.steps = steps
        self.pos = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.mlp_g = MLP2(d_model, d_model, d_model)
        self.ln0 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                 nn.Linear(ffn_mult * d_model, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor, avail: torch.Tensor) -> List[torch.Tensor]:
        """Returns [r_0, r_1, ..., r_K]."""
        zt = z + self.pos
        r = self.ln0(zt + self.mlp_g(masked_mean(z, avail)).unsqueeze(1))
        states = [r]
        for _ in range(self.steps):
            a, _ = self.attn(r, zt, zt, key_padding_mask=~avail, need_weights=False)
            r = self.ln1(r + a)
            r = self.ln2(r + self.ffn(r))
            states.append(r)
        return states


def step_loss(head: nn.Module, states: List[torch.Tensor], avail: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean over steps of the answer-class cross-entropy; -100 marks answers unseen in training."""
    if (target >= 0).sum() == 0:
        return states[-1].sum() * 0.0
    losses = [nn.functional.cross_entropy(head(masked_mean(r, avail)).float(), target, ignore_index=-100)
              for r in states[1:]]
    return torch.stack(losses).mean()


def smoothness_loss(states: List[torch.Tensor], avail: torch.Tensor) -> torch.Tensor:
    """Mean squared change between steps over available units."""
    w = avail.to(states[0].dtype).unsqueeze(-1)
    n = w.sum() * states[0].size(-1) * (len(states) - 1)
    return sum((((b - a) ** 2) * w).sum() for a, b in zip(states[:-1], states[1:])) / n.clamp(min=1.0)


class VLGate(nn.Module):
    """Per-unit scores, and draws of exactly the inference counts of each type."""

    def __init__(self, d: int, layout: UnitLayout, quotas: Sequence[int], init_std: float = VL.gate_init_std,
                 region_shift: float = VL.gate_region_shift):
        super().__init__()
        self.layout, self.quotas = layout, tuple(quotas)
        self.score = nn.Linear(d, 1)
        nn.init.normal_(self.score.weight, std=init_std)
        nn.init.zeros_(self.score.bias)
        sizes = (layout.n_regions, layout.n_concepts, layout.n_cases)
        bias = [self._logit(q, n) for q, n in zip(quotas, sizes)]
        bias[0] += region_shift
        self.type_bias = nn.Parameter(torch.tensor(bias, dtype=torch.float32))
        self.register_buffer("types", torch.as_tensor(layout.type_ids()), persistent=False)

    @staticmethod
    def _logit(q: int, n: int) -> float:
        if 0 < q < n:
            return math.log(q / (n - q))
        return 6.0 if q >= n else -6.0

    def logits(self, r_units, avail):
        a = self.score(r_units).squeeze(-1).float() + self.type_bias[self.types]
        return a.masked_fill(~avail, float("-inf"))

    def sample(self, a, avail, temperature: float = 1.0):
        """Gumbel top-k on a / temperature (Plackett-Luce without replacement).

        -> (regions float 0/1 [B, R], facts and cases bool [B, T - R], log-prob of the ordered fact and case draw [B]).
        """
        lay = self.layout
        logits = (a.float() / temperature).masked_fill(~avail, float("-inf"))
        u = torch.rand_like(logits).clamp(1e-9, 1 - 1e-9)
        noisy = (logits.detach() - torch.log(-torch.log(u))).masked_fill(~avail, float("-inf"))
        chosen = torch.zeros_like(avail)
        logp = a.new_zeros(a.size(0), dtype=torch.float32)
        for c, (sl, q) in enumerate(zip((lay.regions, lay.concepts, lay.cases), self.quotas)):
            n = sl.stop - sl.start
            k = min(q, n)
            if k == 0:
                continue
            order = noisy[:, sl].topk(k, -1).indices
            ok = torch.isfinite(noisy[:, sl].gather(1, order))
            chosen[:, sl] = torch.zeros(a.size(0), n, dtype=torch.bool, device=a.device).scatter(1, order, ok)
            if c == 0:  # region scores do not learn from the answer
                continue
            lg = logits[:, sl]
            left = torch.isfinite(lg)
            for j in range(k):
                i = order[:, j : j + 1]
                term = lg.gather(1, i).squeeze(1) - torch.logsumexp(lg.masked_fill(~left, -1e4), -1)
                logp = logp + torch.where(ok[:, j], term, torch.zeros_like(term))
                left = left.scatter(1, i, False)
        return chosen[:, lay.regions].float(), chosen[:, lay.n_regions :], logp

    def select(self, a, avail):
        """[B, T] bool: the best-scoring units, up to each type's quota."""
        m = select_with_quotas(a.detach().float().cpu().numpy(), self.layout, self.quotas, avail.detach().cpu().numpy())
        return torch.from_numpy(m).to(a.device)


class RegionScorer(nn.Module):
    """Per-cell scores from the cell's feature, the question, their product and a learned position."""

    def __init__(self, dims: Mapping[str, int], n_regions: int, d: int):
        super().__init__()
        self.r, self.q = nn.Linear(dims["regions"], d), nn.Linear(dims["question"], d)
        self.pos = nn.Parameter(torch.zeros(n_regions, d))
        self.mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, feats: Mapping[str, torch.Tensor]) -> torch.Tensor:
        r = self.r(feats["regions"]) + self.pos
        q = self.q(feats["question"]).expand_as(r)
        return self.mlp(torch.cat([r, q, r * q], -1)).squeeze(-1)


def pretrain_region_scorer(scorer: RegionScorer, data, relevance: Mapping[str, torch.Tensor], train_idx: Sequence[int],
                           val_idx: Sequence[int], cfg: VLConfig = VL, device="cpu", seed: int = 0) -> List[dict]:
    """Fit the scorer's softmax over cells to saliency maps; keep the epoch with the lowest validation cross-entropy."""
    tr = [i for i in train_idx if data.rows[i]["qid"] in relevance]
    va = [i for i in val_idx if data.rows[i]["qid"] in relevance]
    if not tr or not va:
        raise ValueError("the region scorer needs saliency maps for training and validation questions")

    def ce(idx):
        t = torch.stack([torch.as_tensor(relevance[data.rows[i]["qid"]], dtype=torch.float32) for i in idx]).to(device)
        f, _ = data.features(idx)
        s = scorer({k: v.to(device) for k, v in f.items()}).float()
        return -(t / t.sum(-1, keepdim=True) * torch.log_softmax(s, -1)).sum(-1)

    opt = torch.optim.AdamW(scorer.parameters(), lr=cfg.region_scorer_lr, weight_decay=0.0)
    rng, best, keep, history = np.random.default_rng(seed), float("inf"), None, []
    for epoch in range(1, cfg.region_scorer_epochs + 1):
        scorer.train()
        perm = rng.permutation(len(tr))
        for a in range(0, len(tr), cfg.region_scorer_batch):
            loss = ce([tr[j] for j in perm[a : a + cfg.region_scorer_batch]]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        scorer.eval()
        with torch.no_grad():
            v = float(torch.cat([ce(va[a : a + 256]) for a in range(0, len(va), 256)]).mean())
        history.append({"epoch": epoch, "val_ce": round(v, 4)})
        if v < best:
            best, keep = v, copy.deepcopy(scorer.state_dict())
    scorer.load_state_dict(keep)
    return history
