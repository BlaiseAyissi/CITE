"""Faithfulness of shown evidence: erasure, content swap, selection leakage and randomization.

Models are reached through prob_fn(item_ids, keep) -> p, the probability of each question's deployed answer when
only the units in keep [B, T] are shown. Signs follow ERASER (DeYoung et al., ACL 2020):

    sufficiency       = p(all units) - p(cited only)     lower is better
    comprehensiveness = p(all units) - p(all but cited)  higher is better
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from ..config import FAITHFULNESS
from ..units import available_mask, select_topk

ProbFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _call(prob_fn: ProbFn, item_ids: np.ndarray, keep: np.ndarray, batch_size: int) -> np.ndarray:
    out = []
    for i in range(0, len(item_ids), batch_size):
        p = np.asarray(prob_fn(item_ids[i : i + batch_size], keep[i : i + batch_size]), dtype=float)
        out.append(p.reshape(-1))
    p = np.concatenate(out) if out else np.zeros(0)
    if p.shape != (len(item_ids),):
        raise ValueError(f"prob_fn returned {p.shape[0]} values for {len(item_ids)} questions")
    return p


@dataclass
class CitedFaithfulness:
    p_full: np.ndarray  # [N] all available units
    p_cited: np.ndarray  # [N] cited units only
    p_uncited: np.ndarray  # [N] every available unit except the cited ones

    @property
    def sufficiency(self) -> np.ndarray:
        return self.p_full - self.p_cited

    @property
    def comprehensiveness(self) -> np.ndarray:
        return self.p_full - self.p_uncited


def cited_faithfulness(prob_fn: ProbFn, item_ids: Sequence[int], cited: np.ndarray,
                       available: Optional[np.ndarray] = None,
                       batch_size: int = FAITHFULNESS.batch_size) -> CitedFaithfulness:
    """Sufficiency and comprehensiveness of one set of units per question."""
    ids = np.asarray(item_ids)
    cited = np.atleast_2d(np.asarray(cited, dtype=bool))
    avail = np.ones_like(cited) if available is None else np.broadcast_to(np.asarray(available, dtype=bool), cited.shape)
    if np.any(cited & ~avail):
        raise ValueError("a cited unit is marked unavailable")
    return CitedFaithfulness(p_full=_call(prob_fn, ids, avail.copy(), batch_size),
                             p_cited=_call(prob_fn, ids, cited.copy(), batch_size),
                             p_uncited=_call(prob_fn, ids, avail & ~cited, batch_size))


@dataclass
class ErasureCurves:
    ks: tuple
    p_full: np.ndarray  # [N]
    p_keep: np.ndarray  # [N, K] only the top-k units
    p_drop: np.ndarray  # [N, K] all units except the top-k

    @property
    def sufficiency(self) -> np.ndarray:
        return self.p_full[:, None] - self.p_keep

    @property
    def comprehensiveness(self) -> np.ndarray:
        return self.p_full[:, None] - self.p_drop

    def aopc_sufficiency(self) -> float:
        return float(self.sufficiency.mean())

    def aopc_comprehensiveness(self) -> float:
        return float(self.comprehensiveness.mean())

    def report(self) -> dict:
        return {"curve_sufficiency": self.sufficiency.mean(0).tolist(),
                "curve_comprehensiveness": self.comprehensiveness.mean(0).tolist(),
                "aopc_sufficiency": self.aopc_sufficiency(), "aopc_comprehensiveness": self.aopc_comprehensiveness(),
                "p_full": float(self.p_full.mean())}


def erasure_curves(prob_fn: ProbFn, item_ids: Sequence[int], scores: np.ndarray,
                   ks: Sequence[int] = FAITHFULNESS.aopc_ks, available: Optional[np.ndarray] = None,
                   batch_size: int = FAITHFULNESS.batch_size) -> ErasureCurves:
    ids = np.asarray(item_ids)
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    avail = available_mask(scores, available)
    p_full = _call(prob_fn, ids, avail.copy(), batch_size)
    keep_cols, drop_cols = [], []
    for k in ks:
        top = select_topk(scores, k, avail) & avail
        keep_cols.append(_call(prob_fn, ids, top, batch_size))
        drop_cols.append(_call(prob_fn, ids, avail & ~top, batch_size))
    return ErasureCurves(tuple(ks), p_full, np.stack(keep_cols, 1), np.stack(drop_cols, 1))


def swap_donors(image_ids: Sequence, seed: int = 0, groups: Optional[Sequence] = None) -> np.ndarray:
    image_ids = np.asarray(image_ids)
    groups = np.zeros(len(image_ids)) if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)
    donors = np.full(len(image_ids), -1, dtype=np.int64)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        for i in idx:
            cand = idx[image_ids[idx] != image_ids[i]]
            if cand.size:
                donors[i] = rng.choice(cand)
    return donors


def change_rate(before: Sequence, after: Sequence, valid: Optional[np.ndarray] = None) -> float:
    changed = np.asarray(before) != np.asarray(after)
    if valid is not None:
        changed = changed[np.asarray(valid, dtype=bool)]
    return float(changed.mean()) if changed.size else float("nan")


def _fit_softmax(x: np.ndarray, y: np.ndarray, n_classes: int, l2: float, max_iter: int) -> np.ndarray:
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    rows = np.arange(n)

    def loss_grad(w: np.ndarray):
        w = w.reshape(d + 1, n_classes)
        z = xb @ w
        z -= z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        loss = -logp[rows, y].mean() + 0.5 * l2 * np.sum(w[:-1] ** 2)
        p = np.exp(logp)
        p[rows, y] -= 1.0
        g = xb.T @ p / n
        g[:-1] += l2 * w[:-1]
        return loss, g.ravel()

    res = minimize(loss_grad, np.zeros((d + 1) * n_classes), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return res.x.reshape(d + 1, n_classes)


def _predict(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.argmax(np.hstack([x, np.ones((len(x), 1))]) @ w, axis=1)


def _shuffle_within_types(masks: np.ndarray, type_ids: np.ndarray, rng) -> np.ndarray:
    out = np.empty_like(masks)
    for c in np.unique(type_ids):
        cols = np.flatnonzero(type_ids == c)
        block = masks[:, cols]
        perm = np.argsort(rng.random(block.shape), axis=1)
        out[:, cols] = np.take_along_axis(block, perm, axis=1)
    return out


@dataclass
class LeakageResult:
    probe_acc: float  # a probe that sees only which units were chosen
    majority_acc: float
    random_mask_acc: float  # the same probe on random choices with the same per-type counts
    n_classes: int
    n_train: int
    n_test: int
    context_acc: Optional[float] = None  # a probe on the context alone
    context_mask_acc: Optional[float] = None  # a probe on the context and the choice

    @property
    def excess(self) -> float:
        return self.probe_acc - self.majority_acc

    @property
    def excess_over_context(self) -> Optional[float]:
        if self.context_acc is None or self.context_mask_acc is None:
            return None
        return self.context_mask_acc - self.context_acc


def leakage_probe(train_masks: np.ndarray, train_answers: Sequence, test_masks: np.ndarray, test_answers: Sequence,
                  type_ids: Optional[np.ndarray] = None, l2: float = FAITHFULNESS.probe_l2,
                  max_iter: int = FAITHFULNESS.probe_max_iter, seed: int = 0,
                  train_context: Optional[np.ndarray] = None,
                  test_context: Optional[np.ndarray] = None) -> LeakageResult:
    x_tr = np.asarray(train_masks, dtype=float)
    x_te = np.asarray(test_masks, dtype=float)
    classes, y_tr = np.unique(np.asarray(train_answers), return_inverse=True)
    lookup = {c: i for i, c in enumerate(classes.tolist())}
    y_te = np.array([lookup.get(a, -1) for a in np.asarray(test_answers).tolist()])
    n_cls = len(classes)

    def accuracy(a, b):
        return float(np.mean(_predict(_fit_softmax(a, y_tr, n_cls, l2, max_iter), b) == y_te))

    probe_acc = accuracy(x_tr, x_te)
    majority_acc = float(np.mean(y_te == np.argmax(np.bincount(y_tr, minlength=n_cls))))
    rng = np.random.default_rng(seed)
    t_ids = np.zeros(x_tr.shape[1], dtype=np.int64) if type_ids is None else np.asarray(type_ids)
    r_tr = _shuffle_within_types(x_tr, t_ids, rng)
    random_acc = accuracy(r_tr, _shuffle_within_types(x_te, t_ids, rng))

    context_acc = context_mask_acc = None
    if train_context is not None and test_context is not None:
        c_tr = np.asarray(train_context, dtype=float).reshape(len(x_tr), -1)
        c_te = np.asarray(test_context, dtype=float).reshape(len(x_te), -1)
        mu, sd = c_tr.mean(0), c_tr.std(0) + 1e-8
        c_tr, c_te = (c_tr - mu) / sd, (c_te - mu) / sd
        context_acc = accuracy(c_tr, c_te)
        context_mask_acc = accuracy(np.hstack([c_tr, x_tr]), np.hstack([c_te, x_te]))
    return LeakageResult(probe_acc, majority_acc, random_acc, n_cls, len(x_tr), len(x_te), context_acc, context_mask_acc)


def spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra = rankdata(np.atleast_2d(a), axis=1)
    rb = rankdata(np.atleast_2d(b), axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / den, np.nan)
