from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import LAYOUT

REGION, CONCEPT, CASE = 0, 1, 2
TYPE_NAMES = ("region", "concept", "case")


@dataclass(frozen=True)
class UnitLayout:
    grid: int = LAYOUT.grid
    n_concepts: int = LAYOUT.n_concepts
    n_cases: int = LAYOUT.n_cases

    @classmethod
    def from_meta(cls, meta: dict) -> "UnitLayout":
        grid = int(round(meta["region_shape"][0] ** 0.5))
        return cls(grid=grid, n_concepts=meta["n_concepts"], n_cases=meta["n_cases"])

    @property
    def n_regions(self) -> int:
        return self.grid * self.grid

    @property
    def n_units(self) -> int:
        return self.n_regions + self.n_concepts + self.n_cases

    @property
    def regions(self) -> slice:
        return slice(0, self.n_regions)

    @property
    def concepts(self) -> slice:
        return slice(self.n_regions, self.n_regions + self.n_concepts)

    @property
    def cases(self) -> slice:
        return slice(self.n_regions + self.n_concepts, self.n_units)

    def type_ids(self) -> np.ndarray:
        t = np.empty(self.n_units, dtype=np.int64)
        t[self.regions] = REGION
        t[self.concepts] = CONCEPT
        t[self.cases] = CASE
        return t


def available_mask(scores: np.ndarray, available: Optional[np.ndarray] = None) -> np.ndarray:
    """Units that may be cited: marked available and with a finite score."""
    scores = np.asarray(scores, dtype=float)
    avail = np.isfinite(scores)
    if available is not None:
        avail &= np.broadcast_to(np.asarray(available, dtype=bool), scores.shape)
    return avail


def select_topk(scores: np.ndarray, k: int, available: Optional[np.ndarray] = None) -> np.ndarray:
    """[N, T] bool: the k highest-scoring available units per row."""
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    avail = available_mask(scores, available)
    if k <= 0:
        return np.zeros_like(avail)
    s = np.where(avail, scores, -np.inf)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    out = np.zeros_like(avail)
    np.put_along_axis(out, top, True, axis=1)
    return out & avail


def select_with_quotas(scores: np.ndarray, layout: UnitLayout, quotas: Sequence[int],
                       available: Optional[np.ndarray] = None) -> np.ndarray:
    """[N, T] bool: the best units by score, at most quotas[c] of each type c."""
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    n, t = scores.shape
    if t != layout.n_units:
        raise ValueError(f"scores have {t} units, layout expects {layout.n_units}")
    if len(quotas) != len(TYPE_NAMES):
        raise ValueError(f"quotas needs one cap per type {TYPE_NAMES}, got {quotas}")
    avail = available_mask(scores, available)
    order = np.argsort(-np.where(avail, scores, -np.inf), axis=1, kind="stable")
    types = layout.type_ids()
    out = np.zeros((n, t), dtype=bool)
    for i in range(n):
        used = np.zeros(len(quotas), dtype=np.int64)
        for u in order[i]:
            c = types[u]
            if avail[i, u] and used[c] < quotas[c]:
                out[i, u] = True
                used[c] += 1
    return out
