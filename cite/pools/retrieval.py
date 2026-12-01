from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, Tuple

import numpy as np

from ..config import POOLS


def zscore_rows(s: np.ndarray) -> np.ndarray:
    """Z-score each row; a constant row becomes 0."""
    s = np.asarray(s, dtype=np.float64)
    sd = s.std(axis=1, keepdims=True)
    return np.where(sd > 0, (s - s.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0), 0.0)


def _topk(score: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    k_eff = min(k, score.shape[1])
    idx = np.argsort(-score, axis=1, kind="stable")[:, :k_eff]
    val = np.take_along_axis(score, idx, axis=1)
    if k_eff < k:
        pad = k - k_eff
        idx = np.hstack([idx, np.full((len(idx), pad), -1)])
        val = np.hstack([val, np.full((len(val), pad), -np.inf)])
    return np.where(np.isfinite(val), idx, -1), val


class ConceptRetriever(Protocol):
    name: str

    def scores(self, image_emb: np.ndarray, question_emb: np.ndarray, fact_emb: np.ndarray) -> np.ndarray:
        """[B, F] score of every fact for each (image, question) row."""


@dataclass(frozen=True)
class ZeroShotRetriever:

    weights: Tuple[float, float] = POOLS.concept_weights
    name: str = "zero-shot"

    def scores(self, image_emb, question_emb, fact_emb):
        w_img, w_q = self.weights
        return w_img * zscore_rows(image_emb @ fact_emb.T) + w_q * zscore_rows(question_emb @ fact_emb.T)


@dataclass
class ConceptHits:
    fact: np.ndarray  # [Q, k] fact index, -1 = empty slot
    score: np.ndarray  # [Q, k]


def top_concepts(image_emb: np.ndarray, question_emb: np.ndarray, fact_emb: np.ndarray, k: int,
                 retriever: ConceptRetriever = ZeroShotRetriever(), chunk: int = POOLS.query_chunk) -> ConceptHits:
    facts, scores = [], []
    for a in range(0, len(question_emb), chunk):
        f, v = _topk(retriever.scores(image_emb[a : a + chunk], question_emb[a : a + chunk], fact_emb), k)
        facts.append(f)
        scores.append(v)
    return ConceptHits(np.vstack(facts), np.vstack(scores))


@dataclass
class CaseHits:
    image: np.ndarray  # [Q, k] image index, -1 = empty slot
    image_cos: np.ndarray  # [Q, k]
    n_near_duplicates: np.ndarray  # [Q] candidates dropped as the same scan


def top_cases(query_image: np.ndarray, image_emb: np.ndarray, groups: Sequence, candidates: np.ndarray, k: int,
              near_duplicate_cos: float = POOLS.near_duplicate_cos, chunk: int = POOLS.query_chunk) -> CaseHits:
    query_image = np.asarray(query_image)
    cand = np.unique(np.asarray(candidates))
    groups = np.asarray(groups, dtype=object)
    cand_emb = image_emb[cand]
    images, cosines, dups = [], [], []
    for a in range(0, len(query_image), chunk):
        qi = query_image[a : a + chunk]
        sim = image_emb[qi] @ cand_emb.T
        same = cand[None, :] == qi[:, None]
        dup = (sim >= near_duplicate_cos) & ~same
        excluded = same | (groups[cand][None, :] == groups[qi][:, None]) | dup
        top, val = _topk(np.where(excluded, -np.inf, sim), k)
        images.append(np.where(top >= 0, cand[np.maximum(top, 0)], -1))
        cosines.append(np.where(top >= 0, val, np.nan))
        dups.append(dup.sum(axis=1))
    return CaseHits(np.vstack(images), np.vstack(cosines), np.concatenate(dups))


def pool_regions(tokens: np.ndarray, grid: int) -> np.ndarray:
    b, n, d = tokens.shape
    side = int(round(np.sqrt(n)))
    if side * side != n or side % grid:
        raise ValueError(f"{n} tokens is not a square grid divisible into {grid} x {grid}")
    f = side // grid
    return tokens.reshape(b, grid, f, grid, f, d).mean(axis=(2, 4)).reshape(b, grid * grid, d)
