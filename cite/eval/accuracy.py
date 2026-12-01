from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")
_ARTICLE = re.compile(r"^(a|an|the)\s+")


def strict_norm(text) -> str:
    t = _SPACE.sub(" ", _PUNCT.sub(" ", str(text).lower())).strip()
    return _ARTICLE.sub("", t)


def strict_correct(prediction, reference) -> bool:
    p = strict_norm(prediction)
    return bool(p) and p == strict_norm(reference)


def is_closed(dataset: str, answer, answer_type: str) -> bool:
    if dataset == "vqarad":
        return strict_norm(answer) in ("yes", "no")
    return str(answer_type).strip().upper() == "CLOSED"


@dataclass
class Accuracy:
    open: float
    closed: float
    avg: float
    overall: float
    n_open: int
    n_closed: int


def strict_accuracy(predictions: Sequence, references: Sequence, closed: Sequence[bool]) -> Accuracy:
    c = np.array([strict_correct(p, r) for p, r in zip(predictions, references)], dtype=float)
    k = np.asarray(closed, dtype=bool)
    if c.size != k.size:
        raise ValueError("predictions, references and closed must have the same length")

    def pct(x):
        return float(100 * x.mean()) if x.size else float("nan")

    o, cl = pct(c[~k]), pct(c[k])
    return Accuracy(open=o, closed=cl, avg=(o + cl) / 2, overall=pct(c), n_open=int((~k).sum()), n_closed=int(k.sum()))
