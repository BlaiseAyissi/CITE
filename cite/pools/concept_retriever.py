"""The trained fact retriever.

    score(fact) = alpha * log p(entity(fact) | image, question) + z(question . fact)

It predicts which entity a question is about, then ranks that entity's facts by similarity to the question.
Trained on the training split's knowledge questions; epoch and alpha are chosen on validation.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import LAYOUT, RETRIEVER, RetrieverConfig
from ..data.kg import Fact, fact_supports, match_key
from .retrieval import ZeroShotRetriever, top_concepts, zscore_rows


def fact_entities(facts: Sequence[Fact]) -> Tuple[np.ndarray, List[str]]:
    names: List[str] = []
    index: Dict[str, int] = {}
    fe = np.empty(len(facts), dtype=np.int64)
    for i, f in enumerate(facts):
        k = match_key(f.entity)
        if k not in index:
            index[k] = len(names)
            names.append(k)
        fe[i] = index[k]
    return fe, names


def entity_embeddings(fact_emb: np.ndarray, fact_entity: np.ndarray, n_entities: int) -> np.ndarray:
    e = np.zeros((n_entities, fact_emb.shape[1]))
    np.add.at(e, fact_entity, fact_emb)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


@dataclass
class EntityRetriever:
    w_img: np.ndarray
    w_q: np.ndarray
    scale: float
    alpha: float
    fact_entity: np.ndarray
    entity_names: List[str]
    entity_emb: np.ndarray
    name: str = "entity-v1"

    def entity_logits(self, image_emb: np.ndarray, question_emb: np.ndarray) -> np.ndarray:
        h = image_emb @ self.w_img + question_emb @ self.w_q
        h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
        return self.scale * h @ self.entity_emb.T

    def scores(self, image_emb, question_emb, fact_emb):
        lp = _log_softmax(self.entity_logits(image_emb, question_emb))
        return self.alpha * lp[:, self.fact_entity] + zscore_rows(question_emb @ fact_emb.T)

    def save(self, path) -> None:
        np.savez(path, w_img=self.w_img, w_q=self.w_q, scale=self.scale, alpha=self.alpha,
                 fact_entity=self.fact_entity, entity_names=np.array(self.entity_names),
                 entity_emb=self.entity_emb, name=self.name)

    @staticmethod
    def load(path: Path, facts: Sequence[Fact]) -> "EntityRetriever":
        z = np.load(path, allow_pickle=False)
        r = EntityRetriever(w_img=z["w_img"], w_q=z["w_q"], scale=float(z["scale"]), alpha=float(z["alpha"]),
                            fact_entity=z["fact_entity"], entity_names=[str(s) for s in z["entity_names"]],
                            entity_emb=z["entity_emb"], name=str(z["name"]))
        fe, names = fact_entities(facts)
        if len(fe) != len(r.fact_entity) or not np.array_equal(fe, r.fact_entity) or names != r.entity_names:
            raise ValueError(f"{path} was trained on a different set of facts")
        return r


def gold_fact_sets(rows: Sequence[dict], facts: Sequence[Fact]) -> List[Set[int]]:
    out = []
    for r in rows:
        t = tuple(r["triple"]) if r.get("triple") else None
        out.append({f.fact_id for f in facts if t and fact_supports(f, t, r["answer"])})
    return out


def support_at_k(retriever, image_emb, question_emb, fact_emb, gold: Sequence[Set[int]],
                 k: int = LAYOUT.n_concepts) -> float:
    """Share of questions with at least one gold fact among the k retrieved."""
    hits = top_concepts(image_emb, question_emb, fact_emb, k, retriever)
    return float(np.mean([bool(set(h.tolist()) & g) for h, g in zip(hits.fact, gold)])) if gold else float("nan")


@dataclass
class TrainHistory:
    best_epoch: int
    best_alpha: float
    best_val_support: float
    zero_shot_val_support: float
    curve: List[dict] = field(default_factory=list)


Split = Tuple[np.ndarray, np.ndarray, List[Set[int]]]  # image embeddings, question embeddings, gold fact sets


def train_entity_retriever(train: Split, val: Split, fact_emb: np.ndarray, facts: Sequence[Fact],
                           cfg: RetrieverConfig = RETRIEVER, k: int = LAYOUT.n_concepts,
                           log=print) -> Tuple[EntityRetriever, TrainHistory]:
    import torch

    torch.manual_seed(cfg.seed)
    fact_entity, names = fact_entities(facts)
    ent = entity_embeddings(fact_emb, fact_entity, len(names))

    def keep(split):
        img, q, gold = split
        m = np.array([bool(g) for g in gold])
        return img[m], q[m], [g for g in gold if g]

    tr_img, tr_q, tr_gold = keep(train)
    va_img, va_q, va_gold = keep(val)
    target = np.zeros((len(tr_gold), len(names)), dtype=bool)
    for i, g in enumerate(tr_gold):
        target[i, list({int(fact_entity[f]) for f in g})] = True

    eye = torch.eye(fact_emb.shape[1])
    w_img = torch.nn.Parameter(eye.clone())
    w_q = torch.nn.Parameter(eye.clone())
    log_scale = torch.nn.Parameter(torch.tensor(float(np.log(cfg.init_scale))))
    opt = torch.optim.Adam([w_img, w_q, log_scale], lr=cfg.lr)
    x_img, x_q = torch.tensor(tr_img, dtype=torch.float32), torch.tensor(tr_q, dtype=torch.float32)
    e = torch.tensor(ent, dtype=torch.float32)
    pos = torch.tensor(target)

    def snapshot(alpha: float) -> EntityRetriever:
        return EntityRetriever(w_img.detach().numpy().copy(), w_q.detach().numpy().copy(),
                               float(log_scale.detach().exp()), alpha, fact_entity, names, ent)

    zero_shot = support_at_k(ZeroShotRetriever(), va_img, va_q, fact_emb, va_gold, k)
    history = TrainHistory(0, float("nan"), -1.0, zero_shot)
    best: Optional[EntityRetriever] = None
    for epoch in range(cfg.epochs + 1):
        if epoch:
            h = torch.nn.functional.normalize(x_img @ w_img + x_q @ w_q, dim=1)
            logits = log_scale.exp() * h @ e.T
            loss = -(torch.logsumexp(logits.masked_fill(~pos, -1e9), 1) - torch.logsumexp(logits, 1)).mean()
            loss = loss + cfg.weight_decay * (((w_img - eye) ** 2).sum() + ((w_q - eye) ** 2).sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % cfg.eval_every:
            continue
        point = {"epoch": epoch, "loss": float(loss.detach()) if epoch else None}
        for alpha in cfg.alphas:
            r = snapshot(alpha)
            s = support_at_k(r, va_img, va_q, fact_emb, va_gold, k)
            point[f"val_support_alpha_{alpha:g}"] = round(s, 4)
            if s > history.best_val_support:
                history.best_val_support, history.best_epoch, history.best_alpha = s, epoch, alpha
                best = copy.deepcopy(r)
        history.curve.append(point)
        log(f"epoch {epoch:4d}  best val support@{k} {history.best_val_support:.3f} "
            f"(epoch {history.best_epoch}, alpha {history.best_alpha:g})")
    return best, history
