"""A built pool as model inputs."""
from __future__ import annotations

import random
from typing import Dict, List, Sequence

import numpy as np
import torch

from ..eval.accuracy import is_closed, strict_norm
from ..pools.build import load_pools
from ..units import UnitLayout

UNIT_TYPES = ("regions", "concepts", "cases", "question")


class PoolData:
    def __init__(self, pools_dir):
        p = load_pools(pools_dir)
        self.rows: List[dict] = p["questions"]
        self.dataset = self.rows[0]["dataset"]
        self.facts = p["facts"]
        self.images = p["images"]
        self.regions = p["regions"]
        self.image_emb = p["image_emb"]
        self.fact_emb = p["fact_emb"]
        self.case_text_emb = p["case_text_emb"]
        self.question_emb = p["question_emb"]
        self.case_row = {c["image"]: i for i, c in enumerate(p["case_images"])}
        self.layout = UnitLayout.from_meta(p["meta"])
        d = self.fact_emb.shape[1]
        self.dims = {"regions": p["meta"]["region_shape"][1], "concepts": d, "cases": 2 * d, "question": d}
        self.answer_vocab = sorted({strict_norm(r["answer"]) for r in self.rows if r["split"] == "train"})
        self.answer_id = {a: i for i, a in enumerate(self.answer_vocab)}

    def split(self, name: str) -> List[int]:
        return [i for i, r in enumerate(self.rows) if r["split"] == name]

    def closed(self, i: int) -> bool:
        r = self.rows[i]
        return is_closed(self.dataset, r["answer"], r["answer_type"])

    def features(self, idx: Sequence[int]):
        rows = [self.rows[i] for i in idx]
        lay = self.layout
        b, d = len(rows), self.fact_emb.shape[1]
        regions = np.asarray(self.regions[[r["image_index"] for r in rows]], dtype=np.float32)
        concepts = np.zeros((b, lay.n_concepts, d), dtype=np.float32)
        cases = np.zeros((b, lay.n_cases, 2 * d), dtype=np.float32)
        avail = np.ones((b, lay.n_units), dtype=bool)
        avail[:, lay.concepts] = False
        avail[:, lay.cases] = False
        for i, r in enumerate(rows):
            for j, c in enumerate(r["concepts"][: lay.n_concepts]):
                concepts[i, j] = self.fact_emb[c["fact"]]
                avail[i, lay.concepts.start + j] = True
            for j, c in enumerate(r["cases"][: lay.n_cases]):
                cases[i, j] = np.concatenate([self.image_emb[c["image"]], self.case_text_emb[self.case_row[c["image"]]]])
                avail[i, lay.cases.start + j] = True
        question = self.question_emb[list(idx)][:, None, :].astype(np.float32)
        feats = {"regions": regions, "concepts": concepts, "cases": cases, "question": question}
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in feats.items()}, torch.from_numpy(avail)


class NegativeAnswers:

    def __init__(self, data: PoolData, seed: int = 0):
        self.rng = random.Random(seed)
        pools: Dict[str, set] = {}
        for r in data.rows:
            if r["split"] == "train":
                pools.setdefault(r["content_type"], set()).add(str(r["answer"]))
        self.by_type = {k: sorted(v) for k, v in pools.items()}
        self.all = sorted({a for v in pools.values() for a in v})

    def __call__(self, r: dict) -> str:
        a = strict_norm(r["answer"])
        if a in ("yes", "no"):
            return "No" if a == "yes" else "Yes"
        cands = [x for x in self.by_type.get(r["content_type"], []) if strict_norm(x) != a]
        cands = cands or [x for x in self.all if strict_norm(x) != a]
        return self.rng.choice(cands)
