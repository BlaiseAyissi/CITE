"""Batches: images, overviews, facts, cases and training targets."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import torch
from PIL import Image

from ..config import PURSUIT, VL, VLConfig
from ..eval.accuracy import strict_norm
from .backbone import overview_image
from .pooldata import NegativeAnswers, PoolData


class VLCollator:
    def __init__(self, data: PoolData, cfg: VLConfig = VL, image_root=None, teacher: Optional[dict] = None, seed: int = 0,
                 relevance: Optional[dict] = None, overview_scale: Union[None, float, Sequence[float]] = None):
        self.data, self.cfg, self.teacher, self.relevance = data, cfg, teacher, relevance
        self.overview_scale = overview_scale
        self.root = Path(image_root) if image_root else None
        self.negative_answer = NegativeAnswers(data, seed)
        self._scale_rng = random.Random(seed)
        self._cache: Dict[tuple, Image.Image] = {}

    def path(self, image_index: int) -> Path:
        im = self.data.images[image_index]
        p = Path(im["path"])
        if p.exists() or self.root is None:
            return p
        if self.data.dataset == "slake":
            return self.root / "imgs" / im["image_id"] / "source.jpg"
        return self.root / p.name

    def image(self, image_index: int, size: int) -> Image.Image:
        key = (image_index, size)
        if key not in self._cache:
            self._cache[key] = Image.open(self.path(image_index)).convert("RGB").resize((size, size), Image.BICUBIC)
        return self._cache[key]

    def overview(self, image_index: int, scale: float) -> Image.Image:
        key = (image_index, "overview", scale)
        if key not in self._cache:
            self._cache[key] = overview_image(self.image(image_index, self.cfg.image_size), scale, PURSUIT.blank_level)
        return self._cache[key]

    def _scales(self, n: int) -> Optional[List[float]]:
        s = self.overview_scale
        if s is None:
            return None
        if isinstance(s, (int, float)):
            return [float(s)] * n
        return [self._scale_rng.choice(list(s)) for _ in range(n)]

    def _relevance(self, rows) -> Optional[torch.Tensor]:
        if self.relevance is None:
            return None
        missing = torch.full((self.data.layout.n_regions,), float("nan"))
        return torch.stack([torch.as_tensor(self.relevance.get(r["qid"], missing), dtype=torch.float32) for r in rows])

    def __call__(self, idx: Sequence[int]) -> dict:
        idx = list(idx)
        feats, avail = self.data.features(idx)
        rows = [self.data.rows[i] for i in idx]
        facts, c = self.data.facts, self.cfg
        scales = self._scales(len(rows))
        return {
            "index": idx,
            "feats": feats,
            "avail": avail,
            "questions": [r["question"] for r in rows],
            "answers": [str(r["answer"]) for r in rows],
            "neg_answers": [self.negative_answer(r) for r in rows],
            "closed": [self.data.closed(i) for i in idx],
            "image_ids": [r["image_id"] for r in rows],
            "query_images": [self.image(r["image_index"], c.image_size) for r in rows],
            "overview_scales": scales,
            "overview_images": None if scales is None else [self.overview(r["image_index"], s)
                                                            for r, s in zip(rows, scales)],
            "facts": [[facts[x["fact"]].text for x in r["concepts"]] for r in rows],
            "case_images": [[self.image(x["image"], c.case_image_size) for x in r["cases"]] for r in rows],
            "case_labels": [[list(x["labels"]) for x in r["cases"]] for r in rows],
            "answer_class": torch.tensor([self.data.answer_id.get(strict_norm(r["answer"]), -100) for r in rows]),
            "teacher": None if self.teacher is None else [self.teacher.get(r["qid"]) for r in rows],
            "cell_relevance": self._relevance(rows),
        }


def center_saliency(saliency: Mapping[str, torch.Tensor], train_qids: Sequence[str]) -> Dict[str, torch.Tensor]:
    norm = {q: v.float() / v.sum() for q, v in saliency.items() if float(v.sum()) > 0}
    train = [norm[q] for q in train_qids if q in norm]
    if not train:
        raise ValueError("no training question has a saliency map")
    prior = torch.stack(train).mean(0)
    return {q: (v - prior).clamp(min=0) for q, v in norm.items()}


def occlusion_relevance(drops: Mapping[str, torch.Tensor], min_drop: float) -> Dict[str, torch.Tensor]:
    return {q: v.float().clamp(min=0) for q, v in drops.items() if float(v.max()) > min_drop}


def to_device(batch: dict, device) -> dict:
    out = dict(batch)
    out["feats"] = {k: v.to(device) for k, v in batch["feats"].items()}
    for key in ("avail", "answer_class", "cell_relevance"):
        if batch.get(key) is not None:
            out[key] = batch[key].to(device)
    return out
