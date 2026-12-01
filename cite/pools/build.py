from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

from ..config import LAYOUT, POOLS
from ..data.kg import Fact, fact_supports
from ..data.records import SPLITS, Question, normalize_answer
from .encoders import Encoder
from .retrieval import CaseHits, ConceptHits, ConceptRetriever, ZeroShotRetriever, top_cases, top_concepts

ARRAYS = ("regions", "image_emb", "question_emb", "fact_emb", "case_text_emb")


@dataclass
class Pools:
    questions: List[Question]
    image_index: np.ndarray  # [Q]
    images: List[dict]
    facts: List[Fact]
    concepts: ConceptHits
    cases: CaseHits
    case_labels: Dict[int, List[str]]  # image index -> labels, training images only


def build_pools(questions: Sequence[Question], facts: Sequence[Fact], image_labels: Mapping[str, Sequence[str]],
                encoder: Encoder, out_dir, retriever: ConceptRetriever = None, n_concepts: int = LAYOUT.n_concepts,
                n_cases: int = LAYOUT.n_cases, near_duplicate_cos: float = POOLS.near_duplicate_cos, log=print) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    questions = list(questions)

    images: Dict[str, dict] = {}
    for q in questions:
        im = images.setdefault(q.image_id, {"image_id": q.image_id, "path": q.image_path, "group": q.group, "splits": []})
        if q.split not in im["splits"]:
            im["splits"].append(q.split)
    image_list = list(images.values())
    index_of = {im["image_id"]: i for i, im in enumerate(image_list)}
    image_index = np.array([index_of[q.image_id] for q in questions])
    case_idx = np.array([i for i, im in enumerate(image_list) if "train" in im["splits"]])
    case_labels = {int(i): list(image_labels.get(image_list[i]["image_id"], [])) for i in case_idx}
    case_texts = [", ".join(case_labels[int(i)]) or POOLS.no_labels_text for i in case_idx]

    key = _cache_key(encoder.name, image_list, questions, facts, case_texts)
    arrays = _load_cache(out, key)
    if arrays is None:
        log(f"encoding {len(image_list)} images")
        regions, image_emb = encoder.encode_images([im["path"] for im in image_list])
        log(f"encoding {len(questions)} questions, {len(facts)} facts, {len(case_texts)} case label texts")
        arrays = {
            "regions": regions.astype(np.float16), "image_emb": image_emb.astype(np.float32),
            "question_emb": encoder.encode_texts([q.question for q in questions]).astype(np.float32),
            "fact_emb": encoder.encode_texts([f.text for f in facts]).astype(np.float32),
            "case_text_emb": encoder.encode_texts(case_texts).astype(np.float32),
        }
        for name in ARRAYS:
            np.save(out / f"{name}.npy", arrays[name])
    else:
        log("reusing the cached encodings")
    return retrieve_and_write(out, questions, facts, image_list, image_index, case_idx, case_labels, case_texts, arrays,
                              retriever or ZeroShotRetriever(), n_concepts, n_cases, near_duplicate_cos,
                              {"encoder": encoder.name, "encoded_key": key}, t0, log)


def retrieve_and_write(out: Path, questions: Sequence[Question], facts: Sequence[Fact], image_list: List[dict],
                       image_index: np.ndarray, case_idx: np.ndarray, case_labels: Dict[int, List[str]],
                       case_texts: List[str], arrays: Mapping[str, np.ndarray], retriever: ConceptRetriever,
                       n_concepts: int, n_cases: int, near_duplicate_cos: float, meta_extra: Mapping, t0: float,
                       log=print) -> dict:
    log(f"retrieving facts ({retriever.name}) and cases")
    image_emb = arrays["image_emb"]
    concepts = top_concepts(image_emb[image_index], arrays["question_emb"], arrays["fact_emb"], n_concepts, retriever)
    cases = top_cases(image_index, image_emb, [im["group"] for im in image_list], case_idx, n_cases, near_duplicate_cos)
    if np.any((cases.image == image_index[:, None]) & (cases.image >= 0)):
        raise AssertionError("a question was offered its own image as a prior case")
    pools = Pools(list(questions), image_index, image_list, list(facts), concepts, cases, case_labels)

    _write_json(out / "images.json", image_list)
    _write_json(out / "facts.json", [f.to_dict() for f in facts])
    _write_json(out / "case_images.json", [
        {"image": int(i), "image_id": image_list[i]["image_id"], "labels": case_labels[int(i)], "text": t}
        for i, t in zip(case_idx, case_texts)])
    with open(out / "questions.jsonl", "w", encoding="utf-8") as f:
        for i in range(len(questions)):
            f.write(json.dumps(_question_row(pools, i)) + "\n")

    report = coverage(pools)
    _write_json(out / "meta.json", {
        **meta_extra, "retriever": retriever.name, "n_images": len(image_list), "n_questions": len(questions),
        "n_facts": len(facts), "n_case_images": int(len(case_idx)), "region_shape": list(arrays["regions"].shape[1:]),
        "embedding_dim": int(image_emb.shape[1]), "n_concepts": n_concepts, "n_cases": n_cases,
        "near_duplicate_cos": near_duplicate_cos, "build_seconds": round(time.time() - t0, 1)})
    _write_json(out / "report.json", report)
    return report


def _cache_key(encoder_name, images, questions, facts, case_texts) -> str:
    h = hashlib.sha1()
    for part in (encoder_name, [im["path"] for im in images], [q.question for q in questions],
                 [f.text for f in facts], case_texts):
        h.update(json.dumps(part, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _load_cache(out: Path, key: str):
    meta = out / "meta.json"
    if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")).get("encoded_key") != key:
        return None
    if not all((out / f"{n}.npy").exists() for n in ARRAYS):
        return None
    return {n: np.load(out / f"{n}.npy") for n in ARRAYS}


def _question_row(p: Pools, i: int) -> dict:
    row = p.questions[i].to_dict()
    row["image_index"] = int(p.image_index[i])
    row["concepts"] = [{"fact": int(f), "score": round(float(s), 4)}
                       for f, s in zip(p.concepts.fact[i], p.concepts.score[i]) if f >= 0]
    row["cases"] = [{"image": int(im), "image_id": p.images[im]["image_id"], "labels": p.case_labels[int(im)],
                     "image_cos": round(float(c), 4)}
                    for im, c in zip(p.cases.image[i], p.cases.image_cos[i]) if im >= 0]
    return row


def coverage(p: Pools) -> dict:
    ceiling_cache: Dict[tuple, bool] = {}
    qs = p.questions

    def cited(i):
        return [p.facts[f] for f in p.concepts.fact[i] if f >= 0]

    def labels(i):
        return {normalize_answer(l) for im in p.cases.image[i] if im >= 0 for l in p.case_labels[int(im)]}

    def ceiling(q):
        key = (q.triple, q.answer)
        if key not in ceiling_cache:
            ceiling_cache[key] = any(fact_supports(f, q.triple, q.answer) for f in p.facts)
        return ceiling_cache[key]

    out = {}
    for split in SPLITS:
        rows = [i for i, q in enumerate(qs) if q.split == split]
        if not rows:
            continue
        kv = [i for i in rows if qs[i].triple]
        opn = [i for i in rows if qs[i].answer_type == "OPEN" and not qs[i].triple]
        out[split] = {
            "questions": len(rows),
            "knowledge_questions": len(kv),
            "concept_support": _share([any(fact_supports(f, qs[i].triple, qs[i].answer) for f in cited(i)) for i in kv]),
            "concept_ceiling": _share([ceiling(qs[i]) for i in kv]),
            "concept_entity": _share([normalize_answer(qs[i].answer) in {normalize_answer(f.entity) for f in cited(i)}
                                      for i in opn]),
            "case_entity": _share([normalize_answer(qs[i].answer) in labels(i) for i in rows]),
            "case_top1_image_cos": round(float(np.nanmean(p.cases.image_cos[rows, 0])), 4),
            "near_duplicates_excluded_mean": round(float(p.cases.n_near_duplicates[rows].mean()), 2),
            "empty_case_slots": int((p.cases.image[rows] < 0).sum()),
        }
    return out


def _share(flags: List[bool]):
    return round(float(np.mean(flags)), 4) if flags else None


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def load_pools(out_dir) -> dict:
    d = Path(out_dir)

    def read(name):
        return json.loads((d / name).read_text(encoding="utf-8"))

    out = {
        "meta": read("meta.json"),
        "images": read("images.json"),
        "facts": [Fact(**f) for f in read("facts.json")],
        "case_images": read("case_images.json"),
        "questions": [json.loads(line) for line in (d / "questions.jsonl").read_text(encoding="utf-8").splitlines()],
    }
    for name in ARRAYS:
        out[name] = np.load(d / f"{name}.npy", mmap_mode="r" if name == "regions" else None)
    return out
