import hashlib
import json

import numpy as np
import pytest

from cite.data.kg import Fact, fact_supports, load_slake_kg
from cite.data.records import Question, normalize_answer
from cite.data.vqarad import load_vqarad, load_vqarad_image_labels
from cite.pools.build import build_pools, load_pools
from cite.pools.concept_retriever import EntityRetriever, entity_embeddings, fact_entities, support_at_k
from cite.pools.retrieval import ZeroShotRetriever, pool_regions, top_cases, top_concepts, zscore_rows

D = 16


def _vec(text: str) -> np.ndarray:
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=D)
    return v / np.linalg.norm(v)


class FakeEncoder:

    name = "fake"

    def __init__(self):
        self.calls = 0

    def encode_images(self, paths):
        self.calls += 1
        pooled = np.stack([_vec("img:" + p) for p in paths])
        regions = np.stack([np.tile(_vec("reg:" + p), (49, 1)) for p in paths])
        return regions, pooled

    def encode_texts(self, texts):
        self.calls += 1
        return np.stack([_vec(t.split()[0].lower()) for t in texts])


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---------------------------------------------------------------- retrieval


def test_zscore_rows():
    z = zscore_rows(np.array([[1.0, 2.0, 3.0]]))
    assert z[0] == pytest.approx([-1.2247, 0.0, 1.2247], abs=1e-4)
    assert (zscore_rows(np.ones((1, 3))) == 0).all()


def test_pool_regions_averages_blocks():
    tokens = np.arange(14 * 14, dtype=float).reshape(1, 196, 1)
    r = pool_regions(tokens, 7)
    assert r.shape == (1, 49, 1)
    assert r[0, 0, 0] == pytest.approx(np.mean([0, 1, 14, 15]))
    assert r[0, 48, 0] == pytest.approx(np.mean([180, 181, 194, 195]))
    with pytest.raises(ValueError):
        pool_regions(np.zeros((1, 195, 1)), 7)


def test_top_concepts_prefers_matching_fact():
    facts = _unit(np.eye(4))
    img = _unit([[1.0, 0.1, 0, 0]])
    q = _unit([[0.9, 0, 0.2, 0]])
    hits = top_concepts(img, q, facts, k=2, retriever=ZeroShotRetriever((1.0, 1.0)))
    assert hits.fact[0, 0] == 0
    padded = top_concepts(img, q, facts, k=6)
    assert (padded.fact[0, 4:] == -1).all() and np.isneginf(padded.score[0, 4:]).all()


def test_top_cases_excludes_own_image_group_and_duplicates():
    # images: 0 query, 1 same group as 0, 2 near-duplicate of 0, 3 and 4 ordinary, 5 not a candidate
    img = _unit([[1, 0, 0], [1, 0.05, 0], [1, 0.01, 0], [0.6, 0.8, 0], [0, 0.3, 1], [1, 0.02, 0.001]])
    groups = ["p0", "p0", "p2", "p3", "p4", "p5"]
    hits = top_cases(np.array([0]), img, groups, candidates=np.array([0, 1, 2, 3, 4]), k=3, near_duplicate_cos=0.999)
    assert hits.image[0].tolist() == [3, 4, -1]  # 0 own, 1 same patient, 2 near-duplicate, 5 not allowed
    assert hits.n_near_duplicates[0] == 1  # only image 2 (cos 0.99995); image 1 (0.99875) is dropped by group
    assert hits.image_cos[0, 0] == pytest.approx(0.6) and np.isnan(hits.image_cos[0, 2])


# ---------------------------------------------------------------- knowledge facts


def test_fact_supports_three_question_shapes():
    lung = Fact(0, "Lung", "function", "breathe", "organ", None, None)
    heart = Fact(1, "Heart", "belong to", "Circulatory System", "organ", None, None)
    assert fact_supports(lung, ("vhead", "effect", "ktail"), "Breathe")
    assert fact_supports(heart, ("vhead", "belong to", "circulatory system"), "Heart")
    assert fact_supports(lung, ("vhead", "can", "breathe"), "No")  # yes/no: the fact that decides it
    assert not fact_supports(heart, ("vhead", "belong to", "respiratory system"), "Heart")
    assert fact_supports(Fact(2, "Eye", "belong to", "Sensory Organ", "organ", None, None),
                         ("vhead", "belong to", "sensory organs"), "Eyes")
    assert not fact_supports(lung, None, "breathe")


def test_load_slake_kg(tmp_path):
    (tmp_path / "en_disease.csv").write_text(
        "disease#attribute#value\nFlu#description#a viral infection\nFlu#cause#virus\nFlu#cause#virus\n", encoding="utf-8")
    (tmp_path / "en_organ.csv").write_text("organ#attribute#value\nLung#function#breathe\n", encoding="utf-8")
    (tmp_path / "en_organ_rel.csv").write_text("organ#attribute#value\nLung#belong to#Respiratory System\n", encoding="utf-8")
    facts = load_slake_kg(tmp_path)
    assert [f.text for f in facts] == [
        "Flu | description | a viral infection", "Flu | cause | virus", "Lung | function | breathe",
        "Lung | belong to | Respiratory System"]
    assert facts[1].definition == "a viral infection"


def test_normalize_answer():
    assert normalize_answer(" Quit smoking,  enhance fitness. ") == "quit smoking enhance fitness"


# ---------------------------------------------------------------- VQA-RAD split


def test_vqarad_validation_is_image_disjoint(tmp_path):
    rows = []
    for i in range(40):  # 40 images x 5 questions; images 0-9 also in test
        for j in range(5):
            rows.append({"qid": len(rows), "image_name": f"synpic{i}.jpg", "phrase_type": "freeform",
                         "question": "q", "answer": "Yes", "answer_type": "CLOSED ", "question_type": "PRES",
                         "image_organ": "CHEST" if i % 2 else "HEAD"})
    for i in range(10):
        rows.append({"qid": len(rows), "image_name": f"synpic{i}.jpg", "phrase_type": "test_freeform",
                     "question": "q", "answer": 2, "answer_type": "OPEN", "question_type": "COUNT",
                     "image_organ": "CHEST" if i % 2 else "HEAD"})
    path = tmp_path / "rad.json"
    path.write_text(json.dumps(rows))
    qs = load_vqarad(path, tmp_path, val_questions=20, seed=0)
    by = {s: {q.image_id for q in qs if q.split == s} for s in ("train", "val", "test")}
    assert not by["val"] & by["train"] and not by["val"] & by["test"]
    assert sum(q.split == "val" for q in qs) == 20 and sum(q.split == "test" for q in qs) == 10
    assert {q.answer_type for q in qs} == {"OPEN", "CLOSED"} and "2" in {q.answer for q in qs}
    labels = load_vqarad_image_labels(path)
    assert labels["synpic1"] == ["chest"] and labels["synpic0"] == ["head"]


# ---------------------------------------------------------------- trained retriever


def _entity_world(seed=0, n_entities=6, facts_per_entity=4, n=300):
    """Facts belong to entities; the image (not the question) says which entity is asked about."""
    r = np.random.default_rng(seed)
    facts, emb = [], []
    for e in range(n_entities):
        for j in range(facts_per_entity):
            facts.append(Fact(len(facts), f"E{e}", f"rel{j}", f"v{e}-{j}", "organ", None, None))
            emb.append(r.normal(size=D))
    fact_emb = _unit(np.array(emb))
    fe, names = fact_entities(facts)
    ent = entity_embeddings(fact_emb, fe, len(names))
    rot = np.linalg.qr(r.normal(size=(D, D)))[0]  # images live in a rotated space: zero-shot fails
    ent_of = r.integers(0, n_entities, n)
    rel_of = r.integers(0, facts_per_entity, n)
    img = _unit(ent[ent_of] @ rot + 0.05 * r.normal(size=(n, D)))
    rel_dir = _unit(r.normal(size=(facts_per_entity, D)))
    fact_emb = _unit(fact_emb + 0.8 * rel_dir[np.arange(len(facts)) % facts_per_entity])  # questions share a relation direction
    q = _unit(rel_dir[rel_of] + 0.05 * r.normal(size=(n, D)))
    gold = [{int(e * facts_per_entity + j)} for e, j in zip(ent_of, rel_of)]
    return facts, fact_emb, img, q, gold


def test_fact_entities_and_embeddings():
    facts, fact_emb, *_ = _entity_world()
    fe, names = fact_entities(facts)
    assert names == [f"e{i}" for i in range(6)] and fe.tolist()[:5] == [0, 0, 0, 0, 1]
    ent = entity_embeddings(fact_emb, fe, len(names))
    assert np.allclose(np.linalg.norm(ent, axis=1), 1.0)


def test_trained_retriever_beats_zero_shot_and_round_trips(tmp_path):
    pytest.importorskip("torch")
    from cite.config import RetrieverConfig
    from cite.pools.concept_retriever import train_entity_retriever

    facts, fact_emb, img, q, gold = _entity_world()
    tr, va = slice(0, 200), slice(200, 300)
    cfg = RetrieverConfig(lr=1e-2, weight_decay=1e-4, epochs=150, eval_every=10, alphas=(1.0, 4.0))
    r, hist = train_entity_retriever((img[tr], q[tr], gold[tr]), (img[va], q[va], gold[va]), fact_emb, facts, cfg, k=2,
                                     log=lambda *_: None)
    assert hist.zero_shot_val_support < 0.6
    assert hist.best_val_support > 0.9 and hist.best_val_support > hist.zero_shot_val_support + 0.3
    r.save(tmp_path / "r.npz")
    loaded = EntityRetriever.load(tmp_path / "r.npz", facts)
    assert support_at_k(loaded, img[va], q[va], fact_emb, gold[va], k=2) == pytest.approx(hist.best_val_support)
    with pytest.raises(ValueError):
        EntityRetriever.load(tmp_path / "r.npz", facts[:-1])


# ---------------------------------------------------------------- end to end


def _questions():
    qs = []
    for i in range(12):
        split = "train" if i < 8 else ("val" if i < 10 else "test")
        for j, (text, ans) in enumerate([("what organ is this", "Lung"), ("is this normal", "Yes")]):
            qs.append(Question(f"{i}-{j}", "toy", split, f"img{i}", f"path/{i}.jpg", text, ans,
                               "OPEN" if j == 0 else "CLOSED", "Organ", f"img{i}"))
    qs.append(Question("k", "toy", "test", "img11", "path/11.jpg", "function of this organ", "breathe",
                       "OPEN", "KG", "img11", ("vhead", "function", "ktail")))
    return qs


LABELS = {f"img{i}": (["Lung", "Heart"] if i % 2 else []) for i in range(12)}


def test_build_and_load_round_trip(tmp_path):
    facts = [Fact(0, "Lung", "function", "breathe", "organ", "air organ", None),
             Fact(1, "Liver", "function", "detoxify", "organ", None, None)]
    enc = FakeEncoder()
    report = build_pools(_questions(), facts, LABELS, enc, tmp_path, n_concepts=2, n_cases=4, log=lambda *_: None)
    p = load_pools(tmp_path)

    assert p["regions"].shape == (12, 49, D) and p["regions"].dtype == np.float16
    assert len(p["questions"]) == 25 and p["question_emb"].shape == (25, D)
    assert [c["image_id"] for c in p["case_images"]] == [f"img{i}" for i in range(8)]  # training images only
    assert p["case_text_emb"].shape == (8, D)
    assert p["case_images"][1]["text"] == "Lung, Heart" and p["case_images"][0]["text"] == "no labeled structures"
    for row in p["questions"]:
        assert all(c["image"] != row["image_index"] for c in row["cases"])
        assert all(c["image"] < 8 for c in row["cases"])
        assert set(row["cases"][0]) == {"image", "image_id", "labels", "image_cos"}  # no answer anywhere
        assert len(row["concepts"]) == 2 and len(row["cases"]) == 4
    assert report["test"]["knowledge_questions"] == 1 and report["test"]["concept_ceiling"] == 1.0
    assert report["test"]["concept_support"] == 1.0  # only two facts, both retrieved
    assert 0.0 <= report["test"]["case_entity"] <= 1.0
    assert p["meta"]["n_case_images"] == 8 and p["facts"][0].definition == "air organ"

    # a rerun with the same inputs reuses the cached encodings
    calls = enc.calls
    build_pools(_questions(), facts, LABELS, enc, tmp_path, n_concepts=2, n_cases=4, log=lambda *_: None)
    assert enc.calls == calls


# ---------------------------------------------------------------- SLAKE expert masks (H3 ground truth)


def test_slake_target_from_mask(tmp_path):
    from PIL import Image

    from cite.data.slake import load_slake_mask_names, slake_target

    (tmp_path / "mask.txt").write_text("70:Liver\n215:Left Lung\n225:Right Lung\n", encoding="utf-8")
    m = np.zeros((10, 10), dtype=np.uint8)
    m[:3, :3], m[5:, :2], m[5:, 8:] = 70, 215, 225
    (tmp_path / "imgs" / "xmlab1").mkdir(parents=True)
    Image.fromarray(np.stack([m, m, m, np.full_like(m, 255)], -1)).save(tmp_path / "imgs" / "xmlab1" / "mask.png")
    names = load_slake_mask_names(tmp_path)
    assert names[70] == "Liver"
    got, mask = slake_target(tmp_path, "xmlab1", "Does the picture contain liver? Yes", names)
    assert got == ["Liver"] and mask.sum() == 9
    got, mask = slake_target(tmp_path, "xmlab1", "Where is the lung? Left", names)
    assert got == ["Left Lung", "Right Lung"] and mask.sum() == 20  # generic name covers both sides
    assert slake_target(tmp_path, "xmlab1", "Does it contain heart? No", names) == ([], None)


def test_vqarad_uses_a_given_split(tmp_path):
    rows = [{"qid": i, "image_name": f"synpic{i % 3}.jpg", "phrase_type": "freeform", "question": "q", "answer": "yes",
             "answer_type": "CLOSED", "question_type": "PRES", "image_organ": "HEAD", "split": s}
            for i, s in enumerate(["train", "train", "val", "test"])]
    path = tmp_path / "rad.json"
    path.write_text(json.dumps(rows))
    qs = load_vqarad(path, tmp_path, val_questions=999)
    assert [q.split for q in qs] == ["train", "train", "val", "test"]  # taken as given, not recomputed
