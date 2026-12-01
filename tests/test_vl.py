from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from cite.config import VL  # noqa: E402
from cite.vl import (Item, VLCite, VLTeacher, cell_of_rows, center_saliency, encode, mask_query_images, messages,  # noqa: E402
                     tiny_vl, to_device)
from cite.vl.backbone import per_image_vision  # noqa: E402
from cite.vl.inputs import kd_loss  # noqa: E402
from cite.vl.runtime import load_trainable_state, trainable_state  # noqa: E402
from cite.vl.selector import IterativeGrounding, pretrain_region_scorer  # noqa: E402


@pytest.fixture
def cite(proc, data):
    torch.manual_seed(0)
    return VLCite(tiny_vl(len(proc.tokenizer), seed=0), proc, data.dims, len(data.answer_vocab), data.layout)


@pytest.fixture
def teacher(proc, data):
    torch.manual_seed(0)
    return VLTeacher(tiny_vl(len(proc.tokenizer), seed=0), proc, data.layout)


# ---------------------------------------------------------------- pixels and prompts


def test_cell_of_rows_matches_the_processor(proc):
    a = np.zeros((392, 392, 3), dtype=np.uint8)
    for c in range(49):
        r, k = divmod(c, 7)
        a[r * 56 : (r + 1) * 56, k * 56 : (k + 1) * 56] = c * 5
    enc = encode(proc, [Item(messages(VL, "q"), [Image.fromarray(a)])], VL)
    pv, thw = enc["pixel_values"], enc["image_grid_thw"]
    ip = proc.image_processor
    level = ((pv[:, 0].float() * ip.image_std[0] + ip.image_mean[0]) * 255).round().int()
    _, h, w = thw[0].tolist()
    assert (h, w) == (28, 28) and pv.shape[0] == 784
    assert torch.equal(level, cell_of_rows(h, w, 7) * 5)


def test_mask_blends_by_cell_and_leaves_cases(proc):
    img, case = Image.new("RGB", (392, 392), (200, 30, 90)), Image.new("RGB", (196, 196), (10, 250, 10))
    enc = encode(proc, [Item(messages(VL, "q", case_labels=["Liver"], n_images=2), [img, case])], VL)
    pv, thw = enc["pixel_values"], enc["image_grid_thw"]
    z = torch.zeros(1, 49)
    z[0, 0] = 1.0
    out = mask_query_images(pv, thw, [0], z, 7)
    cells = cell_of_rows(28, 28, 7)
    assert torch.allclose(out[:784][cells == 0], pv[:784][cells == 0]) and torch.all(out[:784][cells != 0] == 0)
    assert torch.equal(out[784:], pv[784:])


def test_labels_cover_the_answer_and_end_token(proc):
    img = Image.new("RGB", (392, 392))
    items = [Item(messages(VL, "where?"), [img], "Left Lung"), Item(messages(VL, "is it CT?"), [img], "Yes")]
    for left in (False, True):
        enc = encode(proc, items, VL, left_pad=left)
        for i, want in enumerate(["Left Lung", "Yes"]):
            ids = enc["input_ids"][i][enc["labels"][i] != -100]
            assert proc.tokenizer.decode(ids) == want + "<|im_end|>"


def test_per_image_vision_matches_batched(proc):
    torch.manual_seed(0)
    m = tiny_vl(len(proc.tokenizer), seed=0)
    vis = next(mod for n, mod in m.named_modules() if n.endswith("visual"))
    pv, thw = torch.randn(784 + 196, 1176), torch.tensor([[1, 28, 28], [1, 14, 14]])
    split = vis(pv, grid_thw=thw)
    vis.forward = type(vis).forward.__get__(vis)
    vis._per_image = False
    whole = vis(pv, grid_thw=thw)

    def emb(o):
        if isinstance(o, torch.Tensor):
            return o
        return o["pooler_output"] if o.get("pooler_output") is not None else o["last_hidden_state"]

    assert torch.allclose(emb(split), emb(whole), atol=1e-5)
    per_image_vision(m)


def test_kd_loss_against_a_cached_teacher():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.full((2, 6), -100)
    labels[0, 3:5], labels[1, 4:6] = torch.tensor([1, 2]), torch.tensor([3, 4])
    pos = [torch.nonzero(labels[i, 1:] != -100).squeeze(-1) for i in range(2)]
    own = [(torch.arange(11).repeat(2, 1).int(), torch.log_softmax(logits[i, p], -1)) for i, p in enumerate(pos)]
    assert float(kd_loss(logits, labels, own)) == pytest.approx(0.0, abs=1e-5)
    assert float(kd_loss(logits * 0, labels, own)) > 0.01
    assert float(kd_loss(logits, labels, [None, None])) == 0.0


# ---------------------------------------------------------------- one-shot CITE


def test_sufficiency_by_construction(cite, data, collator):
    """With the citations fixed, nothing outside them changes the probability of the answer."""
    cite.eval()
    b = collator()(data.split("test")[:2])
    read = cite.gate.select(cite.selector(b)[0], b["avail"])
    lp = cite.answer_logprob(b, read, b["answers"])
    lay, imgs = data.layout, []
    for i, im in enumerate(b["query_images"]):
        a = np.array(im).copy()
        for c in range(49):
            if not read[i, c]:
                r, k = divmod(c, 7)
                a[r * 56 : (r + 1) * 56, k * 56 : (k + 1) * 56] = np.random.randint(0, 255, (56, 56, 3))
        imgs.append(Image.fromarray(a))
    facts = [[f if read[i, lay.concepts.start + j] else "Scrambled | fact | text" for j, f in enumerate(fs)]
             for i, fs in enumerate(b["facts"])]
    cases = [[im if read[i, lay.cases.start + j] else Image.new("RGB", (196, 196), (255, 0, 0)) for j, im in enumerate(cs)]
             for i, cs in enumerate(b["case_images"])]
    b2 = dict(b, query_images=imgs, facts=facts, case_images=cases)
    assert torch.allclose(lp, cite.answer_logprob(b2, read, b["answers"]), atol=1e-4)


def test_cite_trains_and_predicts(cite, data, collator):
    b = to_device(collator(seed=0)(data.split("train")[:3]), "cpu")
    cite.train()
    out = cite(b)
    for k in ("lm", "kd", "reinforce", "support", "step", "cons"):
        assert torch.isfinite(out[k]), k
    out["loss"].backward()
    assert float(cite.gate.score.weight.grad.abs().sum()) > 0
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in cite.region_scorer.parameters())
    assert any(p.grad is not None for n, p in cite.named_parameters() if "lora" in n)
    cite.eval()
    c, lay = cite.predict(b)["cited"], data.layout
    assert c[:, lay.regions].sum(1).tolist() == [VL.region_quota] * 3
    assert c[:, lay.concepts].sum(1).tolist() == [2] * 3 and c[:, lay.cases].sum(1).tolist() == [1] * 3


def test_support_loss_is_finite(cite, data, collator):
    cite.vcfg = replace(VL, support_every=1)
    cite.train()
    out = cite(to_device(collator(seed=0)(data.split("train")[:3]), "cpu"))
    assert torch.isfinite(out["support"]) and float(out["support"]) > 0


def test_gate_draws_the_inference_counts(cite, data, collator):
    lay = data.layout
    b = collator()(data.split("train")[:4])
    avail = b["avail"].clone()
    avail[0, lay.concepts.start + 1 : lay.concepts.stop] = False  # row 0 has a single fact
    a, _, _ = cite.selector({**b, "avail": avail})
    z, disc, logp = cite.gate.sample(a, avail)
    assert z.sum(1).tolist() == [VL.region_quota] * 4
    assert disc[:, : lay.n_concepts].sum(1).tolist() == [1, 2, 2, 2] and disc[:, lay.n_concepts :].sum(1).tolist() == [1] * 4
    assert not (disc & ~avail[:, lay.n_regions :]).any() and torch.isfinite(logp).all()


def test_gate_log_prob_matches_draw_frequencies(cite, data):
    lay, n = data.layout, 6000
    scores = torch.tensor([2.0, 1.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    a = torch.full((n, lay.n_units), -1.0)
    a[:, lay.concepts] = scores
    torch.manual_seed(0)
    _, disc, logp = cite.gate.sample(a, torch.ones(n, lay.n_units, dtype=torch.bool))
    both = disc[:, 0] & disc[:, 1]
    w = scores.exp()
    ordered = [w[0] / w.sum() * w[1] / (w.sum() - w[0]), w[1] / w.sum() * w[0] / (w.sum() - w[1])]
    assert abs(float(both.float().mean()) - float(sum(ordered))) < 0.02
    fact_lp = (logp - torch.log(torch.tensor(0.25)))[both][:50]  # the case slot is one draw among 4 equal scores
    assert all(min(abs(float(x) - float(torch.log(o))) for o in ordered) < 1e-4 for x in fact_lp)


def test_region_scorer_pretraining_teaches_which_cells_to_cite(cite, data, collator):
    idx = data.split("train")[:6]
    want = [20, 21, 22, 27, 28, 29]
    target = torch.zeros(49)
    target[want] = 1.0
    rel = {data.rows[i]["qid"]: target for i in idx[:5]}
    hist = pretrain_region_scorer(cite.region_scorer, data, rel, idx, idx, replace(VL, region_scorer_epochs=60))
    assert len(hist) == 60 and min(h["val_ce"] for h in hist) < hist[0]["val_ce"] - 0.5
    b = collator()(idx)
    cited = cite.gate.select(cite.selector(b)[0], b["avail"])
    assert all(cited[i, want].all() for i in range(5))
    with pytest.raises(ValueError):
        pretrain_region_scorer(cite.region_scorer, data, {}, idx, idx)


def test_relevance_loss_skips_questions_without_a_map(cite, data, collator):
    a = cite.selector(collator()(data.split("train")[:2]))[0]
    rel = torch.zeros(2, 49)
    rel[0, 5] = 1.0
    rel[1] = float("nan")
    assert torch.isfinite(cite.relevance_loss(a, rel)) and float(cite.relevance_loss(a, None)) == 0.0


def test_grounding_ignores_unavailable_units():
    torch.manual_seed(0)
    igm = IterativeGrounding(6, 32, 4, 2, 3).eval()
    z = torch.randn(2, 6, 32)
    avail = torch.tensor([[True] * 6, [True, True, True, False, False, True]])
    states = igm(z, avail)
    z2 = z.clone()
    z2[1, 3] += 10.0
    assert len(states) == 4
    assert torch.allclose(states[-1][1, avail[1]], igm(z2, avail)[-1][1, avail[1]], atol=1e-5)


def test_checkpoint_round_trip(cite):
    state = trainable_state(cite)
    for p in cite.parameters():
        if p.requires_grad:
            p.data.add_(1.0)
    load_trainable_state(cite, state)
    assert all(torch.equal(p, state[n]) for n, p in cite.named_parameters() if p.requires_grad)
    with pytest.raises(KeyError):
        load_trainable_state(cite, {**state, "unknown": torch.zeros(1)})


# ---------------------------------------------------------------- teacher


def test_teacher(teacher, proc, data, collator):
    b = collator()(data.split("train")[:2])
    teacher(b)["loss"].backward()
    teacher.eval()
    assert len(teacher.generate(b)) == 2
    n_tok = [len(proc.tokenizer(a, add_special_tokens=False)["input_ids"]) + 1 for a in b["answers"]]
    assert [x[0].shape for x in teacher.answer_topk(b, k=4)] == [(n, 4) for n in n_tok]
    full = teacher.answer_logprob(b, b["answers"])
    none = teacher.answer_logprob(b, b["answers"], keep_regions=torch.zeros(2, 49, dtype=torch.bool))
    assert full.shape == (2,) and not torch.allclose(full, none)


def test_teacher_cell_saliency(teacher, data, collator):
    teacher.eval()
    s = teacher.cell_saliency(collator()(data.split("train")[:2]))
    assert s.shape == (2, 49) and torch.isfinite(s).all() and (s >= 0).all() and (s.sum(1) > 0).all()
    assert teacher.backbone.config._attn_implementation != "eager"


def test_center_saliency_removes_the_question_independent_map():
    shared = torch.zeros(49)
    shared[10] = 5.0
    maps = {f"q{i}": shared + torch.nn.functional.one_hot(torch.tensor(i), 49).float() for i in range(4)}
    maps["empty"] = torch.zeros(49)
    out = center_saliency(maps, ["q0", "q1", "q2"])
    assert set(out) == {"q0", "q1", "q2", "q3"}
    for i in range(3):
        assert out[f"q{i}"].argmax() == i and out[f"q{i}"][10] == 0
