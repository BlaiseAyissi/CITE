from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from cite.config import PURSUIT, VL  # noqa: E402
from cite.vl import (VLPursuit, cell_of_rows, encode, occlusion_relevance, overview_image, policy_targets_loss,  # noqa: E402
                     reveal_order, sample_cards, tiny_vl)
from cite.vl.backbone import cell_token_index  # noqa: E402
from cite.vl.runtime import recorded  # noqa: E402

SMALL = replace(PURSUIT, max_rounds=2, cells_per_round=3)


@pytest.fixture
def model(proc, data):
    torch.manual_seed(0)
    return VLPursuit(tiny_vl(len(proc.tokenizer), seed=0), proc, data.layout, VL, SMALL).eval()


@pytest.fixture
def batch(data, collator):
    return collator(overview_scale=SMALL.overview_scale)(data.split("train")[:2])


def scramble_hidden(images, shown, seed=1):
    """Replace every cell that is not shown by noise."""
    r = np.random.default_rng(seed)
    out = []
    for i, img in enumerate(images):
        a = np.asarray(img).copy()
        for c in range(49):
            if not shown[i, c]:
                y, x = (c // 7) * 56, (c % 7) * 56
                a[y : y + 56, x : x + 56] = r.integers(0, 255, (56, 56, 3), dtype=np.uint8)
        out.append(Image.fromarray(a))
    return out


def test_overview_keeps_size_and_loses_detail():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (392, 392, 3), dtype=np.uint8))
    ov = overview_image(img, 0.125)
    a, b = np.asarray(img, float), np.asarray(ov, float)
    assert ov.size == img.size
    assert np.abs(np.diff(b, axis=1)).mean() < 0.5 * np.abs(np.diff(a, axis=1)).mean()
    assert (np.asarray(overview_image(img, 0.0, 128)) == 128).all()


def test_collator_draws_one_overview_scale_per_question(data, collator):
    scales = (0.0, 1 / 14, 1 / 8)
    idx = data.split("train")[:12]
    b = collator(overview_scale=scales, seed=3)(idx)
    assert set(b["overview_scales"]) <= set(scales) and len(set(b["overview_scales"])) > 1
    assert b["overview_scales"] == collator(overview_scale=scales, seed=3)(idx)["overview_scales"]
    assert collator()(idx[:2])["overview_images"] is None


def test_cell_tokens_cover_each_token_once():
    t = cell_token_index(392, 7)
    assert t.shape == (49, 4) and sorted(t.reshape(-1).tolist()) == list(range(196))
    assert 2 * 14 + 3 in t[1 * 7 + 1].tolist()


def test_card_renders_full_cells_and_overview_elsewhere(model, batch):
    items = model.items(batch)
    enc = encode(model.proc, items, VL)
    ov = model.overview_rows(batch)
    n = ov[0].size(0)
    revealed = torch.zeros(2, 49, dtype=torch.bool)
    revealed[0, [0, 24]] = True
    pv, _ = model._card_pixels(enc, items, revealed, ov)
    shown = torch.isin(cell_of_rows(28, 28, 7), torch.tensor([0, 24]))
    assert torch.equal(pv[:n][shown], enc["pixel_values"][:n][shown])
    assert torch.equal(pv[:n][~shown], ov[0][~shown].to(pv.dtype))


def test_replayable_by_construction(model, batch):
    """Nothing outside the final card changes any reveal, answer or probability of the pursuit."""
    first = model.rollout(batch)
    final = first[-1]["revealed"]
    assert final.sum(-1).tolist() == [SMALL.cells_per_round * SMALL.max_rounds] * 2
    scrambled = dict(batch, query_images=scramble_hidden(batch["query_images"], final))
    second = model.rollout(scrambled)
    assert len(first) == len(second) == SMALL.max_rounds + 1
    for x, y in zip(first, second):
        assert torch.equal(x["revealed"], y["revealed"]) and x["answers"] == y["answers"]
        assert torch.allclose(x["lp"], y["lp"])
    # whereas changing a revealed cell changes what the reader reads
    a = np.asarray(scrambled["query_images"][0]).copy()
    c = int(torch.nonzero(final[0])[0])
    y, x = (c // 7) * 56, (c % 7) * 56
    a[y : y + 56, x : x + 56] = 255 - a[y : y + 56, x : x + 56]
    changed = dict(scrambled, query_images=[Image.fromarray(a), scrambled["query_images"][1]])
    lp = [model.read(b, final, first[-1]["answers"])["lp"][0] for b in (scrambled, changed)]
    assert not torch.isclose(*lp)


def test_replay_and_card_probability_match_the_rollout(model, batch, data):
    out = model.rollout(batch)
    cells = [[torch.nonzero(o["revealed"][i]).squeeze(-1).tolist() for i in range(2)] for o in out]
    for t, (o, r) in enumerate(zip(out, model.replay(batch, cells, [o["answers"] for o in out]))):
        assert torch.allclose(r["lp"], o["lp"]) and torch.equal(r["revealed"], o["revealed"])
        if t + 1 < len(out):
            top = torch.zeros(2, 49, dtype=torch.bool).scatter_(1, r["scores"].topk(SMALL.cells_per_round, -1).indices, True)
            assert torch.equal(top, out[t + 1]["revealed"] & ~o["revealed"])
    keep = torch.zeros(2, data.layout.n_units, dtype=torch.bool)
    for i, u in enumerate(model.card_units(batch, out[-1]["revealed"])):
        keep[i, u] = True
    assert torch.allclose(model.unit_logprob(batch, keep, out[-1]["answers"]), out[-1]["lp"])


def test_restrict_shows_only_the_kept_facts_and_case(model, batch, data):
    lay = data.layout
    card = torch.zeros(2, lay.n_units, dtype=torch.bool)
    card[:, lay.concepts.start : lay.concepts.start + SMALL.n_facts] = True
    card[:, lay.cases.start : lay.cases.start + SMALL.n_cases] = True
    keep = card.clone()
    keep[0, lay.concepts.start] = keep[0, lay.cases.start] = False
    r = model.restrict(batch, keep)
    assert r["facts"][0] == batch["facts"][0][1 : SMALL.n_facts] and r["case_images"][0] == []
    assert r["facts"][1] == batch["facts"][1][: SMALL.n_facts]
    beyond = card.clone()  # units a card never shows change nothing
    beyond[:, lay.concepts.start + SMALL.n_facts] = beyond[:, lay.cases.start + SMALL.n_cases] = True
    lp_card, lp_keep, lp_beyond = (model.unit_logprob(batch, k, ["yes", "no"]) for k in (card, keep, beyond))
    assert not torch.isclose(lp_keep[0], lp_card[0]) and torch.isclose(lp_keep[1], lp_card[1])
    assert torch.allclose(lp_beyond, lp_card)


def test_reveal_order_follows_rounds_then_policy_scores():
    inf = float("inf")
    cells = [[], [1, 3], [1, 3, 0, 5]]
    scores = [torch.tensor([0.0, 7, 0, 9, 0, 0]), torch.tensor([2.0, -inf, 1, -inf, 0, 5]),
              torch.tensor([-inf, -inf, 3, -inf, 4, -inf])]
    assert reveal_order(cells, scores, 6).tolist() == [3.0, 5.0, 1.0, 6.0, 2.0, 4.0]


def test_rollout_reveals_distinct_cells_each_round(model, batch):
    out = model.rollout(batch)
    for t, r in enumerate(out):
        assert r["revealed"].sum(-1).tolist() == [t * SMALL.cells_per_round] * 2
        assert len(r["answers"]) == 2 and torch.isfinite(r["lp"]).all()
    for a, b in zip(out, out[1:]):
        assert (b["revealed"] | ~a["revealed"]).all()
    random = model.rollout(batch, chooser="random", gen=torch.Generator().manual_seed(0))
    assert random[-1]["revealed"].sum(-1).tolist() == [SMALL.cells_per_round * SMALL.max_rounds] * 2


def test_reader_trains_and_policy_reads_card_states(model, batch):
    model.train()
    revealed = sample_cards([0, 8], None, 49, torch.Generator().manual_seed(0))
    out = model(batch, revealed)
    assert torch.isfinite(out["loss"]) and float(out["cells"]) == 4.0
    out["loss"].backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in model.named_parameters() if "lora" in n)
    assert all(p.grad is None for p in model.policy.parameters())
    model.eval()
    r = model.read(batch, revealed, batch["answers"])
    s = model.policy(r["cell_h"], r["last_h"], revealed)
    assert torch.isinf(s[revealed]).all() and torch.isfinite(s[~revealed]).all()


def test_policy_loss_trains_toward_its_target(model, batch):
    revealed = torch.zeros(2, 49, dtype=torch.bool)
    r = model.read(batch, revealed, batch["answers"])
    target = torch.zeros(2, 49)
    target[:, 30] = 1.0
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-2)
    for _ in range(60):
        loss = policy_targets_loss(model.policy(r["cell_h"], r["last_h"], revealed), target, revealed)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert (model.policy(r["cell_h"], r["last_h"], revealed).argmax(-1) == 30).all()


def test_sample_cards_counts_and_saliency():
    g = torch.Generator().manual_seed(0)
    rel = torch.zeros(400, 49)
    rel[:, 10] = 1.0
    cards = sample_cards([1] * 400, rel, 49, g, saliency_frac=1.0, eps=1e-6)
    assert (cards.sum(-1) == 1).all() and cards[:, 10].float().mean() > 0.95
    rel[:200] = float("nan")  # no map: uniform
    cards = sample_cards([4] * 400, rel, 49, g, saliency_frac=1.0)
    assert (cards.sum(-1) == 4).all() and cards[:200, 10].float().mean() < 0.3
    assert not sample_cards([0, 0], None, 49, g).any()


def test_cell_occlusion_is_the_drop_in_the_readers_own_probability(model, batch):
    answers = ["yes", "no"]
    full, drop = model.cell_occlusion(batch, answers)
    every = torch.ones(2, 49, dtype=torch.bool)
    assert drop.shape == (2, 49) and torch.allclose(full, model.read(batch, every, answers)["lp"], atol=1e-5)
    for c in (0, 7, 24, 48):
        card = every.clone()
        card[:, c] = False
        assert torch.allclose(drop[:, c], full - model.read(batch, card, answers)["lp"], atol=1e-5)


def test_occlusion_target_keeps_questions_where_a_cell_matters():
    drops = {"a": torch.tensor([0.5, -0.2, 0.01]), "b": torch.tensor([0.02, -1.0, 0.0]), "c": torch.tensor([-0.3, 0.06, 0.0])}
    rel = occlusion_relevance(drops, 0.05)
    assert set(rel) == {"a", "c"}
    assert torch.equal(rel["a"], torch.tensor([0.5, 0.0, 0.01])) and torch.equal(rel["c"], torch.tensor([0.0, 0.06, 0.0]))


def test_recorded_settings_override_the_defaults():
    p = recorded(PURSUIT, {"max_rounds": 8, "reader_budgets": [0, 16, 32], "retired_setting": 1})
    assert p.max_rounds == 8 and p.reader_budgets == (0, 16, 32) and p.cells_per_round == PURSUIT.cells_per_round
    assert recorded(PURSUIT, None) == PURSUIT
