import numpy as np
import pytest

from cite.eval.plausibility import region_iou, target_from_mask

G = 7


def test_mask_filling_one_cell():
    m = np.zeros((448, 448), dtype=bool)
    m[:64, :64] = True
    t = target_from_mask(m)
    assert t.coverage[0] == 1.0 and t.coverage[1:].sum() == 0
    assert t.area == pytest.approx(1 / 49)
    assert t.cell_area.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("shape", [(500, 371), (224, 224), (97, 130)])
def test_region_iou_matches_pixel_iou(shape):
    r = np.random.default_rng(shape[0])
    h, w = shape
    mask = np.zeros(shape, dtype=bool)
    mask[r.integers(0, h // 2) : r.integers(h // 2, h), r.integers(0, w // 2) : r.integers(w // 2, w)] = True
    cited = np.zeros(G * G, dtype=bool)
    cited[r.choice(G * G, 6, replace=False)] = True

    ye = np.round(np.linspace(0, h, G + 1)).astype(int)
    xe = np.round(np.linspace(0, w, G + 1)).astype(int)
    pix = np.zeros(shape, dtype=bool)
    for c in np.flatnonzero(cited):
        i, j = divmod(c, G)
        pix[ye[i] : ye[i + 1], xe[j] : xe[j + 1]] = True
    brute = (pix & mask).sum() / (pix | mask).sum()
    assert region_iou(cited, target_from_mask(mask)) == pytest.approx(brute)
