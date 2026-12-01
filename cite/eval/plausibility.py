"""Overlap of shown cells with expert masks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import LAYOUT


@dataclass(frozen=True)
class GridTarget:
    coverage: np.ndarray  # [G*G] share of each cell covered by the target
    cell_area: np.ndarray  # [G*G] each cell's share of the image

    @property
    def area(self) -> float:
        return float(self.coverage @ self.cell_area)


def _cell_edges(n_pixels: int, grid: int) -> np.ndarray:
    return np.round(np.linspace(0, n_pixels, grid + 1)).astype(np.int64)


def target_from_mask(mask: np.ndarray, grid: int = LAYOUT.grid) -> GridTarget:
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    h, w = m.shape
    if h < grid or w < grid:
        raise ValueError(f"mask {m.shape} is smaller than the {grid}x{grid} grid")
    s = np.zeros((h + 1, w + 1), dtype=np.int64)
    s[1:, 1:] = m.astype(np.int64).cumsum(0).cumsum(1)
    ye, xe = _cell_edges(h, grid), _cell_edges(w, grid)
    y0, y1 = ye[:-1, None], ye[1:, None]
    x0, x1 = xe[None, :-1], xe[None, 1:]
    count = s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]
    pixels = (y1 - y0) * (x1 - x0)
    return GridTarget(coverage=(count / pixels).ravel(), cell_area=(pixels / (h * w)).ravel())


def region_iou(cells: np.ndarray, target: GridTarget) -> float:
    """IoU between the union of cells and the target, in image area."""
    c = np.asarray(cells, dtype=bool).ravel()
    inter = float((target.coverage * target.cell_area)[c].sum())
    union = target.area + float(target.cell_area[c].sum()) - inter
    return inter / union if union > 0 else float("nan")
