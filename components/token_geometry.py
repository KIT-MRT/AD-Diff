"""Token-grid geometry: which pixel box of the ORIGINAL image a ViT token cell covers, for every resize mode.

Numpy only (no torch, no scipy), so any adapter can import it without pulling in a proposer -- e.g. the ProtoSim
adapter (a 14 x 14 grid of 16 px cells on a 224 x 224 stretch, `TokenGeometry("stretch", 224, 16, 14, False)`). The
resize modes are those of components/embedders.py (letterbox / center_crop / stretch). The mapping is tested against
ProtoSim's 224-space crop boxes in tests/test_protosim_separate_crops.py.
"""
from dataclasses import dataclass
import math
from typing import Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TokenGeometry:
    resize: str        # letterbox | center_crop | stretch (the embedder's preprocessing)
    size: int          # preprocessed square side in px (224)
    cell_px: int       # side of one token cell in preprocessed px (patch 14 * patch_pool)
    grid: int          # token grid side G (size // cell_px)
    include_cls: bool

    @property
    def n_slots(self) -> int:
        return self.grid * self.grid + (1 if self.include_cls else 0)

    def to_original(self, u: np.ndarray, v: np.ndarray, W: int, H: int) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocessed-image coordinates (u, v) in [0, size] -> original-image coordinates (x, y)."""
        u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
        if self.resize == "stretch":
            return u * W / self.size, v * H / self.size
        if self.resize == "letterbox":        # embedders.letterbox: paste at ((side-w)//2, (side-h)//2), resize side -> size
            side = max(W, H)
            s = side / self.size
            return u * s - (side - W) // 2, v * s - (side - H) // 2
        if self.resize == "center_crop":      # embedders.preprocess_pil: shorter side -> size, centre crop
            scale = self.size / min(W, H)
            nw, nh = max(self.size, round(W * scale)), max(self.size, round(H * scale))
            left, top = (nw - self.size) // 2, (nh - self.size) // 2
            return (u + left) * W / nw, (v + top) * H / nh
        raise ValueError(f"unknown resize mode {self.resize!r}")

    def cell_boxes(self, W: int, H: int) -> np.ndarray:
        """(grid*grid, 4) float boxes (x0, y0, x1, y1) in original coordinates, NOT clipped to the image."""
        g, c = self.grid, self.cell_px
        rr, cc = np.divmod(np.arange(g * g), g)
        x0, y0 = self.to_original(cc * c, rr * c, W, H)
        x1, y1 = self.to_original((cc + 1) * c, (rr + 1) * c, W, H)
        return np.stack([x0, y0, x1, y1], axis=1)

    def valid_mask(self, W: int, H: int, valid_if: str) -> np.ndarray:
        """(n_slots,) bool: which slots see image content (letterbox padding cells are not)."""
        out = np.ones(self.n_slots, dtype=bool)
        if valid_if == "all" or self.resize != "letterbox":
            return out
        b = self.cell_boxes(W, H)
        if valid_if == "center_inside":
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            inside = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        else:  # any_overlap
            inside = (b[:, 2] > 0) & (b[:, 0] < W) & (b[:, 3] > 0) & (b[:, 1] < H)
        out[: self.grid * self.grid] = inside
        return out

    def slots_box(self, slots: Sequence[int], W: int, H: int, margin: int = 1) -> Tuple[int, int, int, int]:
        """Integer crop box (x0, y0, x1, y1), clipped to the image, around `slots` (+ margin cells). CLS -> whole image."""
        g = self.grid
        grid_slots = [int(s) for s in slots if int(s) < g * g]
        if not grid_slots:
            return 0, 0, int(W), int(H)
        rr, cc = np.divmod(np.asarray(grid_slots), g)
        r0, r1 = max(0, rr.min() - margin), min(g - 1, rr.max() + margin)
        c0, c1 = max(0, cc.min() - margin), min(g - 1, cc.max() + margin)
        x0, y0 = self.to_original(np.array([c0 * self.cell_px]), np.array([r0 * self.cell_px]), W, H)
        x1, y1 = self.to_original(np.array([(c1 + 1) * self.cell_px]), np.array([(r1 + 1) * self.cell_px]), W, H)
        bx0, by0 = int(max(0, math.floor(x0[0]))), int(max(0, math.floor(y0[0])))
        bx1, by1 = int(min(W, math.ceil(x1[0]))), int(min(H, math.ceil(y1[0])))
        if bx1 <= bx0 or by1 <= by0:     # a box that fell entirely into letterbox padding: show the whole image
            return 0, 0, int(W), int(H)
        return bx0, by0, bx1, by1

    def as_dict(self) -> dict:
        return {"resize": self.resize, "size": self.size, "cell_px": self.cell_px, "grid": self.grid, "include_cls": self.include_cls}
