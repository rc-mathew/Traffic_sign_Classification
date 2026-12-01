"""Tiny synthetic 'traffic sign' generator.

Used ONLY for smoke-testing the pipeline and CI when the real dataset is not
available. Results on this data say nothing about real-world performance.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_synthetic_dataset(out_dir: str | Path, n_classes: int = 6, per_class: int = 40, size: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    colours = [(0, 0, 255), (255, 0, 0), (0, 200, 255), (0, 160, 0), (255, 255, 255), (200, 0, 200)]
    for c in range(n_classes):
        d = out / str(c)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            bg = rng.integers(40, 200, 3).tolist()
            img = np.full((size, size, 3), bg, np.uint8)
            cx, cy = rng.integers(28, 36, 2)
            r = int(rng.integers(18, 24))
            col = colours[(c // 3) % len(colours)]  # (shape, colour) pair is unique for c < 18
            if c % 3 == 0:
                cv2.circle(img, (int(cx), int(cy)), r, col, -1)
            elif c % 3 == 1:
                pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
                cv2.fillPoly(img, [pts], col)
            else:
                cv2.rectangle(img, (int(cx - r), int(cy - r)), (int(cx + r), int(cy + r)), col, -1)
            img = np.clip(img.astype(int) + rng.integers(-15, 15, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(d / f"{i:04d}.png"), img)
    return out
