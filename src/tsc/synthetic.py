"""Tiny synthetic 'traffic sign' generator.

Used ONLY for smoke-testing the pipeline and CI when the real dataset is not
available. Results on this data say nothing about real-world performance.
Layout mirrors GTSRB: Train/<class>/<class>_<track>_<frame>.png, Test/*.png + Test.csv.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_COLOURS = [(0, 0, 255), (255, 0, 0), (0, 200, 255), (0, 160, 0), (255, 255, 255), (200, 0, 200)]


def _draw(c: int, rng, size: int):
    img = np.full((size, size, 3), rng.integers(40, 200, 3).tolist(), np.uint8)
    cx, cy = rng.integers(28, 36, 2)
    r = int(rng.integers(18, 24))
    col = _COLOURS[(c // 3) % len(_COLOURS)]  # (shape, colour) pair is unique for c < 18
    if c % 3 == 0:
        cv2.circle(img, (int(cx), int(cy)), r, col, -1)
    elif c % 3 == 1:
        pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
        cv2.fillPoly(img, [pts], col)
    else:
        cv2.rectangle(img, (int(cx - r), int(cy - r)), (int(cx + r), int(cy + r)), col, -1)
    return np.clip(img.astype(int) + rng.integers(-15, 15, img.shape), 0, 255).astype(np.uint8)


def make_synthetic_dataset(out_dir, n_classes=6, per_class=40, size=64, seed=0, frames_per_track=10):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    for c in range(n_classes):
        d = out / str(c)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            name = f"{c:05d}_{i // frames_per_track:05d}_{i % frames_per_track:05d}.png"
            cv2.imwrite(str(d / name), _draw(c, rng, size))
    return out


def make_synthetic_test(root, n_classes=6, n=120, size=64, seed=123):
    """Write <root>/Test/*.png and <root>/Test.csv (Path, ClassId) like the real dataset."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "Test").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        c = int(rng.integers(n_classes))
        rel = f"Test/{i:05d}.png"
        cv2.imwrite(str(root / rel), _draw(c, rng, size))
        rows.append(f"{rel},{c}")
    (root / "Test.csv").write_text("Path,ClassId\n" + "\n".join(rows))
    return root
