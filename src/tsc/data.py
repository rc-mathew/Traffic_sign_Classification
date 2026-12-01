"""Dataset discovery, image preprocessing and splitting.

The dataset is expected to be a directory tree with one sub-directory per
traffic-sign class, each containing images of that class. The loader finds the
right directory automatically, so it does not matter if the zip adds an extra
wrapper folder or ships extra folders (e.g. a separate test dump).
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".tif", ".tiff", ".webp"}
DEFAULT_IMG_SIZE = 48


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _images_in(directory: Path) -> list[Path]:
    return [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]


def find_dataset_root(data_dir: str | Path) -> Path:
    """Return the directory whose sub-directories are the class folders.

    Walks the tree and picks the directory with the most immediate
    sub-directories that directly contain images (needs at least 2).
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    best, best_count = None, 0
    for d in [data_dir, *[p for p in data_dir.rglob("*") if p.is_dir()]]:
        count = sum(1 for c in d.iterdir() if c.is_dir() and _images_in(c))
        if count > best_count:
            best, best_count = d, count
    if best is None or best_count < 2:
        raise ValueError(
            f"No class folders with images found under {data_dir}. "
            "Expected sub-directories (one per traffic sign) containing images."
        )
    return best


def preprocess_image(img_bgr: np.ndarray, img_size: int = DEFAULT_IMG_SIZE) -> np.ndarray:
    """BGR image -> RGB uint8 (img_size, img_size, 3) with contrast equalisation.

    Steps: resize -> CLAHE on the lightness channel (fixes the dark / over-exposed
    shots common in road imagery) -> RGB. Scaling to [0, 1] happens inside the model
    so the exact same preprocessing is used in training and serving.
    """
    img = cv2.resize(img_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_bytes(data: bytes, img_size: int = DEFAULT_IMG_SIZE) -> np.ndarray:
    """Decode raw image bytes (e.g. an upload) and preprocess."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return preprocess_image(img, img_size)


_TRACK_RE = re.compile(r"^(\d+)_(\d+)_\d+$")


def group_of(path: Path) -> str:
    """Group id used to keep near-duplicate frames together when splitting.

    GTSRB names files <class>_<track>_<frame>.png, and all frames of a track show
    the same physical sign. Splitting such frames across train and test leaks
    information, so they must stay in one split. Files that don't follow the
    pattern get a unique group (i.e. ordinary per-image splitting).
    """
    m = _TRACK_RE.match(path.stem)
    return f"{m.group(1)}_{m.group(2)}" if m else str(path)


def load_dataset(data_dir: str | Path, img_size: int = DEFAULT_IMG_SIZE, max_per_class: int | None = None):
    """Load every image. Returns (X uint8 [N,H,W,3], y int [N], class_names, n_skipped, groups [N])."""
    root = find_dataset_root(data_dir)
    class_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and _images_in(d)), key=lambda d: _natural_key(d.name)
    )
    class_names = [d.name for d in class_dirs]
    X, y, groups, skipped = [], [], [], 0
    for idx, d in enumerate(class_dirs):
        files = sorted(_images_in(d), key=lambda p: _natural_key(p.name))
        if max_per_class:
            files = files[:max_per_class]
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                skipped += 1
                continue
            X.append(preprocess_image(img, img_size))
            y.append(idx)
            groups.append(group_of(f))
    if not X:
        raise ValueError(f"No readable images under {root}")
    return np.stack(X), np.array(y, dtype=np.int64), class_names, skipped, np.array(groups)


def _group_holdout(y, groups, frac, seed):
    """Hold out ~frac of the data, keeping every group (track) on one side, stratified by class."""
    n_splits = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(sgkf.split(np.zeros(len(y)), y, groups))


def split_dataset(X, y, groups=None, val_size=0.15, test_size=0.15, seed=42):
    """Stratified train/val/test split (approximate sizes when groups are used).

    With `groups`, frames of the same track never straddle two splits.
    Pass test_size=0 to get an empty test split (when an official test set is used).
    """
    if groups is None:
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(
            X, y, test_size=val_size + test_size, stratify=y, random_state=seed
        )
        rel_test = test_size / (val_size + test_size)
        X_val, X_te, y_val, y_te = train_test_split(
            X_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed
        )
        return (X_tr, y_tr), (X_val, y_val), (X_te, y_te)

    idx = np.arange(len(y))
    if test_size > 0:
        rest, te = _group_holdout(y, groups, test_size, seed)
    else:
        rest, te = idx, idx[:0]
    tr_rel, va_rel = _group_holdout(y[rest], groups[rest], val_size / (1 - test_size), seed)
    tr, va = rest[tr_rel], rest[va_rel]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def load_official_test(data_dir: str | Path, class_names, img_size: int = DEFAULT_IMG_SIZE):
    """Load the dataset's own labelled test set (Test.csv with Path, ClassId) if present.

    Returns (X, y) or None when there is no Test.csv next to the class folders' parent.
    """
    base = Path(data_dir)
    csv = base / "Test.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    if not {"Path", "ClassId"} <= set(df.columns):
        return None
    index = {n: i for i, n in enumerate(class_names)}
    X, y = [], []
    for rel, cid in zip(df["Path"], df["ClassId"]):
        label = index.get(str(cid))
        img = cv2.imread(str(base / rel), cv2.IMREAD_COLOR)
        if label is None or img is None:
            continue
        X.append(preprocess_image(img, img_size))
        y.append(label)
    return (np.stack(X), np.array(y, dtype=np.int64)) if X else None
