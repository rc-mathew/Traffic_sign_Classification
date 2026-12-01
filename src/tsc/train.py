"""Train from the command line:

    python -m tsc.train --data-dir data/raw --out-dir models --epochs 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from .data import DEFAULT_IMG_SIZE, load_dataset, load_official_test, split_dataset
from .evaluate import evaluate, plot_confusion, plot_history
from .model import build_model


def run(data_dir, out_dir="models", img_size=DEFAULT_IMG_SIZE, epochs=30, batch_size=64, seed=42, max_per_class=None, patience=6):
    keras.utils.set_random_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, y, class_names, skipped, groups = load_dataset(data_dir, img_size, max_per_class)
    print(f"Loaded {len(X)} images, {len(class_names)} classes ({skipped} unreadable skipped)")
    # Prefer the dataset's official labelled test set; otherwise hold out a track-aware split.
    official = load_official_test(data_dir, class_names, img_size)
    test_source = "official Test.csv" if official else "held-out split of Train"
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = split_dataset(
        X, y, groups, val_size=0.15, test_size=0.0 if official else 0.15, seed=seed
    )
    if official:
        X_te, y_te = official
    print(f"train {len(X_tr)} | val {len(X_val)} | test {len(X_te)} ({test_source})")

    # Class imbalance is typical for traffic-sign data -> balanced class weights.
    cw = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_tr)
    class_weight = {i: float(w) for i, w in enumerate(cw)}

    model = build_model(len(class_names), img_size)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        class_weight=class_weight, callbacks=callbacks, verbose=2,
    )

    res = evaluate(model, X_te, y_te, class_names)
    pred = res.pop("_pred")
    plot_history(history, out / "history.png")
    plot_confusion(y_te, pred, class_names, out / "confusion_matrix.png")

    model.save(out / "model.keras")
    (out / "labels.json").write_text(json.dumps(class_names))
    (out / "config.json").write_text(json.dumps({"img_size": img_size}))
    res["test_source"] = test_source
    res["n_test"] = int(len(X_te))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(
        f"Test accuracy {res['accuracy']:.4f} | macro-F1 {res['macro_f1']:.4f} | top-5 {res['top5_accuracy']:.4f}"
    )
    return model, res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="models")
    p.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-per-class", type=int, default=None)
    p.add_argument("--patience", type=int, default=6)
    a = p.parse_args()
    tf.get_logger().setLevel("ERROR")
    run(a.data_dir, a.out_dir, a.img_size, a.epochs, a.batch_size, a.seed, a.max_per_class, a.patience)


if __name__ == "__main__":
    main()
