"""Inference wrapper used by the CLI and the API."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from .data import preprocess_bytes


class Classifier:
    def __init__(self, model_dir: str | Path = "models"):
        d = Path(model_dir)
        for name in ("model.keras", "labels.json", "config.json"):
            if not (d / name).exists():
                raise FileNotFoundError(f"{d / name} missing - train a model first (python -m tsc.train ...)")
        self.model = keras.models.load_model(d / "model.keras")
        self.labels: list[str] = json.loads((d / "labels.json").read_text())
        self.img_size: int = json.loads((d / "config.json").read_text())["img_size"]

    def predict_bytes(self, data: bytes, top_k: int = 3) -> list[dict]:
        x = preprocess_bytes(data, self.img_size)[None]
        probs = self.model.predict(x, verbose=0)[0]
        idx = np.argsort(probs)[::-1][:top_k]
        return [{"class": self.labels[i], "probability": float(probs[i])} for i in idx]


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--top-k", type=int, default=3)
    a = p.parse_args()
    clf = Classifier(a.model_dir)
    for r in clf.predict_bytes(Path(a.image).read_bytes(), a.top_k):
        print(f"{r['class']:>10}  {r['probability']:.3f}")


if __name__ == "__main__":
    main()
