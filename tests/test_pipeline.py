import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tsc.data import find_dataset_root, load_dataset, load_official_test, preprocess_image, split_dataset
from tsc.model import build_model
from tsc.synthetic import make_synthetic_dataset, make_synthetic_test


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw") / "wrapper" / "Train"  # nested on purpose
    make_synthetic_dataset(d, n_classes=4, per_class=200)
    root = d.parent.parent
    make_synthetic_test(root, n_classes=4, n=120)
    return root


def test_root_discovery_handles_wrapper_folders(data_dir):
    assert find_dataset_root(data_dir).name == "Train"


def test_find_root_errors_when_empty(tmp_path):
    with pytest.raises(ValueError):
        find_dataset_root(tmp_path)


def test_preprocess_shape_dtype():
    out = preprocess_image(np.random.randint(0, 255, (80, 50, 3), np.uint8), 32)
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8


def test_load_and_split_stratified(data_dir):
    X, y, names, skipped, groups = load_dataset(data_dir, 32)
    assert X.shape == (800, 32, 32, 3) and names == ["0", "1", "2", "3"] and skipped == 0
    (a, ya), (b, yb), (c, yc) = split_dataset(X, y)
    assert len(a) + len(b) + len(c) == 800
    assert set(ya) == set(yb) == set(yc) == {0, 1, 2, 3}


def test_group_split_keeps_tracks_together(data_dir):
    X, y, names, _, groups = load_dataset(data_dir, 32)
    assert len(set(groups)) == 80  # 4 classes x 20 tracks of 10 frames
    idx = np.arange(len(y))
    (a, _), (b, _), (c, _) = split_dataset(idx, y, groups)  # pass indices as "X" to track membership
    ga, gb, gc = (set(groups[s]) for s in (a, b, c))
    assert not (ga & gb) and not (ga & gc) and not (gb & gc)
    assert len(a) + len(b) + len(c) == 800
    assert set(y[a]) == set(y[b]) == set(y[c]) == {0, 1, 2, 3}


def test_official_test_loading(data_dir):
    _, _, names, _, _ = load_dataset(data_dir, 32)
    Xt, yt = load_official_test(data_dir, names, 32)
    assert Xt.shape == (120, 32, 32, 3) and set(yt) <= {0, 1, 2, 3}
    assert load_official_test(data_dir / "wrapper", names, 32) is None  # no Test.csv there


def test_model_output(data_dir):
    m = build_model(4, 32)
    assert m.predict(np.zeros((2, 32, 32, 3), np.uint8), verbose=0).shape == (2, 4)


def test_train_and_serve_end_to_end(data_dir, tmp_path, monkeypatch):
    from tsc import train

    out = tmp_path / "models"
    _, res = train.run(data_dir, out, img_size=32, epochs=30, batch_size=32, patience=30)
    assert res["test_source"] == "official Test.csv" and res["n_test"] == 120
    assert res["accuracy"] > 0.85  # trivially separable synthetic data
    for f in ("model.keras", "labels.json", "config.json", "metrics.json"):
        assert (out / f).exists()

    monkeypatch.setenv("MODEL_DIR", str(out))
    import importlib

    import app.main as main

    importlib.reload(main)
    client = TestClient(main.app)
    img = cv2.imread(str(next((data_dir / "wrapper" / "Train" / "0").glob("*.png"))))
    ok, png = cv2.imencode(".png", img)
    r = client.post("/predict", files={"file": ("x.png", io.BytesIO(png.tobytes()), "image/png")})
    assert r.status_code == 200
    assert r.json()["predictions"][0]["class"] == "0"
    bad = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 400


def test_api_503_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    import importlib

    import app.main as main

    importlib.reload(main)
    r = TestClient(main.app).post("/predict", files={"file": ("x.png", b"abc", "image/png")})
    assert r.status_code == 503
