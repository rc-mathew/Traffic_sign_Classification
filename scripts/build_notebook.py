"""Generates notebooks/traffic_sign_classification.ipynb (kept as code so the notebook is reproducible)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Traffic Sign Classification (PRAICP-1002)

**Goal (from the project brief):** (1) image preprocessing, (2) an ML model that predicts the traffic sign in an image.

> Note: the business-case line in the brief says "predict the Gender of a person", which is a copy-paste leftover from another
> project. The feature description ("directories with images of different traffic signs") and the project goal make this a
> **multi-class traffic sign image classification** task, which is what this notebook solves.

**Approach**
1. Load images from class folders, check class balance and image quality
2. Preprocess: resize to 48x48, CLAHE contrast equalisation (road images are often too dark or washed out)
3. **Track-aware** train / validation split, evaluated on the dataset's **official labelled test set** (`Test.csv`)
4. CNN with built-in augmentation (no horizontal flips: left/right signs are different classes), class weights for imbalance
5. Evaluate on the untouched test set: accuracy, macro-F1, per-class report, confusion matrix, error analysis
6. Save the model for the FastAPI service in this repo
""")

md("## 1. Setup")
code("""
import os, re, json, random
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); keras.utils.set_random_seed(SEED)

# ---- configuration (override with environment variables) ----
DATA_DIR   = Path(os.getenv("DATA_DIR", "../data/raw"))   # unzip the dataset here (see README)
MODEL_DIR  = Path(os.getenv("MODEL_DIR", "../models"))
IMG_SIZE   = int(os.getenv("IMG_SIZE", 48))
EPOCHS     = int(os.getenv("EPOCHS", 30))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 64))
PATIENCE   = int(os.getenv("PATIENCE", 6))
print("TensorFlow", tf.__version__, "| data:", DATA_DIR.resolve())
""")

md("## 2. Load the data\nThe loader finds the folder whose sub-folders are the classes, so extra wrapper folders in the zip don't matter.")
code("""
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".tif", ".tiff", ".webp"}
nat = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\\d+)", s)]
images_in = lambda d: [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]

def find_dataset_root(base):
    if not base.exists():
        raise FileNotFoundError(f"{base} not found. Download and unzip the dataset there (see README).")
    best, best_n = None, 0
    for d in [base, *[p for p in base.rglob("*") if p.is_dir()]]:
        n = sum(1 for c in d.iterdir() if c.is_dir() and images_in(c))
        if n > best_n: best, best_n = d, n
    if best_n < 2:
        raise ValueError(f"No class folders with images under {base}")
    return best

ROOT = find_dataset_root(DATA_DIR)
class_dirs = sorted([d for d in ROOT.iterdir() if d.is_dir() and images_in(d)], key=lambda d: nat(d.name))
class_names = [d.name for d in class_dirs]
counts = pd.Series({d.name: len(images_in(d)) for d in class_dirs})
print(f"Dataset root: {ROOT}\\n{len(class_names)} classes, {counts.sum()} images")
""")

md("### 2.1 Class balance")
code("""
fig, ax = plt.subplots(figsize=(max(7, len(counts) * 0.3), 3.5))
counts.plot.bar(ax=ax, color="steelblue"); ax.set_ylabel("images"); ax.set_title("Images per class")
plt.tight_layout(); plt.show()
print(f"min {counts.min()} | median {int(counts.median())} | max {counts.max()} | imbalance ratio {counts.max()/counts.min():.1f}x")
""")

md("### 2.2 Image sizes and samples")
code("""
rng = np.random.default_rng(SEED)
sample_files = [rng.choice(images_in(d)) for d in class_dirs for _ in range(min(5, len(images_in(d))))]
shapes = pd.DataFrame([cv2.imread(str(f)).shape[:2] for f in sample_files if cv2.imread(str(f)) is not None], columns=["h", "w"])
print(shapes.describe().loc[["min", "50%", "max"]])

show = class_dirs[:: max(1, len(class_dirs) // 12)][:12]
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for ax, d in zip(axes.ravel(), show):
    f = rng.choice(images_in(d)); ax.imshow(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
    ax.set_title(f"class {d.name}"); ax.axis("off")
plt.tight_layout(); plt.show()
""")

md("""
## 3. Image preprocessing
* **Resize** to a fixed square (`INTER_AREA` is the right interpolation when shrinking)
* **CLAHE** on the lightness channel of LAB space: raises local contrast in dark or washed-out images without distorting colour (colour matters for signs)
* Images stay `uint8`; scaling to [0, 1] happens inside the model, so training and serving can't drift apart
""")
code("""
def preprocess_image(img_bgr, size=IMG_SIZE):
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)

# before / after on the darkest images in the sample
bright = [(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY).mean(), f) for f in sample_files if cv2.imread(str(f)) is not None]
darkest = [f for _, f in sorted(bright, key=lambda t: t[0])[:6]]
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for i, f in enumerate(darkest):
    raw = cv2.imread(str(f))
    axes[0, i].imshow(cv2.cvtColor(cv2.resize(raw, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)); axes[0, i].axis("off")
    axes[1, i].imshow(preprocess_image(raw)); axes[1, i].axis("off")
axes[0, 0].set_title("resize only", loc="left"); axes[1, 0].set_title("resize + CLAHE", loc="left")
plt.tight_layout(); plt.show()
""")

code("""
def group_of(path):                      # frames of one physical sign share a group id
    m = re.match(r"^(\\d+)_(\\d+)_\\d+$", path.stem)
    return f"{m.group(1)}_{m.group(2)}" if m else str(path)

X, y, groups, skipped = [], [], [], 0
for idx, d in enumerate(class_dirs):
    for f in sorted(images_in(d), key=lambda p: nat(p.name)):
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None: skipped += 1; continue
        X.append(preprocess_image(img)); y.append(idx); groups.append(group_of(f))
X, y, groups = np.stack(X), np.array(y), np.array(groups)
print(f"{len(set(groups))} distinct tracks/groups")
print(f"X {X.shape} {X.dtype} | y {y.shape} | unreadable images skipped: {skipped}")
""")

md("""## 4. Train / validation / test split
**Why not a plain random split?** GTSRB images are named `<class>_<track>_<frame>.png`: each *track* is ~30 consecutive frames of one physical sign. Random splitting would put near-identical frames in both train and validation, inflating the scores. Here all frames of a track stay on the same side (`StratifiedGroupKFold`), while still balancing classes.

The test set is the dataset's own `Test.csv` (separate physical signs, never used for training or tuning). If it isn't present, a track-aware hold-out from `Train` is used instead.""")
code("""
from sklearn.model_selection import StratifiedGroupKFold

def group_holdout(idx, frac):
    sgkf = StratifiedGroupKFold(n_splits=max(2, round(1 / frac)), shuffle=True, random_state=SEED)
    a, b = next(sgkf.split(np.zeros(len(idx)), y[idx], groups[idx]))
    return idx[a], idx[b]

# official test set (separate physical signs) if the dataset ships one
test_csv = DATA_DIR / "Test.csv"
if test_csv.exists():
    df = pd.read_csv(test_csv); label_of = {n: i for i, n in enumerate(class_names)}
    Xt, yt = [], []
    for rel, cid in zip(df["Path"], df["ClassId"]):
        img = cv2.imread(str(DATA_DIR / rel), cv2.IMREAD_COLOR)
        if img is not None and str(cid) in label_of:
            Xt.append(preprocess_image(img)); yt.append(label_of[str(cid)])
    X_te, y_te = np.stack(Xt), np.array(yt)
    test_source = "official Test.csv"
    tr_idx, va_idx = group_holdout(np.arange(len(y)), 0.15)
else:
    rest, te_idx = group_holdout(np.arange(len(y)), 0.15)
    tr_idx, va_idx = group_holdout(rest, 0.15 / 0.85)
    X_te, y_te = X[te_idx], y[te_idx]
    test_source = "track-aware hold-out from Train"

X_tr, y_tr, X_val, y_val = X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]
assert not set(groups[tr_idx]) & set(groups[va_idx]), "track leaked across train/val"
print(f"train {len(X_tr)} | val {len(X_val)} | test {len(X_te)}  (test = {test_source})")

cw = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_tr)
class_weight = dict(enumerate(cw))
""")

md("""
## 5. Model
A VGG-style CNN (3 blocks of two conv + batch-norm layers, global average pooling, dropout). Augmentation (small rotation, zoom, shift, contrast) is part of the model and only active during training.
**No horizontal flip**, since "turn left" and "turn right" would be corrupted.
""")
code("""
def build_model(num_classes, img_size=IMG_SIZE):
    inp = keras.Input((img_size, img_size, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1 / 255)(inp)
    x = layers.RandomRotation(0.06)(x); x = layers.RandomZoom(0.12)(x)
    x = layers.RandomTranslation(0.08, 0.08)(x); x = layers.RandomContrast(0.15)(x)
    for f in (32, 64, 128):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x); x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x); x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(layers.Dense(256, activation="relu")(x))
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    m = keras.Model(inp, out, name="traffic_sign_cnn")
    m.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

model = build_model(len(class_names))
model.summary()
""")

md("## 6. Training")
code("""
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
]
history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE,
                    class_weight=class_weight, callbacks=callbacks, verbose=2)
""")
code("""
h = history.history
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, k, t in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
    ax.plot(h[k], label="train"); ax.plot(h["val_" + k], label="validation"); ax.set_title(t); ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); plt.show()
""")

md("## 7. Evaluation on the test set")
code("""
probs = model.predict(X_te, batch_size=256, verbose=0)
pred = probs.argmax(1)
top5 = np.mean([t in np.argsort(p)[-5:] for p, t in zip(probs, y_te)])
metrics = {"accuracy": accuracy_score(y_te, pred), "macro_f1": f1_score(y_te, pred, average="macro"),
           "weighted_f1": f1_score(y_te, pred, average="weighted"), "top5_accuracy": float(top5)}
pd.Series(metrics).round(4).to_frame("test")
""")
code("""
report = pd.DataFrame(classification_report(y_te, pred, labels=range(len(class_names)), target_names=class_names,
                                            output_dict=True, zero_division=0)).T
print("Weakest 8 classes by F1:")
report.iloc[:len(class_names)].sort_values("f1-score").head(8).round(3)
""")
code("""
cm = confusion_matrix(y_te, pred, labels=range(len(class_names)), normalize="true")
n = len(class_names)
plt.figure(figsize=(max(6, n * 0.3), max(5, n * 0.28)))
sns.heatmap(cm, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Normalised confusion matrix (test)"); plt.tight_layout(); plt.show()
""")

md("### 7.1 Error analysis")
code("""
wrong = np.where(pred != y_te)[0]
print(f"{len(wrong)} / {len(y_te)} test images misclassified")
if len(wrong):
    pairs = pd.Series([(class_names[y_te[i]], class_names[pred[i]]) for i in wrong]).value_counts().head(5)
    print("Most common confusions (true -> predicted):"); print(pairs.to_string())
    pick = wrong[np.argsort(-probs[wrong].max(1))][:10]   # most confident mistakes first
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(X_te[i]); ax.axis("off")
        ax.set_title(f"true {class_names[y_te[i]]}\\npred {class_names[pred[i]]} ({probs[i].max():.2f})", fontsize=9)
    plt.tight_layout(); plt.show()
""")

md("## 8. Save the model and run a prediction\nThe saved files are what `app/main.py` (FastAPI) loads.")
code("""
MODEL_DIR.mkdir(parents=True, exist_ok=True)
model.save(MODEL_DIR / "model.keras")
(MODEL_DIR / "labels.json").write_text(json.dumps(class_names))
(MODEL_DIR / "config.json").write_text(json.dumps({"img_size": IMG_SIZE}))
(MODEL_DIR / "metrics.json").write_text(json.dumps({**{k: float(v) for k, v in metrics.items()}, "test_source": test_source}, indent=2))

i = int(rng.integers(len(X_te)))
p = model.predict(X_te[i:i+1], verbose=0)[0]
top = np.argsort(p)[::-1][:3]
plt.imshow(X_te[i]); plt.axis("off"); plt.title(f"true: {class_names[y_te[i]]}"); plt.show()
for k in top: print(f"{class_names[k]:>8}  {p[k]:.3f}")
""")

md("""
## 9. Conclusions
* Report the **macro-F1** alongside accuracy: signs are imbalanced, so accuracy alone favours the common classes.
* Look at the confusion matrix and the error-analysis table above to see which sign families get mixed up (typically speed limits that differ by one digit); these are the natural targets for more data or higher input resolution.
* Next steps: try transfer learning (e.g. MobileNetV2 at 96x96), add a detection stage (YOLO) to find signs in full road scenes, and serve with the included FastAPI + Docker setup.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "traffic_sign_classification.ipynb"
nbf.write(nb, out)
print("wrote", out)
