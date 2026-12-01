# Traffic Sign Classification (PRAICP-1002)

End-to-end image classification project: preprocessing, CNN training and evaluation, a FastAPI inference service and a Docker image.

**Task:** given an image of a traffic sign, predict which sign it is (multi-class classification). The project brief's business-case line mentions predicting gender, which is a copy-paste leftover; the feature description and project goals are about traffic signs.

## Repo layout

```
notebooks/traffic_sign_classification.ipynb   self-contained submission notebook (EDA -> preprocessing -> CNN -> evaluation)
src/tsc/                                      the same pipeline as an installable package
  data.py        dataset discovery, CLAHE preprocessing, stratified split
  model.py       CNN with built-in augmentation
  train.py       CLI training + evaluation, writes artefacts to models/
  evaluate.py    metrics, confusion matrix, curves
  predict.py     inference wrapper (CLI + API)
  synthetic.py   toy data generator, used only for smoke tests
app/main.py                                   FastAPI service (/health, /predict)
tests/                                        pytest suite (runs on synthetic data)
scripts/download_data.py                      fetch + unzip the dataset
Dockerfile
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python scripts/download_data.py                        # -> data/raw   (or unzip the dataset there manually)
jupyter notebook notebooks/traffic_sign_classification.ipynb   # Run All
```

The notebook trains the model and saves `models/model.keras`, `labels.json`, `config.json`, `metrics.json`.

Prefer the command line?

```bash
python -m tsc.train --data-dir data/raw --out-dir models --epochs 30
python -m tsc.predict path/to/sign.png --top-k 3
```

The data loader looks for the folder whose sub-folders are the classes, so extra wrapper folders inside the zip are fine. Class labels are the folder names.

## Method

| Step | Choice | Why |
|---|---|---|
| Resize | 48x48, `INTER_AREA` | fixed input; area interpolation is right for downscaling |
| Contrast | CLAHE on the LAB lightness channel | road images are often dark or washed out; colour is preserved (it matters for signs) |
| Split | track-aware stratified train/val (`StratifiedGroupKFold`), official `Test.csv` as test set | GTSRB files are `<class>_<track>_<frame>`: ~30 near-identical frames per physical sign. A random split would leak them across train and test and inflate scores |
| Augmentation | small rotation, zoom, shift, contrast; **no flips** | left/right signs are different classes |
| Imbalance | balanced class weights | sign datasets are skewed; report macro-F1 as well as accuracy |
| Model | 3 conv blocks (2x Conv+BN+ReLU), GAP, dropout | small, fast on CPU |

Scaling to [0, 1] lives inside the model, so training and serving share identical preprocessing.

## Results

Fill this in after running the notebook on the real dataset (`models/metrics.json` has the numbers; test set = the dataset's official `Test.csv`):

| Metric (test set) | Value |
|---|---|
| Accuracy | _ |
| Macro-F1 | _ |
| Top-5 accuracy | _ |

## Serve it

```bash
uvicorn app.main:app --port 8000
curl -F "file=@sign.png" "http://localhost:8000/predict?top_k=3"
```

Docker (train first so `models/` is populated):

```bash
docker build -t traffic-sign-api .
docker run -p 8000:8000 traffic-sign-api
```

## Tests

```bash
pytest -q
```

Covers dataset discovery, preprocessing, track-aware splitting (no track in two splits), official test-set loading, a short end-to-end train + serve run on synthetic data, and API error handling (400 on a bad image, 503 when no model is trained).

## Limitations

* Classifies one cropped sign per image. Finding signs inside full road scenes needs a detector (e.g. YOLO) in front of this model.
* Input is 48x48; very similar signs (e.g. speed limits differing by one digit) are the likeliest confusions: check the confusion matrix.
* Trained from scratch; transfer learning (MobileNetV2/EfficientNet) is the obvious next experiment.
