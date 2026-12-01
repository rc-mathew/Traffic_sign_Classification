"""FastAPI inference service.

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import os

from fastapi import FastAPI, File, HTTPException, UploadFile

from tsc.predict import Classifier

MODEL_DIR = os.getenv("MODEL_DIR", "models")
app = FastAPI(title="Traffic Sign Classifier", version="0.1.0")
_clf: Classifier | None = None


def get_classifier() -> Classifier:
    global _clf
    if _clf is None:
        try:
            _clf = Classifier(MODEL_DIR)
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return _clf


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _clf is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    data = await file.read()
    clf = get_classifier()
    try:
        preds = clf.predict_bytes(data, top_k=max(1, min(top_k, len(clf.labels))))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"filename": file.filename, "predictions": preds}
