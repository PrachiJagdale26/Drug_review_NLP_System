from pathlib import Path
from typing import Any
import re

from bs4 import BeautifulSoup
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_INDEX = ROOT / "public" / "index.html"
ASSETS_DIR = ROOT / "public" / "assets"

CLASS_NAMES = ["Depression", "Diabetes, Type 2", "High Blood Pressure"]

DRUG_DATABASE: dict[str, list[dict[str, Any]]] = {
    "Depression": [
        {"name": "Sertraline (Zoloft)", "avg_rating": 7.8, "reviews": 1243},
        {"name": "Escitalopram (Lexapro)", "avg_rating": 7.6, "reviews": 987},
        {"name": "Bupropion (Wellbutrin)", "avg_rating": 7.2, "reviews": 834},
    ],
    "High Blood Pressure": [
        {"name": "Losartan (Cozaar)", "avg_rating": 7.0, "reviews": 589},
        {"name": "Amlodipine (Norvasc)", "avg_rating": 6.8, "reviews": 756},
        {"name": "Lisinopril", "avg_rating": 6.5, "reviews": 892},
    ],
    "Diabetes, Type 2": [
        {"name": "Semaglutide (Ozempic)", "avg_rating": 8.2, "reviews": 387},
        {"name": "Dulaglutide (Trulicity)", "avg_rating": 7.6, "reviews": 298},
        {"name": "Empagliflozin (Jardiance)", "avg_rating": 7.4, "reviews": 423},
    ],
}


def clean_review(text: str) -> str:
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    return " ".join(text.lower().split())


class _DemoModel:
    _KEYWORDS = {
        "Depression": ["depress", "sad", "anxious", "mood", "hopeless", "sleep"],
        "High Blood Pressure": ["blood pressure", "hypertension", "dizzy", "headache", "heart"],
        "Diabetes, Type 2": ["diabetes", "blood sugar", "glucose", "insulin", "a1c", "thirst"],
    }

    def predict(self, texts: list[str]) -> list[str]:
        preds: list[str] = []
        for text in texts:
            t_low = text.lower()
            scores = {k: sum(1 for kw in v if kw in t_low) for k, v in self._KEYWORDS.items()}
            preds.append(max(scores, key=scores.get))
        return preds

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray] = []
        for text in texts:
            t_low = text.lower()
            scores = np.array([sum(1 for kw in kws if kw in t_low) for kws in self._KEYWORDS.values()], dtype=float)
            if scores.sum() == 0:
                scores = np.ones(len(CLASS_NAMES), dtype=float)
            out.append(scores / scores.sum())
        return np.array(out)


class _TFIDFPipelineModel:
    """Lightweight runtime wrapper to avoid importing torch-heavy training modules."""

    def __init__(self, pipeline: Any, label_encoder: Any) -> None:
        self.pipeline = pipeline
        self.label_encoder = label_encoder

    def predict(self, texts: list[str]) -> list[str]:
        y_enc = self.pipeline.predict(texts)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)


def load_best_available_model() -> tuple[Any, str]:
    tfidf_path = ROOT / "models" / "saved" / "tfidf_lr" / "tfidf_lr.pkl"
    if tfidf_path.exists():
        try:
            data = joblib.load(tfidf_path)
            model = _TFIDFPipelineModel(data["pipeline"], data["le"])
            return model, "TF-IDF + Logistic Regression"
        except Exception:
            # Any sklearn/joblib incompatibility should not crash serverless boot.
            pass
    return _DemoModel(), "Demo Heuristic"


MODEL, MODEL_NAME = load_best_available_model()

app = FastAPI(title="MedNLP API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


class PredictRequest(BaseModel):
    review_text: str = Field(min_length=10, max_length=5000)


def top_drugs(condition: str) -> list[dict[str, Any]]:
    return DRUG_DATABASE.get(condition, [])


def infer(payload: PredictRequest) -> dict[str, Any]:
    cleaned = clean_review(payload.review_text)
    pred = MODEL.predict([cleaned])[0]
    probs = MODEL.predict_proba([cleaned])[0]

    if hasattr(MODEL, "label_encoder") and hasattr(MODEL.label_encoder, "classes_"):
        classes = list(MODEL.label_encoder.classes_)
    else:
        classes = CLASS_NAMES

    conf_idx = int(np.argmax(probs))
    confidence = float(probs[conf_idx])

    class_probs = [{"condition": str(name), "probability": float(p)} for name, p in zip(classes, probs)]

    return {
        "prediction": str(pred),
        "confidence": confidence,
        "model": MODEL_NAME,
        "class_probabilities": class_probs,
        "recommendations": top_drugs(str(pred)),
        "cleaned_text": cleaned,
    }


@app.get("/")
def home() -> FileResponse:
    if PUBLIC_INDEX.exists():
        return FileResponse(PUBLIC_INDEX)
    return JSONResponse({"error": "public/index.html not found"}, status_code=500)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "assets_dir": "present" if ASSETS_DIR.exists() else "missing",
    }


@app.get("/api/health")
def api_health() -> dict[str, str]:
    return health()


@app.post("/predict")
def predict(payload: PredictRequest):
    return JSONResponse(infer(payload))


@app.post("/api/predict")
def api_predict(payload: PredictRequest):
    return JSONResponse(infer(payload))
