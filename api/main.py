"""
FastAPI inference service for MedNLP.

This keeps the same model loading and prediction behavior used in the Streamlit app,
so the frontend can change without changing model logic or result flow.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.preprocessing import clean_review

app = FastAPI(title="MedNLP Inference API", version="1.0.0")

cors_origins_env = os.environ.get("FRONTEND_ORIGIN", "*").strip()
if cors_origins_env == "*":
    allow_origins = ["*"]
else:
    allow_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = ["Depression", "Diabetes, Type 2", "High Blood Pressure"]

MODEL_INFO = {
    "tfidf_lr": {"name": "TF-IDF + LR", "accuracy": 0.71, "f1": 0.69, "speed": "Fast"},
    "bilstm": {"name": "Word2Vec + BiLSTM", "accuracy": 0.78, "f1": 0.76, "speed": "Medium"},
    "bert": {"name": "BERT", "accuracy": 0.85, "f1": 0.84, "speed": "Slow"},
    "biobert": {"name": "BioBERT", "accuracy": 0.88, "f1": 0.87, "speed": "Slow"},
    "clinicalbert": {"name": "ClinicalBERT", "accuracy": 0.87, "f1": 0.86, "speed": "Slow"},
}

DRUG_DATABASE = {
    "Depression": [
        {"name": "Sertraline (Zoloft)", "avg_rating": 7.8, "reviews": 1243},
        {"name": "Escitalopram (Lexapro)", "avg_rating": 7.6, "reviews": 987},
        {"name": "Bupropion (Wellbutrin)", "avg_rating": 7.2, "reviews": 834},
        {"name": "Venlafaxine (Effexor)", "avg_rating": 6.9, "reviews": 721},
        {"name": "Fluoxetine (Prozac)", "avg_rating": 6.7, "reviews": 698},
    ],
    "High Blood Pressure": [
        {"name": "Lisinopril", "avg_rating": 6.5, "reviews": 892},
        {"name": "Amlodipine (Norvasc)", "avg_rating": 6.8, "reviews": 756},
        {"name": "Metoprolol (Lopressor)", "avg_rating": 6.3, "reviews": 643},
        {"name": "Losartan (Cozaar)", "avg_rating": 7.0, "reviews": 589},
        {"name": "Hydrochlorothiazide", "avg_rating": 6.1, "reviews": 512},
    ],
    "Diabetes, Type 2": [
        {"name": "Metformin", "avg_rating": 7.1, "reviews": 1102},
        {"name": "Empagliflozin (Jardiance)", "avg_rating": 7.4, "reviews": 423},
        {"name": "Semaglutide (Ozempic)", "avg_rating": 8.2, "reviews": 387},
        {"name": "Sitagliptin (Januvia)", "avg_rating": 6.9, "reviews": 345},
        {"name": "Dulaglutide (Trulicity)", "avg_rating": 7.6, "reviews": 298},
    ],
}


class _DemoModel:
    _KEYWORDS = {
        "Depression": [
            "depress", "sad", "anxious", "mood", "suicid", "antidepressant", "sertraline", "zoloft",
            "wellbutrin", "prozac", "citalopram", "effexor", "cry", "hopeless", "fatigue", "sleep", "numb",
        ],
        "High Blood Pressure": [
            "blood pressure", "hypertension", "heart", "lisinopril", "amlodipine", "metoprolol",
            "bystolic", "dizzy", "headache", "chest",
        ],
        "Diabetes, Type 2": [
            "diabetes", "blood sugar", "glucose", "insulin", "metformin", "a1c", "type 2", "thirst", "urination",
        ],
    }

    label_encoder = type("LE", (), {"classes_": np.array(CLASS_NAMES)})()

    def predict(self, texts: list[str]) -> list[str]:
        preds: list[str] = []
        for text in texts:
            text_lower = text.lower()
            scores = {
                cls_name: sum(1 for kw in keywords if kw in text_lower)
                for cls_name, keywords in self._KEYWORDS.items()
            }
            preds.append(max(scores, key=scores.get))
        return preds

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        probs: list[np.ndarray] = []
        for text in texts:
            text_lower = text.lower()
            scores = np.array(
                [sum(1 for kw in kws if kw in text_lower) for kws in self._KEYWORDS.values()],
                dtype=float,
            )
            if scores.sum() == 0:
                scores = np.ones(len(CLASS_NAMES), dtype=float)
            probs.append(scores / scores.sum())
        return np.array(probs)


MODEL_CACHE: dict[str, Any] = {}


def load_model(model_key: str):
    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    save_dir = ROOT / "models" / "saved"
    model = None

    try:
        if model_key == "tfidf_lr":
            pkl_path = save_dir / "tfidf_lr" / "tfidf_lr.pkl"
            if pkl_path.exists():
                from models.baseline_models import TFIDFLogisticRegression

                model = TFIDFLogisticRegression.load(str(pkl_path))
        elif model_key == "bilstm":
            pt_path = save_dir / "bilstm" / "bilstm.pt"
            if pt_path.exists():
                from models.baseline_models import Word2VecBiLSTM

                model = Word2VecBiLSTM.load(str(pt_path))
        elif model_key in ("bert", "biobert", "clinicalbert"):
            model_dir = save_dir / model_key
            if model_dir.exists():
                cls_map = {
                    "bert": "models.bert_model.BERTClassifier",
                    "biobert": "models.bert_model.BioBERTClassifier",
                    "clinicalbert": "models.bert_model.ClinicalBERTClassifier",
                }
                mod_name, cls_name = cls_map[model_key].rsplit(".", 1)
                mod = importlib.import_module(mod_name)
                cls = getattr(mod, cls_name)
                model = cls.load(str(model_dir))
    except Exception:
        model = None

    if model is None:
        model = _DemoModel()

    MODEL_CACHE[model_key] = model
    return model


def safe_predict_proba(model, text: str) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        return np.array(probs, dtype=float)

    pred = model.predict([text])[0]
    classes = list(getattr(model.label_encoder, "classes_", np.array(CLASS_NAMES)))
    probs = np.full(len(classes), 0.02, dtype=float)
    try:
        idx = classes.index(pred)
    except ValueError:
        idx = int(np.argmax(probs))
    probs[idx] = 0.92
    probs = probs / probs.sum()
    return probs


def get_word_impacts_fast(model, text: str, top_n: int = 12):
    words = list(set(text.lower().split()))
    if not words:
        return []

    base_prob = safe_predict_proba(model, text)
    pred_idx = int(base_prob.argmax())
    impacts = []

    for word in words:
        masked = text.replace(word, "")
        new_prob = safe_predict_proba(model, masked)
        delta = float(base_prob[pred_idx] - new_prob[pred_idx])
        impacts.append((word, delta))

    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    return impacts[:top_n]


def get_drug_recommendations(condition: str, top_n: int = 3):
    return sorted(
        DRUG_DATABASE.get(condition, []),
        key=lambda item: item["avg_rating"],
        reverse=True,
    )[:top_n]


class PredictRequest(BaseModel):
    review_text: str = Field(..., min_length=2)
    model_key: str = Field(default="biobert")
    top_n_drugs: int = Field(default=3, ge=1, le=5)
    include_explainability: bool = True


class ModelInfoResponse(BaseModel):
    key: str
    name: str
    accuracy: float
    f1: float
    speed: str


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    models = [
        {
            "key": key,
            "name": meta["name"],
            "accuracy": meta["accuracy"],
            "f1": meta["f1"],
            "speed": meta["speed"],
        }
        for key, meta in MODEL_INFO.items()
    ]
    return {"models": models}


@app.post("/predict")
def predict(payload: PredictRequest):
    if payload.model_key not in MODEL_INFO:
        raise HTTPException(status_code=400, detail="Unsupported model key")

    model = load_model(payload.model_key)
    cleaned = clean_review(payload.review_text)
    pred = str(model.predict([cleaned])[0])
    proba = safe_predict_proba(model, cleaned)

    classes = list(getattr(model.label_encoder, "classes_", np.array(CLASS_NAMES)))
    confidence_by_class = [
        {"label": str(label), "probability": float(prob)}
        for label, prob in zip(classes, proba)
    ]

    confidence = float(np.max(proba))
    drugs = get_drug_recommendations(pred, payload.top_n_drugs)

    explainability = []
    if payload.include_explainability:
        explainability = [
            {"word": word, "score": score}
            for word, score in get_word_impacts_fast(model, cleaned, top_n=12)
        ]

    return {
        "predicted_condition": pred,
        "confidence": confidence,
        "model": MODEL_INFO[payload.model_key],
        "model_key": payload.model_key,
        "cleaned_text": cleaned,
        "confidence_by_class": confidence_by_class,
        "drug_recommendations": drugs,
        "explainability": explainability,
        "disclaimer": (
            "This tool is for educational and research purposes only. "
            "It does not constitute medical advice."
        ),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, reload=True)
