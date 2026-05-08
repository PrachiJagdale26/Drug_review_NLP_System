import importlib
from importlib.util import find_spec
from pathlib import Path
from typing import Any
import re
import time
import threading
import os
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_INDEX = ROOT / "public" / "index.html"
ASSETS_DIR = ROOT / "public" / "assets"
TRAIN_DATA_PATH = ROOT / "data" / "drugsComTrain_raw.csv"

CLASS_NAMES = ["Depression", "Diabetes, Type 2", "High Blood Pressure"]

CLINICAL_KEYWORDS = {
    "pain", "headache", "dizzy", "dizziness", "nausea", "vomit", "vomiting", "fatigue", "tired",
    "sleep", "insomnia", "anxious", "anxiety", "depressed", "depression", "sad", "hopeless",
    "pressure", "hypertension", "blood", "heart", "chest", "palpitation", "palpitations",
    "diabetes", "glucose", "sugar", "insulin", "a1c", "thirst", "urination", "urine",
    "medication", "medicine", "drug", "tablet", "dose", "side", "effect", "symptom", "diagnosed",
}

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "tfidf_lr": {
        "key": "tfidf_lr",
        "name": "TF-IDF + Logistic Regression",
        "accuracy": 0.71,
        "f1": 0.69,
        "speed": "Fast",
        "artifact": ROOT / "models" / "saved" / "tfidf_lr" / "tfidf_lr.pkl",
        "runtime_modules": [],
        "description": "Lightweight classical baseline with the smallest runtime footprint.",
    },
    "bilstm": {
        "key": "bilstm",
        "name": "Word2Vec + BiLSTM",
        "accuracy": 0.78,
        "f1": 0.76,
        "speed": "Medium",
        "artifact": ROOT / "models" / "saved" / "bilstm" / "bilstm.pt",
        "runtime_modules": ["torch", "gensim"],
        "description": "Sequence model with learned embeddings and recurrent context.",
    },
    "bert": {
        "key": "bert",
        "name": "BERT",
        "accuracy": 0.85,
        "f1": 0.84,
        "speed": "Slow",
        "artifact": ROOT / "models" / "saved" / "bert",
        "runtime_modules": ["torch", "transformers"],
        "description": "General-purpose transformer baseline fine-tuned on the review corpus.",
    },
    "biobert": {
        "key": "biobert",
        "name": "BioBERT",
        "accuracy": 0.88,
        "f1": 0.87,
        "speed": "Slow",
        "artifact": ROOT / "models" / "saved" / "biobert",
        "runtime_modules": ["torch", "transformers"],
        "description": "Biomedical transformer tuned for clinical and medication language.",
    },
    "clinicalbert": {
        "key": "clinicalbert",
        "name": "ClinicalBERT",
        "accuracy": 0.87,
        "f1": 0.86,
        "speed": "Slow",
        "artifact": ROOT / "models" / "saved" / "clinicalbert",
        "runtime_modules": ["torch", "transformers"],
        "description": "Clinical-note transformer adapted to symptom-focused language.",
    },
}

# Publicly visible models (frontend/API) — keep other entries as backups in the
# full registry above; only keys listed here are shown to users by default.
# Expose BioBERT model for testing
PUBLIC_MODEL_KEYS = ["biobert"]

def clean_review(text: str) -> str:
    text = BeautifulSoup(text, "html.parser").get_text()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    return " ".join(text.lower().split())


def validate_clinical_input(raw_text: str, cleaned_text: str) -> dict[str, Any]:
    tokens = cleaned_text.split()
    unique_tokens = set(tokens)
    repeated_char_noise = re.search(r"(.)\1{5,}", raw_text.lower()) is not None
    has_bp_pattern = re.search(r"\b\d{2,3}\s*/\s*\d{2,3}\b", raw_text) is not None
    has_number_unit_pattern = re.search(r"\b\d+(?:\.\d+)?\s*(?:mmhg|mg|ml|bpm)\b", raw_text.lower()) is not None
    has_clinical_keyword = any(token in CLINICAL_KEYWORDS for token in unique_tokens)
    has_clinical_signal = has_clinical_keyword or has_bp_pattern or has_number_unit_pattern

    if len(tokens) < 3:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INPUT_TOO_SHORT",
                "message": "Please provide at least 3 words so the model can analyze context.",
                "hint": "Add symptom + duration + severity (example: headache 3 days severe).",
            },
        )

    if repeated_char_noise and len(unique_tokens) < 5:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INPUT_NOISE_DETECTED",
                "message": "Input looks noisy or repeated and cannot be analyzed reliably.",
                "hint": "Use clinical keywords only: symptom, duration, severity, medication, measurements.",
            },
        )

    if not has_clinical_signal:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INPUT_NOT_CLINICAL",
                "message": "Please enter clinically relevant text.",
                "hint": "Keywords: symptom, diagnosis, medication, side effect, BP/glucose value, timeline.",
            },
        )

    return {
        "has_clinical_signal": True,
        "token_count": len(tokens),
        "unique_token_count": len(unique_tokens),
    }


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


def has_module(module_name: str) -> bool:
    return find_spec(module_name) is not None


def model_status(model_key: str) -> dict[str, Any]:
    info = MODEL_CATALOG.get(model_key)
    if info is None:
        return {
            "key": model_key,
            "available": False,
            "reason": "Unknown model key",
        }

    artifact = info["artifact"]
    missing_modules = [module_name for module_name in info["runtime_modules"] if not has_module(module_name)]

    if not artifact.exists():
        return {
            **info,
            "available": False,
            "reason": f"Missing trained artifact at {artifact}",
            "status": "missing-artifact",
        }

    if missing_modules:
        return {
            **info,
            "available": False,
            "reason": f"Missing runtime packages: {', '.join(missing_modules)}",
            "status": "missing-deps",
        }

    return {
        **info,
        "available": True,
        "reason": "",
        "status": "ready",
    }


MODEL_CACHE: dict[str, Any] = {}
REVIEW_DATA: pd.DataFrame | None = None


def load_model(model_key: str) -> Any:
    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    if model_key not in MODEL_CATALOG:
        raise HTTPException(status_code=400, detail="Unknown model key")

    status = model_status(model_key)
    if not status.get("available"):
        raise HTTPException(status_code=503, detail=status.get("reason", "Model unavailable"))

    try:
        if model_key == "tfidf_lr":
            data = joblib.load(status["artifact"])
            model = _TFIDFPipelineModel(data["pipeline"], data["le"])
        elif model_key == "bilstm":
            baseline_models = importlib.import_module("models.baseline_models")
            model = baseline_models.Word2VecBiLSTM.load(str(status["artifact"]))
        else:
            bert_models = importlib.import_module("models.bert_model")
            class_map = {
                "bert": bert_models.BERTClassifier,
                "biobert": bert_models.BioBERTClassifier,
                "clinicalbert": bert_models.ClinicalBERTClassifier,
            }
            model = class_map[model_key].load(str(status["artifact"]))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load {model_key}: {exc}") from exc

    MODEL_CACHE[model_key] = model
    return model


def _single_pass_prediction(model: Any, cleaned_text: str) -> tuple[str, np.ndarray]:
    """Run exactly one model forward pass for lower latency on large models."""
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba([cleaned_text])[0], dtype=float)
        if probs.ndim != 1:
            probs = probs.ravel()

        if hasattr(model, "label_encoder") and hasattr(model.label_encoder, "classes_"):
            classes = list(model.label_encoder.classes_)
        else:
            classes = CLASS_NAMES

        pred_idx = int(np.argmax(probs))
        pred_label = str(classes[pred_idx])
        return pred_label, probs

    pred_label = str(model.predict([cleaned_text])[0])
    probs = np.zeros(len(CLASS_NAMES), dtype=float)
    if pred_label in CLASS_NAMES:
        probs[CLASS_NAMES.index(pred_label)] = 1.0
    return pred_label, probs


def preload_ready_models() -> None:
    """Warm cache with opt-in heavy preloading to keep startup responsive."""
    preload_heavy = os.getenv("MEDNLP_PRELOAD_HEAVY_MODELS", "0").lower() in {"1", "true", "yes", "on"}
    if preload_heavy:
        # Warm only the models that are actually exposed to the UI. This keeps
        # startup bounded while removing the painful first-request delay.
        ready_keys = [key for key in PUBLIC_MODEL_KEYS if model_status(key).get("available")]
    else:
        ready_keys = []

    if not ready_keys:
        return

    def _safe_preload(model_key: str) -> None:
        try:
            load_model(model_key)
        except Exception:
            # Endpoint-level errors still surface on demand.
            return

    with ThreadPoolExecutor(max_workers=min(2, len(ready_keys))) as pool:
        list(pool.map(_safe_preload, ready_keys))


def load_review_data() -> pd.DataFrame:
    global REVIEW_DATA
    if REVIEW_DATA is not None:
        return REVIEW_DATA

    if not TRAIN_DATA_PATH.exists():
        REVIEW_DATA = pd.DataFrame(columns=["drugName", "condition", "review", "rating", "usefulCount", "review_clean"])
        return REVIEW_DATA

    df = pd.read_csv(TRAIN_DATA_PATH, usecols=["drugName", "condition", "review", "rating", "usefulCount"])
    df = df.dropna(subset=["drugName", "condition", "review", "rating"]).copy()
    df["review_clean"] = df["review"].astype(str).map(clean_review)
    REVIEW_DATA = df
    return REVIEW_DATA


def recommend_drugs(condition: str, cleaned_input: str, top_n: int = 5) -> list[dict[str, Any]]:
    df = load_review_data()
    if df.empty:
        return []

    subset = df[df["condition"].astype(str).str.lower() == condition.lower()].copy()
    if subset.empty:
        return []

    tokens = [token for token in sorted(set(cleaned_input.split())) if len(token) >= 4][:8]
    if tokens:
        match_score = np.zeros(len(subset), dtype=float)
        reviews = subset["review_clean"].astype(str)
        for token in tokens:
            pattern = rf"\b{re.escape(token)}\b"
            match_score += reviews.str.contains(pattern, regex=True, na=False).astype(float).to_numpy()
        subset["input_match"] = match_score
    else:
        subset["input_match"] = 0.0

    grouped = (
        subset.groupby("drugName", as_index=False)
        .agg(
            avg_rating=("rating", "mean"),
            reviews=("rating", "count"),
            useful_votes=("usefulCount", "mean"),
            input_match=("input_match", "mean"),
        )
    )

    grouped = grouped[grouped["reviews"] >= 3]
    grouped = grouped.sort_values(
        by=["input_match", "avg_rating", "useful_votes", "reviews"],
        ascending=[False, False, False, False],
    ).head(top_n)

    return [
        {
            "name": str(row["drugName"]),
            "avg_rating": round(float(row["avg_rating"]), 2),
            "reviews": int(row["reviews"]),
            "input_match": round(float(row["input_match"]), 2),
        }
        for _, row in grouped.iterrows()
    ]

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


@app.on_event("startup")
def warm_models_on_startup() -> None:
    threading.Thread(target=preload_ready_models, daemon=True).start()


class PredictRequest(BaseModel):
    review_text: str = Field(min_length=10, max_length=5000)
    model_key: str = Field(default="biobert")


def list_models() -> list[dict[str, Any]]:
    # Only expose models listed in PUBLIC_MODEL_KEYS; keep others as backups.
    return [model_status(model_key) for model_key in PUBLIC_MODEL_KEYS if model_key in MODEL_CATALOG]


def infer(payload: PredictRequest) -> dict[str, Any]:
    started = time.perf_counter()
    cleaned = clean_review(payload.review_text)
    validation = validate_clinical_input(payload.review_text, cleaned)
    fallback_used = False
    fallback_reason = ""

    try:
        model = load_model(payload.model_key)
        active_model_key = payload.model_key
    except Exception as primary_exc:
        # Keep the app usable on constrained machines by falling back to the
        # lightweight TF-IDF model when the requested transformer cannot load.
        fallback_used = True
        fallback_reason = str(primary_exc)
        active_model_key = "tfidf_lr"
        model = load_model(active_model_key)

    pred, probs = _single_pass_prediction(model, cleaned)

    if hasattr(model, "label_encoder") and hasattr(model.label_encoder, "classes_"):
        classes = list(model.label_encoder.classes_)
    else:
        classes = CLASS_NAMES

    conf_idx = int(np.argmax(probs))
    confidence = float(probs[conf_idx])
    analysis_note = ""
    if confidence < 0.45:
        analysis_note = "Low confidence: consider adding timeline, severity, and medication details for stronger prediction quality."

    class_probs = [{"condition": str(name), "probability": float(p)} for name, p in zip(classes, probs)]

    return {
        "prediction": str(pred),
        "confidence": confidence,
        "model": MODEL_CATALOG[active_model_key]["name"],
        "model_key": active_model_key,
        "class_probabilities": class_probs,
        "recommendations": recommend_drugs(str(pred), cleaned),
        "cleaned_text": cleaned,
        "analysis_note": analysis_note,
        "input_quality": validation,
        "inference_ms": round((time.perf_counter() - started) * 1000, 2),
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
    }


@app.get("/")
def home() -> FileResponse:
    if PUBLIC_INDEX.exists():
        return FileResponse(PUBLIC_INDEX)
    return JSONResponse({"error": "public/index.html not found"}, status_code=500)


@app.get("/favicon.ico")
def favicon() -> Response:
    # Avoid repeated 404 noise in browser console when favicon is not provided.
    return Response(status_code=204)


@app.get("/health")
def health() -> dict[str, Any]:
    default_status = model_status(PUBLIC_MODEL_KEYS[0]) if PUBLIC_MODEL_KEYS else model_status("tfidf_lr")
    return {
        "status": "ok" if default_status["available"] else "error",
        "model": default_status["name"],
        "model_load_error": default_status.get("reason", ""),
        "assets_dir": "present" if ASSETS_DIR.exists() else "missing",
        "models": list_models(),
    }


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return health()


@app.get("/models")
def models() -> dict[str, Any]:
    return {"models": list_models()}


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return models()


@app.post("/predict")
def predict(payload: PredictRequest):
    return JSONResponse(infer(payload))


@app.post("/api/predict")
def api_predict(payload: PredictRequest):
    return JSONResponse(infer(payload))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8090)
