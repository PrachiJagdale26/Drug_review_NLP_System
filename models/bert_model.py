"""
models/bert_model.py
====================
Transformer-based classifiers:
  3. BERT (bert-base-uncased)
  4. BioBERT / ClinicalBERT  (dmis-lab/biobert-base-cased-v1.1
                               or emilyalsentzer/Bio_ClinicalBERT)

Both use HuggingFace Transformers and expose the same
fit / predict / evaluate interface as the baseline models.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler


# ══════════════════════════════════════════════════════════════════════════════
# Shared Dataset
# ══════════════════════════════════════════════════════════════════════════════

class ReviewTokenDataset(Dataset):
    """
    Tokenises raw review strings on the fly using a HuggingFace tokenizer.
    """

    def __init__(self, texts: list[str], labels: list[int],
                 tokenizer, max_len: int = 256):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ══════════════════════════════════════════════════════════════════════════════
# Base transformer class (shared logic for BERT & BioBERT)
# ══════════════════════════════════════════════════════════════════════════════

class TransformerClassifier:
    """
    Generic fine-tunable sequence classifier built on top of any
    HuggingFace AutoModelForSequenceClassification checkpoint.

    Sub-classes only need to set `DEFAULT_CHECKPOINT`.
    """

    DEFAULT_CHECKPOINT = "bert-base-uncased"

    def __init__(self, model_name: Optional[str] = None,
                 max_len: int = 256, num_epochs: int = 4,
                 batch_size: int = 16, lr: float = 2e-5,
                 warmup_ratio: float = 0.1,
                 device: Optional[str] = None):
        self.model_name   = model_name or self.DEFAULT_CHECKPOINT
        self.max_len      = max_len
        self.num_epochs   = num_epochs
        self.batch_size   = batch_size
        self.lr           = lr
        self.warmup_ratio = warmup_ratio
        self.device       = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.label_encoder = LabelEncoder()
        self.tokenizer    = None
        self.model        = None

    # ── private ────────────────────────────────────────────────────────
    def _init_model_and_tokenizer(self, num_labels: int):
        # Try to load a fast tokenizer first; fall back to the slow tokenizer
        # if the fast backend isn't available or conversion fails.
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,   # handles label-head swaps
                attn_implementation="eager",
            ).to(self.device)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
            ).to(self.device)

    # ── public API ─────────────────────────────────────────────────────
    def fit(self, X_train: list[str], y_train: list[str]):
        y_enc  = self.label_encoder.fit_transform(y_train)
        n_cls  = len(self.label_encoder.classes_)
        self._init_model_and_tokenizer(n_cls)

        dataset = ReviewTokenDataset(X_train, list(y_enc),
                                     self.tokenizer, self.max_len)
        loader  = DataLoader(dataset, batch_size=self.batch_size,
                             shuffle=True, num_workers=2, pin_memory=True)

        total_steps  = len(loader) * self.num_epochs
        warmup_steps = int(total_steps * self.warmup_ratio)

        optimiser = AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimiser,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        use_amp = (self.device.startswith("cuda") and hasattr(torch.cuda, "amp"))
        scaler = GradScaler() if use_amp else None
        self.model.train()
        for epoch in range(self.num_epochs):
            total_loss, correct, total = 0, 0, 0
            pbar = tqdm(loader, desc=f"  [{self.model_name}] Epoch {epoch+1}/{self.num_epochs}")
            for batch in pbar:
                input_ids  = batch["input_ids"].to(self.device)
                attn_mask  = batch["attention_mask"].to(self.device)
                labels     = batch["labels"].to(self.device)

                optimiser.zero_grad()
                if use_amp:
                    with autocast():
                        outputs = self.model(input_ids=input_ids,
                                             attention_mask=attn_mask,
                                             labels=labels)
                        loss = outputs.loss
                    scaler.scale(loss).backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(optimiser)
                    scaler.update()
                else:
                    outputs = self.model(input_ids=input_ids,
                                         attention_mask=attn_mask,
                                         labels=labels)
                    loss = outputs.loss
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimiser.step()

                scheduler.step()

                total_loss += loss.item()
                preds = outputs.logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}",
                                 acc=f"{correct/total:.3f}")

            print(f"  Epoch {epoch+1} — avg loss: {total_loss/len(loader):.4f}, "
                  f"train acc: {correct/total:.4f}")
        return self

    def predict(self, X: list[str]) -> np.ndarray:
        self.model.eval()
        preds = []
        batch_size = max(1, getattr(self, "batch_size", 16))
        if self.device == "cpu":
            batch_size = min(batch_size, 1)
        with torch.inference_mode():
            for i in range(0, len(X), batch_size):
                batch_texts = X[i : i + batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    max_length=self.max_len,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                batch_preds = logits.argmax(dim=-1).cpu().numpy().tolist()
                preds.extend(batch_preds)
        return self.label_encoder.inverse_transform(np.array(preds))

    def predict_proba(self, X: list[str]) -> np.ndarray:
        """Return softmax probabilities — needed for SHAP."""
        self.model.eval()
        probs = []
        batch_size = max(1, getattr(self, "batch_size", 16))
        if self.device == "cpu":
            batch_size = min(batch_size, 1)
        with torch.inference_mode():
            for i in range(0, len(X), batch_size):
                batch_texts = X[i : i + batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    max_length=self.max_len,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                batch_probs = torch.softmax(logits, dim=-1).cpu().numpy()
                probs.append(batch_probs)
        if probs:
            return np.vstack(probs)
        return np.zeros((0, len(self.label_encoder.classes_)))

    def evaluate(self, X_test: list[str], y_test: list[str]) -> dict:
        y_pred = self.predict(X_test)
        return {
            "accuracy":    accuracy_score(y_test, y_pred),
            "f1_macro":    f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report":      classification_report(y_test, y_pred),
        }

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        # Save label encoder classes
        with open(os.path.join(directory, "label_classes.json"), "w") as f:
            json.dump(list(self.label_encoder.classes_), f)
        print(f"[{self.model_name}] Saved → {directory}")

    @classmethod
    def load(cls, directory: str, device: Optional[str] = None):
        obj = cls(model_name=directory, device=device)
        # Try fast tokenizer first, fall back to slow tokenizer if needed.
        try:
            obj.tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True)
        except Exception:
            obj.tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=False)
        with open(os.path.join(directory, "label_classes.json")) as f:
            classes = json.load(f)
        obj.label_encoder.classes_ = np.array(classes)
        # Try loading with memory-saving options where available to reduce
        # peak CPU memory on machines without large RAM/GPU. Transformers
        # supports `low_cpu_mem_usage=True` in newer versions — use it
        # when possible and fall back to the default loader on error.
        try:
            obj.model = AutoModelForSequenceClassification.from_pretrained(
                directory,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            ).to(obj.device)
        except TypeError:
            # Older transformers versions may not accept low_cpu_mem_usage
            obj.model = AutoModelForSequenceClassification.from_pretrained(directory).to(obj.device)
        except Exception:
            # Final fallback: attempt to load to CPU without casting
            obj.model = AutoModelForSequenceClassification.from_pretrained(directory)
            try:
                obj.model.to(obj.device)
            except Exception:
                pass
        obj.model.eval()
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# 3. BERT
# ══════════════════════════════════════════════════════════════════════════════

class BERTClassifier(TransformerClassifier):
    """
    Fine-tuned BERT (bert-base-uncased) for patient-condition classification.

    Best used as the general-purpose transformer baseline before moving
    to domain-specific models.
    """
    DEFAULT_CHECKPOINT = "bert-base-uncased"


# ══════════════════════════════════════════════════════════════════════════════
# 4. BioBERT / ClinicalBERT
# ══════════════════════════════════════════════════════════════════════════════

class BioBERTClassifier(TransformerClassifier):
    """
    Fine-tuned BioBERT (dmis-lab/biobert-base-cased-v1.1).

    Pre-trained on PubMed abstracts and PubMed Central full-text articles,
    so it captures biomedical terminology far better than general BERT.
    Swap `DEFAULT_CHECKPOINT` to 'emilyalsentzer/Bio_ClinicalBERT' for a
    model trained on MIMIC-III clinical notes instead.
    """
    DEFAULT_CHECKPOINT = "dmis-lab/biobert-base-cased-v1.1"
    def __init__(self, model_name: Optional[str] = None,
                 max_len: int = 64, num_epochs: int = 1,
                 batch_size: int = 4, lr: float = 2e-5,
                 warmup_ratio: float = 0.1, device: Optional[str] = None):
        # Use smaller max_len, fewer epochs and larger batch size for a fast run
        super().__init__(model_name=model_name or self.DEFAULT_CHECKPOINT,
                         max_len=max_len, num_epochs=num_epochs,
                         batch_size=batch_size, lr=lr,
                         warmup_ratio=warmup_ratio, device=device)


class ClinicalBERTClassifier(TransformerClassifier):
    """
    Fine-tuned ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT).

    Trained on ~2 million clinical notes from the MIMIC-III database.
    Typically outperforms BioBERT on patient-facing text because the
    language style (informal, symptom-focused) matches the drug review corpus.
    """
    DEFAULT_CHECKPOINT = "emilyalsentzer/Bio_ClinicalBERT"