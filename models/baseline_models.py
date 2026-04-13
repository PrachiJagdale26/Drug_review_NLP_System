"""
models/baseline_models.py
=========================
Baseline classifiers:
  1. TF-IDF + Logistic Regression
  2. Word2Vec + BiLSTM  (matches the original notebook architecture)

Both expose a common sklearn-style interface:
    model.fit(X_train, y_train)
    model.predict(X)
    model.evaluate(X_test, y_test) -> dict
"""

import numpy as np
import joblib
import os
from pathlib import Path

# ── sklearn baseline ──────────────────────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline

# ── deep-learning baseline ────────────────────────────────────────────────────
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from nltk.tokenize import word_tokenize

# Optional import for Word2Vec
try:
    from gensim.models import Word2Vec
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False


# ══════════════════════════════════════════════════════════════════════════════
# 1. TF-IDF + Logistic Regression
# ══════════════════════════════════════════════════════════════════════════════

class TFIDFLogisticRegression:
    """
    Baseline #1 — TF-IDF feature extraction followed by Logistic Regression.

    This is the simplest NLP classification pipeline and acts as the
    performance floor for the benchmark.
    """

    def __init__(self, max_features: int = 50_000, ngram_range=(1, 2),
                 C: float = 1.0, max_iter: int = 1000):
        self.label_encoder = LabelEncoder()
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                sublinear_tf=True,          # log(1+tf) — helps with long docs
            )),
            ("clf", LogisticRegression(
                C=C,
                max_iter=max_iter,
                class_weight="balanced",    # handles class imbalance
                solver="saga",
                n_jobs=-1,
            )),
        ])

    # ------------------------------------------------------------------
    def fit(self, X_train: list[str], y_train: list[str]):
        y_enc = self.label_encoder.fit_transform(y_train)
        self.pipeline.fit(X_train, y_enc)
        return self

    def predict(self, X: list[str]) -> np.ndarray:
        y_enc = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(X)

    def evaluate(self, X_test: list[str], y_test: list[str]) -> dict:
        y_pred = self.predict(X_test)
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report": classification_report(y_test, y_pred),
        }

    def save(self, path: str = "models/saved/tfidf_lr.pkl"):
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "le": self.label_encoder}, path)
        print(f"[TF-IDF LR] Saved → {path}")

    @classmethod
    def load(cls, path: str = "models/saved/tfidf_lr.pkl"):
        obj = cls()
        data = joblib.load(path)
        obj.pipeline = data["pipeline"]
        obj.label_encoder = data["le"]
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# 2. Word2Vec + BiLSTM   (original notebook architecture, refactored)
# ══════════════════════════════════════════════════════════════════════════════

class ReviewDataset(Dataset):
    """PyTorch Dataset that pads / truncates tokenised reviews."""

    def __init__(self, sequences: list[list[int]], labels: list[int],
                 max_len: int = 200):
        self.sequences = sequences
        self.labels    = labels
        self.max_len   = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_len]
        pad = self.max_len - len(seq)
        seq = seq + [0] * pad
        return (torch.tensor(seq, dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long))


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM classifier.

    Architecture (matches original notebook):
        Embedding  →  BiLSTM  →  Dropout  →  Linear
    """

    def __init__(self, vocab_size: int, embed_dim: int = 100,
                 hidden_dim: int = 128, num_classes: int = 3,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)  # *2 for bidirectional

    def forward(self, x):
        emb = self.dropout(self.embedding(x))          # (B, T, E)
        out, (h, _) = self.lstm(emb)                   # (B, T, 2H)
        # Concatenate forward and backward final hidden states
        h = torch.cat([h[-2], h[-1]], dim=1)           # (B, 2H)
        return self.fc(self.dropout(h))                 # (B, C)


class Word2VecBiLSTM:
    """
    Baseline #2 — Word2Vec embeddings initialise an Embedding layer that
    is fine-tuned inside a BiLSTM classifier.

    Steps:
      1. Train a Word2Vec model on the training corpus.
      2. Build a vocabulary (word → index).
      3. Initialise the Embedding matrix from Word2Vec weights.
      4. Fine-tune BiLSTM end-to-end.
    
    ⚠️  REQUIRES: gensim package (not included in requirements.txt by default
    due to Python 3.14 compatibility issues. Use Python 3.11/3.12 or install
    MSVC C++ Build Tools to enable this model.)
    """

    def __init__(self, embed_dim: int = 100, hidden_dim: int = 128,
                 max_len: int = 200, num_epochs: int = 10,
                 batch_size: int = 64, lr: float = 1e-3,
                 device: str | None = None):
        self.embed_dim   = embed_dim
        self.hidden_dim  = hidden_dim
        self.max_len     = max_len
        self.num_epochs  = num_epochs
        self.batch_size  = batch_size
        self.lr          = lr
        self.device      = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.label_encoder = LabelEncoder()
        self.word2idx: dict[str, int] = {}
        self.model: BiLSTMClassifier | None = None
        self.w2v_model: Word2Vec | None = None

    # ── private helpers ────────────────────────────────────────────────
    def _tokenize(self, texts: list[str]) -> list[list[str]]:
        return [word_tokenize(t.lower()) for t in texts]

    def _build_vocab(self, tokenized: list[list[str]]) -> dict[str, int]:
        vocab = {"<PAD>": 0, "<UNK>": 1}
        for tokens in tokenized:
            for t in tokens:
                if t not in vocab:
                    vocab[t] = len(vocab)
        return vocab

    def _texts_to_sequences(self, tokenized: list[list[str]]) -> list[list[int]]:
        unk = self.word2idx.get("<UNK>", 1)
        return [[self.word2idx.get(t, unk) for t in tokens]
                for tokens in tokenized]

    def _build_embedding_matrix(self) -> torch.Tensor:
        vocab_size = len(self.word2idx)
        matrix = np.zeros((vocab_size, self.embed_dim))
        for word, idx in self.word2idx.items():
            if word in self.w2v_model.wv:
                matrix[idx] = self.w2v_model.wv[word]
        return torch.tensor(matrix, dtype=torch.float)

    # ── public API ─────────────────────────────────────────────────────
    def fit(self, X_train: list[str], y_train: list[str]):
        if not HAS_GENSIM:
            raise ImportError(
                "Word2VecBiLSTM requires gensim to be installed. "
                "Please install it with: pip install gensim"
            )
        
        y_enc   = self.label_encoder.fit_transform(y_train)
        n_cls   = len(self.label_encoder.classes_)
        tokenized = self._tokenize(X_train)

        # Train Word2Vec on training corpus
        self.w2v_model = Word2Vec(
            sentences=tokenized, vector_size=self.embed_dim,
            window=5, min_count=1, workers=4,
        )

        self.word2idx = self._build_vocab(tokenized)
        sequences     = self._texts_to_sequences(tokenized)
        embed_matrix  = self._build_embedding_matrix()

        # Build model + load pre-trained embeddings
        self.model = BiLSTMClassifier(
            vocab_size=len(self.word2idx),
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            num_classes=n_cls,
        ).to(self.device)
        self.model.embedding.weight.data.copy_(embed_matrix.to(self.device))

        dataset    = ReviewDataset(sequences, list(y_enc), self.max_len)
        loader     = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimiser  = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion  = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(self.num_epochs):
            total_loss = 0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimiser.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                total_loss += loss.item()
            avg = total_loss / len(loader)
            print(f"  [BiLSTM] Epoch {epoch+1}/{self.num_epochs} — loss: {avg:.4f}")
        return self

    def _encode_texts(self, X: list[str]) -> list[list[int]]:
        tokenized = self._tokenize(X)
        return self._texts_to_sequences(tokenized)

    def predict(self, X: list[str]) -> np.ndarray:
        self.model.eval()
        seqs = self._encode_texts(X)
        ds   = ReviewDataset(seqs, [0] * len(seqs), self.max_len)
        dl   = DataLoader(ds, batch_size=self.batch_size)
        preds = []
        with torch.no_grad():
            for xb, _ in dl:
                logits = self.model(xb.to(self.device))
                preds.extend(logits.argmax(dim=1).cpu().numpy())
        return self.label_encoder.inverse_transform(preds)

    def predict_proba(self, X: list[str]) -> np.ndarray:
        self.model.eval()
        seqs = self._encode_texts(X)
        ds   = ReviewDataset(seqs, [0] * len(seqs), self.max_len)
        dl   = DataLoader(ds, batch_size=self.batch_size)
        probs = []
        with torch.no_grad():
            for xb, _ in dl:
                logits = self.model(xb.to(self.device))
                probs.extend(torch.softmax(logits, dim=1).cpu().numpy())
        return np.array(probs)

    def evaluate(self, X_test: list[str], y_test: list[str]) -> dict:
        y_pred = self.predict(X_test)
        return {
            "accuracy":    accuracy_score(y_test, y_pred),
            "f1_macro":    f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "report":      classification_report(y_test, y_pred),
        }

    def save(self, path: str = "models/saved/bilstm.pt"):
        os.makedirs(Path(path).parent, exist_ok=True)
        torch.save({
            "state_dict":    self.model.state_dict(),
            "word2idx":      self.word2idx,
            "label_encoder": self.label_encoder,
            "config": {
                "embed_dim":  self.embed_dim,
                "hidden_dim": self.hidden_dim,
                "max_len":    self.max_len,
                "n_classes":  len(self.label_encoder.classes_),
            },
        }, path)
        print(f"[BiLSTM] Saved → {path}")

    @classmethod
    def load(cls, path: str = "models/saved/bilstm.pt"):
        checkpoint = torch.load(path, map_location="cpu")
        cfg = checkpoint["config"]
        obj = cls(embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"],
                  max_len=cfg["max_len"])
        obj.word2idx      = checkpoint["word2idx"]
        obj.label_encoder = checkpoint["label_encoder"]
        obj.model = BiLSTMClassifier(
            vocab_size=len(obj.word2idx),
            embed_dim=cfg["embed_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_classes=cfg["n_classes"],
        )
        obj.model.load_state_dict(checkpoint["state_dict"])
        obj.model.eval()
        return obj