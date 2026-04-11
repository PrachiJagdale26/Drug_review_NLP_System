#!/usr/bin/env python
"""Test script to verify the models can be imported without gensim."""

import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

print("Testing model imports without gensim...")
print()

try:
    from models.baseline_models import TFIDFLogisticRegression
    print("✓ TFIDFLogisticRegression imported successfully")
except Exception as e:
    print(f"✗ TFIDFLogisticRegression import failed: {e}")
    sys.exit(1)

try:
    from models.baseline_models import Word2VecBiLSTM
    print("✓ Word2VecBiLSTM imported successfully (gensim optional)")
except Exception as e:
    print(f"✗ Word2VecBiLSTM import failed: {e}")
    sys.exit(1)

try:
    from models.bert_model import BERTClassifier, BioBERTClassifier, ClinicalBERTClassifier
    print("✓ BERT models imported successfully")
except Exception as e:
    print(f"✗ BERT models import failed: {e}")
    sys.exit(1)

try:
    from utils.preprocessing import clean_review
    print("✓ Preprocessing utils imported successfully")
except Exception as e:
    print(f"✗ Preprocessing utils import failed: {e}")
    sys.exit(1)

print()
print("✓✓✓ All critical imports successful! ✓✓✓")
print()
print("Note: Word2Vec training will fail with helpful error if gensim is not installed.")
print("For other models (BERT, BioBERT, etc.), gensim is not required.")
