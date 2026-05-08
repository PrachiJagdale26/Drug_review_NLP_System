import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.bert_model import BioBERTClassifier
import pandas as pd

print('Loading saved BioBERT from models/saved/biobert ...')
model = BioBERTClassifier.load('models/saved/biobert')
print('Loaded. Reading test data...')

df = pd.read_csv('data/drugsComTest_raw.csv')
texts = df['review'].astype(str).tolist()[:10]
print(f'Predicting {len(texts)} samples...')
preds = model.predict(texts)
probs = model.predict_proba(texts)
for i, (t, p, pr) in enumerate(zip(texts, preds, probs)):
    print(f'[{i}] Pred: {p} | Probs: {pr} | Text start: {t[:80].replace("\n", " ")!s}')
print('Done')
