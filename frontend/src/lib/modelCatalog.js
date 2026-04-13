export const DEFAULT_MODEL_KEY = "tfidf_lr";

export const MODEL_CATALOG = [
  {
    key: "tfidf_lr",
    name: "TF-IDF + Logistic Regression",
    accuracy: 0.71,
    f1: 0.69,
    speed: "Fast",
    description: "Lightweight baseline with the smallest runtime footprint.",
  },
  {
    key: "bilstm",
    name: "Word2Vec + BiLSTM",
    accuracy: 0.78,
    f1: 0.76,
    speed: "Medium",
    description: "Sequence model with learned embeddings and recurrent context.",
  },
  {
    key: "bert",
    name: "BERT",
    accuracy: 0.85,
    f1: 0.84,
    speed: "Slow",
    description: "General-purpose transformer baseline fine-tuned on the corpus.",
  },
  {
    key: "biobert",
    name: "BioBERT",
    accuracy: 0.88,
    f1: 0.87,
    speed: "Slow",
    description: "Biomedical transformer adapted to clinical and medication language.",
  },
  {
    key: "clinicalbert",
    name: "ClinicalBERT",
    accuracy: 0.87,
    f1: 0.86,
    speed: "Slow",
    description: "Clinical-note transformer matched to symptom-focused text.",
  },
];