"use client";

import { useMemo, useState } from "react";

type ModelMeta = {
  key: string;
  name: string;
  accuracy: number;
  f1: number;
  speed: string;
};

type PredictResponse = {
  predicted_condition: string;
  confidence: number;
  model: { name: string; accuracy: number; f1: number; speed: string };
  model_key: string;
  cleaned_text: string;
  confidence_by_class: Array<{ label: string; probability: number }>;
  drug_recommendations: Array<{ name: string; avg_rating: number; reviews: number }>;
  explainability: Array<{ word: string; score: number }>;
  disclaimer: string;
};

const MODELS: ModelMeta[] = [
  { key: "tfidf_lr", name: "TF-IDF + LR", accuracy: 0.71, f1: 0.69, speed: "Fast" },
  { key: "bilstm", name: "Word2Vec + BiLSTM", accuracy: 0.78, f1: 0.76, speed: "Medium" },
  { key: "bert", name: "BERT", accuracy: 0.85, f1: 0.84, speed: "Slow" },
  { key: "biobert", name: "BioBERT", accuracy: 0.88, f1: 0.87, speed: "Slow" },
  { key: "clinicalbert", name: "ClinicalBERT", accuracy: 0.87, f1: 0.86, speed: "Slow" },
];

const EXAMPLES: Record<string, string> = {
  "Type your own": "",
  "Depression example": "I've been struggling with deep sadness and can't sleep. I cry for no reason and feel completely hopeless about everything.",
  "High Blood Pressure example": "My doctor told me my blood pressure is dangerously high. I get headaches and feel dizzy when I stand up. Heart was racing.",
  "Diabetes example": "I was diagnosed with type 2 diabetes. My blood sugar keeps spiking and I'm constantly thirsty. My A1C was over 9.",
};

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export default function Page() {
  const [selectedExample, setSelectedExample] = useState("Type your own");
  const [reviewText, setReviewText] = useState("");
  const [selectedModel, setSelectedModel] = useState<ModelMeta>(MODELS[3]);
  const [topNDrugs, setTopNDrugs] = useState(3);
  const [showExplainability, setShowExplainability] = useState(true);
  const [showConfidence, setShowConfidence] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PredictResponse | null>(null);

  const bestAccuracy = useMemo(() => Math.max(...MODELS.map((m) => m.accuracy)), []);
  const lowestAccuracy = useMemo(() => Math.min(...MODELS.map((m) => m.accuracy)), []);

  const onExampleChange = (value: string) => {
    setSelectedExample(value);
    setReviewText(EXAMPLES[value] || "");
  };

  const predict = async () => {
    if (!reviewText.trim()) return;
    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          review_text: reviewText,
          model_key: selectedModel.key,
          top_n_drugs: topNDrugs,
          include_explainability: showExplainability,
        }),
      });

      if (!response.ok) {
        throw new Error(`Predict request failed (${response.status})`);
      }

      const data = (await response.json()) as PredictResponse;
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to call API");
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main>
      <h1>Patient Condition Classifier</h1>
      <p className="subtitle">AI-powered drug review analysis and condition prediction with explainability</p>

      <section className="grid">
        <div className="card">
          <label className="label">Load an example review (optional)</label>
          <select value={selectedExample} onChange={(e) => onExampleChange(e.target.value)}>
            {Object.keys(EXAMPLES).map((example) => (
              <option key={example} value={example}>
                {example}
              </option>
            ))}
          </select>

          <label className="label" style={{ marginTop: "0.8rem" }}>Enter patient review / symptom description</label>
          <textarea
            value={reviewText}
            placeholder="e.g. I have constant headaches, feel dizzy and my blood pressure reading was 160/100"
            onChange={(e) => setReviewText(e.target.value)}
          />

          <section className="models">
            <h3>Choose Model</h3>
            <p className="muted">Click any model card. Highest accuracy is green and lowest is red.</p>
            <div className="model-grid">
              {MODELS.map((model) => {
                const cardState = [
                  "model-card",
                  selectedModel.key === model.key ? "selected" : "",
                  model.accuracy === bestAccuracy ? "best" : "",
                  model.accuracy === lowestAccuracy ? "worst" : "",
                ]
                  .filter(Boolean)
                  .join(" ");

                return (
                  <button key={model.key} className={cardState} onClick={() => setSelectedModel(model)}>
                    <div className="model-name">{model.name}</div>
                    <div className="model-meta">
                      Accuracy: <strong>{model.accuracy.toFixed(2)}</strong>
                      <br />
                      F1 score: <strong>{model.f1.toFixed(2)}</strong>
                      <br />
                      Speed: <strong>{model.speed}</strong>
                    </div>
                    {model.accuracy === bestAccuracy && <span className="badge best">Top Accuracy</span>}
                    {model.accuracy === lowestAccuracy && <span className="badge worst">Lowest Accuracy</span>}
                  </button>
                );
              })}
            </div>
          </section>

          <button className="action" disabled={!reviewText.trim() || loading} onClick={predict}>
            {loading ? "Analysing review..." : "Predict Condition & Get Recommendations"}
          </button>

          {error && <p className="error">{error}</p>}
        </div>

        <aside className="card">
          <h3 className="section-title">Analysis Settings</h3>
          <div className="setting-row">
            <div>
              <label className="label">Number of drug recommendations (1-5)</label>
              <input
                type="number"
                min={1}
                max={5}
                value={topNDrugs}
                onChange={(e) => setTopNDrugs(Math.min(5, Math.max(1, Number(e.target.value) || 1)))}
              />
            </div>

            <label className="toggle-row">
              <span>Show Explainability</span>
              <input
                type="checkbox"
                checked={showExplainability}
                onChange={(e) => setShowExplainability(e.target.checked)}
              />
            </label>

            <label className="toggle-row">
              <span>Show Confidence Chart</span>
              <input
                type="checkbox"
                checked={showConfidence}
                onChange={(e) => setShowConfidence(e.target.checked)}
              />
            </label>
          </div>

          <h3 className="section-title" style={{ marginTop: "1rem" }}>Model info</h3>
          <div className="metrics">
            <div className="metric">
              <div className="k">Accuracy</div>
              <div className="v">~{selectedModel.accuracy.toFixed(2)}</div>
            </div>
            <div className="metric">
              <div className="k">F1 Score</div>
              <div className="v">~{selectedModel.f1.toFixed(2)}</div>
            </div>
            <div className="metric">
              <div className="k">Inference</div>
              <div className="v">{selectedModel.speed}</div>
            </div>
          </div>
        </aside>
      </section>

      {result && (
        <>
          <section className="result">
            <h3 className="result-title">Predicted Condition</h3>
            <h2 style={{ margin: "0.2rem 0 0" }}>{result.predicted_condition}</h2>
            <div className="chips">
              <span className="chip">Confidence: {(result.confidence * 100).toFixed(1)}%</span>
              <span className="chip">Model: {result.model.name}</span>
            </div>
          </section>

          <section className="two">
            <div className="card">
              <h3 className="section-title">Recommended Drugs</h3>
              {result.drug_recommendations.map((drug, index) => (
                <div key={`${drug.name}-${index}`} className="list-card">
                  <strong>
                    {index + 1}. {drug.name}
                  </strong>
                  <div className="muted">
                    Avg rating: <strong>{drug.avg_rating}/10</strong> | Based on <em>{drug.reviews}</em> reviews
                  </div>
                </div>
              ))}
            </div>

            <div className="card">
              {showConfidence && (
                <>
                  <h3 className="section-title">Confidence per Class</h3>
                  {result.confidence_by_class.map((item) => (
                    <div key={item.label} className="list-card">
                      <strong>{item.label}</strong>
                      <div className="muted">Probability: {(item.probability * 100).toFixed(1)}%</div>
                    </div>
                  ))}
                </>
              )}

              {showExplainability && (
                <>
                  <h3 className="section-title" style={{ marginTop: "0.8rem" }}>Explainability - Word Impact</h3>
                  {result.explainability.slice(0, 8).map((row) => (
                    <div key={`${row.word}-${row.score}`} className="list-card">
                      <strong>{row.word}</strong>
                      <div className="muted">Impact score: {row.score.toFixed(4)}</div>
                    </div>
                  ))}
                </>
              )}
            </div>
          </section>

          <section className="warn">{result.disclaimer}</section>
        </>
      )}
    </main>
  );
}
