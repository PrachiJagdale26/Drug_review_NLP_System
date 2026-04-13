import { MEDICAL_TERMS } from "./constants";

function escapeHtml(input) {
  return input
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function extractDetectedTerms(text) {
  const lower = text.toLowerCase();
  return MEDICAL_TERMS.filter((term) => lower.includes(term));
}

export function toHighlightedHtml(text, terms) {
  if (!text) {
    return "";
  }

  let html = escapeHtml(text).replace(/\n/g, "<br/>");
  const sorted = [...terms].sort((a, b) => b.length - a.length);

  for (const term of sorted) {
    const escapedTerm = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const rx = new RegExp(`(${escapedTerm})`, "gi");
    html = html.replace(rx, '<span class="term-chip">$1</span>');
  }

  return html;
}

export function computeContributions(text, prediction, modelKey = "tfidf_lr", classProbabilities = []) {
  const normalized = text.toLowerCase();
  const grouped = {
    Depression: ["depress", "sad", "anxious", "mood", "sleep"],
    "High Blood Pressure": ["blood pressure", "hypertension", "dizzy", "headache", "heart"],
    "Diabetes, Type 2": ["diabetes", "blood sugar", "glucose", "insulin", "thirst"],
  };

  const modelLens = {
    tfidf_lr: { label: "keyword weighting", bias: 0.08 },
    bilstm: { label: "sequence memory", bias: 0.11 },
    bert: { label: "bidirectional context", bias: 0.13 },
    biobert: { label: "biomedical context", bias: 0.15 },
    clinicalbert: { label: "clinical phrasing", bias: 0.14 },
  };

  const keys = grouped[prediction] || [];
  const lens = modelLens[modelKey] || modelLens.tfidf_lr;
  const ranked = [...classProbabilities].sort((a, b) => b.probability - a.probability);
  const top = ranked[0]?.probability || 0;
  const runnerUp = ranked[1]?.probability || 0;
  const decisionMargin = Math.max(0.06, Math.min(0.95, top - runnerUp));

  const matches = keys
    .filter((term) => normalized.includes(term))
    .map((term) => {
      const frequency = normalized.split(term).length - 1;
      const density = Math.min(0.95, 0.3 + frequency * 0.16 + lens.bias);
      return { label: term, impact: density };
    });

  const metaSignals = [
    {
      label: lens.label,
      impact: Math.min(0.95, 0.42 + lens.bias + decisionMargin * 0.35),
    },
    {
      label: "decision margin",
      impact: Math.min(0.95, 0.35 + decisionMargin * 0.65),
    },
  ];

  const blended = [...matches, ...metaSignals]
    .sort((a, b) => b.impact - a.impact)
    .slice(0, 5);

  if (!matches.length) {
    return [
      { label: lens.label, impact: Math.min(0.82, 0.48 + lens.bias) },
      { label: "general symptom pattern", impact: 0.53 },
      { label: "decision margin", impact: Math.min(0.8, 0.36 + decisionMargin * 0.6) },
    ];
  }

  return blended;
}

export function severityBand(confidence) {
  if (confidence >= 0.75) {
    return "high";
  }
  if (confidence >= 0.5) {
    return "medium";
  }
  return "low";
}

export function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
