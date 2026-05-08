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
  const sentencePieces = normalized.split(/[.!?\n]/).map((part) => part.trim()).filter(Boolean);
  const grouped = {
    Depression: ["depress", "sad", "anxious", "mood", "sleep", "hopeless", "low energy"],
    "High Blood Pressure": ["blood pressure", "hypertension", "dizzy", "headache", "heart", "pressure", "bp"],
    "Diabetes, Type 2": ["diabetes", "blood sugar", "glucose", "insulin", "thirst", "urination", "a1c"],
  };

  const modelLens = {
    tfidf_lr: { label: "keyword weighting", bias: 0.08, sharpness: 0.9 },
    bilstm: { label: "sequence memory", bias: 0.11, sharpness: 1.02 },
    bert: { label: "bidirectional context", bias: 0.13, sharpness: 1.08 },
    biobert: { label: "biomedical context", bias: 0.15, sharpness: 1.14 },
    clinicalbert: { label: "clinical phrasing", bias: 0.14, sharpness: 1.1 },
  };

  const keys = grouped[prediction] || [];
  const lens = modelLens[modelKey] || modelLens.tfidf_lr;
  const ranked = [...classProbabilities].sort((a, b) => b.probability - a.probability);
  const top = ranked[0]?.probability || 0;
  const runnerUp = ranked[1]?.probability || 0;
  const decisionMargin = Math.max(0.06, Math.min(0.95, top - runnerUp));
  const textLengthBoost = Math.min(0.12, normalized.split(/\s+/).filter(Boolean).length * 0.004);
  const sentenceBoost = Math.min(0.08, sentencePieces.length * 0.018);
  const modelBoost = Math.min(0.1, lens.bias + decisionMargin * 0.22);

  const matches = keys
    .filter((term) => normalized.includes(term))
    .map((term) => {
      const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const occurrences = (normalized.match(new RegExp(escaped, "g")) || []).length;
      const firstIndex = normalized.indexOf(term);
      const positionBoost = firstIndex <= 0 ? 0.08 : Math.max(0, 0.06 - firstIndex / Math.max(normalized.length, 1) * 0.06);
      const specificity = Math.min(0.2, term.split(/\s+/).length * 0.05 + term.length * 0.004);
      const diversity = Math.min(0.14, sentencePieces.filter((piece) => piece.includes(term)).length * 0.05);
      const density = Math.min(
        0.97,
        (0.18 + occurrences * 0.12 + positionBoost + specificity + diversity + textLengthBoost + sentenceBoost + modelBoost) * lens.sharpness
      );
      return { label: term, impact: density };
    });

  const metaSignals = [
    {
      label: lens.label,
      impact: Math.min(0.95, 0.36 + modelBoost + textLengthBoost * 0.4 + sentenceBoost * 0.3),
    },
    {
      label: "decision margin",
      impact: Math.min(0.95, 0.28 + decisionMargin * 0.72 + textLengthBoost * 0.15),
    },
    {
      label: "signal density",
      impact: Math.min(0.9, 0.24 + Math.min(0.32, matches.length * 0.06 + sentenceBoost)),
    },
  ];

  const blended = [...matches, ...metaSignals]
    .sort((a, b) => b.impact - a.impact)
    .slice(0, 5);

  if (!matches.length) {
    return [
      { label: lens.label, impact: Math.min(0.82, 0.42 + lens.bias + textLengthBoost) },
      { label: "general symptom pattern", impact: Math.min(0.68, 0.48 + sentenceBoost) },
      { label: "decision margin", impact: Math.min(0.8, 0.34 + decisionMargin * 0.58) },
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
