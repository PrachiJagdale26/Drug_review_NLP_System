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

export function computeContributions(text, prediction) {
  const normalized = text.toLowerCase();
  const grouped = {
    Depression: ["depress", "sad", "anxious", "mood", "sleep"],
    "High Blood Pressure": ["blood pressure", "hypertension", "dizzy", "headache", "heart"],
    "Diabetes, Type 2": ["diabetes", "blood sugar", "glucose", "insulin", "thirst"],
  };

  const keys = grouped[prediction] || [];
  const matches = keys
    .filter((term) => normalized.includes(term))
    .map((term) => {
      const density = Math.min(0.95, 0.35 + normalized.split(term).length * 0.12);
      return { label: term, impact: density };
    });

  if (!matches.length) {
    return [
      { label: "general symptom pattern", impact: 0.53 },
      { label: "contextual expression", impact: 0.44 },
    ];
  }

  return matches;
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
