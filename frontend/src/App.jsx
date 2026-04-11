import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AiInput } from "./components/AiInput";
import { ThinkingSequence } from "./components/ThinkingSequence";
import { ExplainabilityPanel } from "./components/ExplainabilityPanel";
import { SAMPLE_INPUT } from "./lib/constants";
import { computeContributions, extractDetectedTerms, severityBand, wait } from "./lib/utils";

export function App() {
  const [input, setInput] = useState("");
  const [status, setStatus] = useState("Model idle");
  const [result, setResult] = useState(null);
  const [drugs, setDrugs] = useState([]);
  const [expanded, setExpanded] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [stage, setStage] = useState("text-breakdown");

  const tokens = useMemo(
    () => input.split(/\s+/).filter(Boolean).map((token) => token.replace(/[^a-zA-Z]/g, "").toLowerCase()),
    [input]
  );

  const contributions = useMemo(() => {
    if (!result) {
      return [];
    }
    return computeContributions(input, result.prediction);
  }, [input, result]);

  async function runPrediction() {
    if (input.trim().length < 10 || thinking) {
      setStatus("Enter at least 10 characters before running prediction.");
      return;
    }

    setThinking(true);
    setExpanded(false);
    setStatus("AI is analyzing symptom language...");
    setResult(null);
    setDrugs([]);

    try {
      const timeline = async () => {
        setStage("text-breakdown");
        await wait(550);
        setStage("neural-processing");
        await wait(500);
        setStage("confidence-formation");
        await wait(550);
      };

      const request = fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review_text: input }),
      });

      const [response] = await Promise.all([request, timeline()]);

      if (!response.ok) {
        throw new Error("Prediction request failed");
      }

      const data = await response.json();
      setResult(data);
      setDrugs(data.recommendations || []);
      setStatus("Prediction ready. Tap the result panel for explainability.");
    } catch (_error) {
      setStatus("Could not reach API. Start the backend and try again.");
    } finally {
      setThinking(false);
    }
  }

  function reset() {
    setInput("");
    setResult(null);
    setDrugs([]);
    setExpanded(false);
    setStatus("Model idle");
  }

  const severity = severityBand(result?.confidence || 0);

  return (
    <main className="min-h-screen ai-theme text-slate-800">
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8 lg:px-8 lg:py-10">
        <motion.header
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="surface-panel p-6 sm:p-7"
        >
          <p className="text-xs uppercase tracking-[0.18em] text-sky-700">Clinical NLP Assistant</p>
          <h1 className="mt-2 font-display text-xl text-slate-900 sm:text-2xl">Patient Condition Classifier</h1>
          <p className="mt-3 max-w-3xl text-sm text-slate-600 sm:text-base">
            Enter patient symptoms or review text to get a model prediction, confidence reasoning, and educational medication references.
          </p>
        </motion.header>

        <div className="mt-5 grid gap-5 lg:grid-cols-[1.2fr_0.8fr]">
          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.08 }}
            className="surface-panel p-5 sm:p-6"
          >
            <div className="mb-3 flex items-center justify-between">
              <p className="text-sm font-semibold uppercase tracking-[0.12em] text-slate-700">Patient Input</p>
              <p className="text-xs text-slate-500">Ctrl+Enter to run</p>
            </div>

            <AiInput value={input} onChange={setInput} onSubmit={runPrediction} disabled={thinking} />

            <div className="mt-4 flex flex-wrap gap-2.5">
              <button onClick={runPrediction} className="action-btn" disabled={thinking}>
                {thinking ? "Processing..." : "Run Prediction"}
              </button>
              <button onClick={() => setInput(SAMPLE_INPUT)} className="secondary-btn" disabled={thinking}>
                Use Sample
              </button>
              <button onClick={reset} className="secondary-btn" disabled={thinking}>
                Clear
              </button>
            </div>
            <p className="mt-3 text-sm text-slate-600">{status}</p>
          </motion.section>

          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.16 }}
            className="space-y-4"
          >
            <AnimatePresence mode="wait">
              {thinking ? (
                <motion.div key="thinking" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <ThinkingSequence stage={stage} tokens={tokens} confidence={result?.confidence || 0.78} />
                </motion.div>
              ) : (
                <motion.div key="result" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  {!result ? (
                    <div className="surface-panel flex h-[286px] items-center justify-center rounded-3xl text-center text-sm text-slate-500">
                      Run prediction to reveal AI inference.
                    </div>
                  ) : (
                    <ResultReveal
                      result={result}
                      severity={severity}
                      expanded={expanded}
                      onToggleExpanded={() => setExpanded((prev) => !prev)}
                      contributions={contributions}
                    />
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </motion.section>
        </div>

        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.24 }}
          className="surface-panel mt-5 p-5 sm:p-6"
        >
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <h2 className="font-display text-xl text-slate-900 sm:text-2xl">Drug Reference</h2>
              <p className="mt-1 text-sm text-slate-600">Educational suggestions only. Always validate with licensed clinicians.</p>
            </div>
            <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Structured table view</p>
          </div>

          {drugs.length > 0 && <RecommendationsTable drugs={drugs} />}

          {!drugs.length && <p className="mt-4 text-sm text-slate-500">Recommendations appear after a successful prediction.</p>}
        </motion.section>
      </div>
    </main>
  );
}

function ResultReveal({ result, severity, expanded, onToggleExpanded, contributions }) {
  const panelTone =
    severity === "high"
      ? "border-rose-200 bg-rose-50"
      : severity === "medium"
        ? "border-amber-200 bg-amber-50"
        : "border-sky-200 bg-sky-50";

  const matched = extractDetectedTerms(result.cleaned_text || "");

  return (
    <div className="space-y-4">
      <motion.button
        type="button"
        onClick={onToggleExpanded}
        initial={{ opacity: 0, scale: 0.96, filter: "blur(6px)" }}
        animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
        transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
        className={`relative w-full overflow-hidden rounded-3xl border ${panelTone} p-5 text-left shadow-soft`}
      >
        <div className="medical-mark absolute inset-0 opacity-50" />
        <div className="relative z-[1] flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Predicted condition</p>
            <h3 className="mt-1 text-lg font-semibold text-slate-900">{result.prediction}</h3>
            <p className="mt-1 text-xs text-slate-600">Model: {result.model}</p>
          </div>
          <p className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700">
            Confidence {(result.confidence * 100).toFixed(1)}%
          </p>
        </div>

        <div className="relative z-[1] mt-4 space-y-4">
          <PredictionTrends result={result} />
          <div>
            <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Matched symptom cues</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {matched.map((term) => (
                <span
                  key={term}
                  className="rounded-full border border-sky-200 bg-sky-100 px-3 py-1 text-xs text-slate-700"
                >
                  {term}
                </span>
              ))}
              {!matched.length && <span className="text-xs text-slate-500">No direct keyword match, prediction used broader context.</span>}
            </div>
          </div>
        </div>
      </motion.button>

      <AnimatePresence>{expanded && <ExplainabilityPanel contributions={contributions} />}</AnimatePresence>
    </div>
  );
}

function PredictionTrends({ result }) {
  const classes = [...(result.class_probabilities || [])].sort((a, b) => b.probability - a.probability);
  const trendPoints = buildConfidenceTrend(result.confidence || 0);
  const path = trendPoints
    .map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(1)},${point.y.toFixed(1)}`)
    .join(" ");

  return (
    <div className="grid gap-3 md:grid-cols-2">
      <div className="rounded-2xl border border-slate-200 bg-white p-3">
        <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Class probability trend</p>
        <div className="mt-2 space-y-2">
          {classes.map((entry) => {
            const width = Math.max(5, entry.probability * 100);
            return (
              <div key={entry.condition}>
                <div className="mb-1 flex items-center justify-between text-xs text-slate-600">
                  <span>{entry.condition}</span>
                  <span>{(entry.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 rounded-full bg-slate-200">
                  <motion.div
                    className="h-2 rounded-full bg-sky-500"
                    initial={{ width: 0 }}
                    animate={{ width: `${width}%` }}
                    transition={{ duration: 0.35 }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-3">
        <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Confidence progression</p>
        <svg viewBox="0 0 220 120" className="mt-3 h-[120px] w-full">
          <rect x="0" y="0" width="220" height="120" fill="#f8fafc" rx="10" />
          <path d={path} fill="none" stroke="#0284c7" strokeWidth="3" strokeLinecap="round" />
          {trendPoints.map((point, index) => (
            <circle key={index} cx={point.x} cy={point.y} r="3" fill="#0284c7" />
          ))}
        </svg>
      </div>
    </div>
  );
}

function buildConfidenceTrend(confidence) {
  const finalPct = Math.max(0.05, Math.min(0.99, confidence));
  const series = [0.18, 0.29, 0.43, finalPct * 0.86, finalPct];
  return series.map((value, index) => ({
    x: 24 + index * 44,
    y: 102 - value * 80,
  }));
}

function RecommendationsTable({ drugs }) {
  return (
    <div className="mt-4 overflow-hidden rounded-2xl border border-slate-200 bg-white">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[680px] text-left text-sm">
          <thead className="bg-slate-50 text-slate-600">
            <tr>
              <th className="px-4 py-3 font-semibold">Drug</th>
              <th className="px-4 py-3 font-semibold">Avg Rating</th>
              <th className="px-4 py-3 font-semibold">Reviews</th>
              <th className="px-4 py-3 font-semibold">Rating Band</th>
            </tr>
          </thead>
          <tbody>
            {drugs.map((drug, index) => {
              const width = Math.min(100, drug.avg_rating * 10);
              return (
                <motion.tr
                  key={drug.name}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.06 * index }}
                  className="border-t border-slate-100"
                >
                  <td className="px-4 py-3 font-medium text-slate-800">{drug.name}</td>
                  <td className="px-4 py-3 text-slate-700">{drug.avg_rating.toFixed(1)} / 10</td>
                  <td className="px-4 py-3 text-slate-600">{drug.reviews.toLocaleString()}</td>
                  <td className="px-4 py-3">
                    <div className="h-2.5 w-40 rounded-full bg-slate-200">
                      <motion.div
                        className="h-2.5 rounded-full bg-sky-500"
                        initial={{ width: 0 }}
                        animate={{ width: `${width}%` }}
                        transition={{ duration: 0.35 }}
                      />
                    </div>
                  </td>
                </motion.tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
