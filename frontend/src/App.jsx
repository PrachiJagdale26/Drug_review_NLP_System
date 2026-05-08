import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AiInput } from "./components/AiInput";
import { ModelCard } from "./components/ModelCard";
import { ThinkingSequence } from "./components/ThinkingSequence";
import { ExplainabilityPanel } from "./components/ExplainabilityPanel";
import { DEFAULT_MODEL_KEY, MODEL_CATALOG } from "./lib/modelCatalog";
import { computeContributions, extractDetectedTerms, severityBand, wait } from "./lib/utils";

const KEYWORD_TEMPLATES = [
  {
    label: "Headache + BP",
    text: "I have had severe headache and dizziness for 3 days. My blood pressure reading was 150/95 and symptoms are worsening at night.",
  },
  {
    label: "Low Mood",
    text: "I feel persistent low mood, poor sleep, low energy, and reduced appetite for about 3 weeks. Daily work is affected.",
  },
  {
    label: "Diabetes Pattern",
    text: "For the last 2 weeks I have excessive thirst, frequent urination, fatigue, and higher glucose readings after meals.",
  },
  {
    label: "Medication Side Effect",
    text: "After starting a new medication, I developed nausea, dizziness, and headache with moderate severity for 4 days.",
  },
];

const MODEL_UI_THEMES = {
  tfidf_lr: {
    panel: "border-sky-200 bg-sky-50",
    badge: "border-sky-200 bg-white text-sky-700",
    cueChip: "border-sky-200 bg-sky-100",
    bar: "bg-sky-500",
    stroke: "#0284c7",
    dot: "#0284c7",
    deckBorder: "border-sky-200",
    deckTag: "border-sky-200 bg-sky-50 text-sky-700",
  },
  bilstm: {
    panel: "border-teal-200 bg-teal-50",
    badge: "border-teal-200 bg-white text-teal-700",
    cueChip: "border-teal-200 bg-teal-100",
    bar: "bg-teal-500",
    stroke: "#0f766e",
    dot: "#0f766e",
    deckBorder: "border-teal-200",
    deckTag: "border-teal-200 bg-teal-50 text-teal-700",
  },
  bert: {
    panel: "border-indigo-200 bg-indigo-50",
    badge: "border-indigo-200 bg-white text-indigo-700",
    cueChip: "border-indigo-200 bg-indigo-100",
    bar: "bg-indigo-500",
    stroke: "#4338ca",
    dot: "#4338ca",
    deckBorder: "border-indigo-200",
    deckTag: "border-indigo-200 bg-indigo-50 text-indigo-700",
  },
  biobert: {
    panel: "border-emerald-200 bg-emerald-50",
    badge: "border-emerald-200 bg-white text-emerald-700",
    cueChip: "border-emerald-200 bg-emerald-100",
    bar: "bg-emerald-500",
    stroke: "#047857",
    dot: "#047857",
    deckBorder: "border-emerald-200",
    deckTag: "border-emerald-200 bg-emerald-50 text-emerald-700",
  },
  clinicalbert: {
    panel: "border-cyan-200 bg-cyan-50",
    badge: "border-cyan-200 bg-white text-cyan-700",
    cueChip: "border-cyan-200 bg-cyan-100",
    bar: "bg-cyan-500",
    stroke: "#0e7490",
    dot: "#0e7490",
    deckBorder: "border-cyan-200",
    deckTag: "border-cyan-200 bg-cyan-50 text-cyan-700",
  },
};

const API_BASE = window.__MEDNLP_API_BASE__ || `${window.location.origin}`;

export function App() {
  const [input, setInput] = useState("");
  const [status, setStatus] = useState("Model idle");
  const [statusTone, setStatusTone] = useState("neutral");
  const [errorToast, setErrorToast] = useState("");
  const [result, setResult] = useState(null);
  const [expanded, setExpanded] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [stage, setStage] = useState("text-breakdown");
  const [models, setModels] = useState(MODEL_CATALOG);
  const [selectedModelKey, setSelectedModelKey] = useState(DEFAULT_MODEL_KEY);
  const [motionMode, setMotionMode] = useState("cinematic");

  useEffect(() => {
    const savedMode = window.localStorage.getItem("mednlp.motionMode");
    if (savedMode === "calm" || savedMode === "cinematic") {
      setMotionMode(savedMode);
    }
  }, []);

  useEffect(() => {
    window.localStorage.setItem("mednlp.motionMode", motionMode);
  }, [motionMode]);

  useEffect(() => {
    let cancelled = false;

    async function loadModels() {
      try {
        const response = await fetch(`${API_BASE}/api/models`);
        if (!response.ok) {
          throw new Error("Model list request failed");
        }

        const data = await response.json();
        if (cancelled) {
          return;
        }

        const serverModels = (data.models || []).map((model) => ({
          ...MODEL_CATALOG.find((entry) => entry.key === model.key),
          ...model,
        }));

        setModels(serverModels.length > 0 ? serverModels : MODEL_CATALOG);

        const readyModel = serverModels.find((model) => model.available) || serverModels[0] || MODEL_CATALOG[0];
        if (readyModel?.key) {
          setSelectedModelKey(readyModel.key);
        }
      } catch (_error) {
        if (!cancelled) {
          setModels(MODEL_CATALOG);
          setSelectedModelKey(DEFAULT_MODEL_KEY);
        }
      }
    }

    loadModels();

    return () => {
      cancelled = true;
    };
  }, []);

  const tokens = useMemo(
    () => input.split(/\s+/).filter(Boolean).map((token) => token.replace(/[^a-zA-Z]/g, "").toLowerCase()),
    [input]
  );

  const selectedModel = useMemo(
    () => models.find((model) => model.key === selectedModelKey) || models[0],
    [models, selectedModelKey]
  );

  const availableModels = useMemo(
    () => models.filter((model) => model.available),
    [models]
  );

  const previewConfidence = useMemo(
    () => estimatePreviewConfidence(selectedModel, tokens),
    [selectedModel, tokens]
  );

  const contributions = useMemo(() => {
    if (!result) {
      return [];
    }
    return computeContributions(input, result.prediction, selectedModelKey, result.class_probabilities || []);
  }, [input, result, selectedModelKey]);

  useEffect(() => {
    if (!errorToast) {
      return;
    }

    const timeoutId = setTimeout(() => {
      setErrorToast("");
    }, 5000);

    return () => clearTimeout(timeoutId);
  }, [errorToast]);

  useEffect(() => {
    if (!availableModels.length) {
      return;
    }

    if (!selectedModel || !selectedModel.available) {
      setSelectedModelKey(availableModels[0].key);
    }
  }, [availableModels, selectedModel]);

  function showError(message) {
    setStatus(message);
    setStatusTone("error");
    setErrorToast(message);
  }

  function applyKeywordTemplate(templateText) {
    setInput(templateText);
    setStatusTone("neutral");
    setStatus("Template inserted. Edit details if needed and run prediction.");
  }

  async function runPrediction() {
    if (input.trim().length < 10 || thinking) {
      showError("Enter at least 10 characters before running prediction.");
      return;
    }

    if (!selectedModel?.available) {
      showError(selectedModel?.reason || "Selected model is not available in this environment.");
      return;
    }

    setThinking(true);
    setExpanded(false);
    setStatusTone("neutral");
    setStatus(`Analyzing with ${selectedModel.name}...`);
    setResult(null);

    try {
      const timeline = async () => {
        setStage("text-breakdown");
        await wait(550);
        setStage("neural-processing");
        await wait(500);
        setStage("confidence-formation");
        await wait(550);
      };

      const request = fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review_text: input, model_key: selectedModelKey }),
      });

      const [response] = await Promise.all([request, timeline()]);

      if (!response.ok) {
        let message = "Prediction request failed.";
        try {
          const errorPayload = await response.json();
          if (typeof errorPayload?.detail === "string") {
            message = errorPayload.detail;
          } else if (errorPayload?.detail?.message) {
            const hint = errorPayload.detail.hint ? ` ${errorPayload.detail.hint}` : "";
            message = `${errorPayload.detail.message}${hint}`;
          }
        } catch (_parseError) {
          message = `Prediction request failed (HTTP ${response.status}).`;
        }
        throw new Error(message);
      }

      const data = await response.json();
      setResult(data);
      setStatusTone(data.analysis_note ? "neutral" : "success");
      setStatus(data.analysis_note || "Prediction ready. Tap the result panel for explainability.");
    } catch (error) {
      showError(error?.message || "Could not reach API. Start the backend and try again.");
    } finally {
      setThinking(false);
    }
  }

  function reset() {
    setInput("");
    setResult(null);
    setExpanded(false);
    setStatusTone("neutral");
    setErrorToast("");
    setStatus("Model idle");
  }

  const severity = severityBand(result?.confidence || 0);

  return (
    <main className="relative min-h-screen ai-theme text-slate-800">
      <MedicalBackdrop mode={motionMode} />
      <div className="relative z-10 w-full px-4 py-6 sm:px-6 sm:py-8 lg:px-10 lg:py-10 xl:px-14">
        <motion.header
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35 }}
          className="surface-panel p-6 sm:p-7"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="text-xs uppercase tracking-[0.18em] text-sky-700">Clinical NLP Assistant</p>
              <h1 className="mt-2 font-display text-xl text-slate-900 sm:text-2xl">Patient Condition Classifier</h1>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white/80 p-1">
              <div className="mb-1 px-2 text-[10px] font-semibold uppercase tracking-[0.1em] text-slate-500">Background Mode</div>
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => setMotionMode("calm")}
                  className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${motionMode === "calm" ? "bg-slate-800 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"}`}
                >
                  Calm Clinical
                </button>
                <button
                  type="button"
                  onClick={() => setMotionMode("cinematic")}
                  className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${motionMode === "cinematic" ? "bg-cyan-700 text-white" : "bg-cyan-100 text-cyan-800 hover:bg-cyan-200"}`}
                >
                  Cinematic Live
                </button>
              </div>
            </div>
          </div>

          <p className="mt-3 max-w-3xl text-sm text-slate-600 sm:text-base">
            Enter patient symptoms or review text to get a trained-model prediction and confidence reasoning.
          </p>
        </motion.header>

        <motion.section
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.08 }}
          className="surface-panel mt-5 p-5 sm:p-6"
        >
          <div className="mb-3 flex items-center justify-between">
            <p className="text-sm font-semibold uppercase tracking-[0.12em] text-slate-700">Patient Input</p>
            <p className="text-xs text-slate-500">Ctrl+Enter to run</p>
          </div>

          <AiInput value={input} onChange={setInput} onSubmit={runPrediction} disabled={thinking} />

          <div className="mt-3 rounded-2xl border border-sky-200 bg-sky-50 px-3 py-2">
            <p className="text-xs font-semibold uppercase tracking-[0.12em] text-sky-700">Input Keywords</p>
            <p className="mt-1 text-xs text-slate-700">
              Include at least some of these: symptom, duration, severity, diagnosis, medication, side effect, BP/glucose reading.
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {KEYWORD_TEMPLATES.map((template) => (
                <button
                  key={template.label}
                  type="button"
                  onClick={() => applyKeywordTemplate(template.text)}
                  className="rounded-full border border-sky-300 bg-white px-3 py-1 text-xs font-semibold text-sky-700 transition hover:bg-sky-100"
                >
                  {template.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-3 rounded-2xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
            Using {selectedModel?.name || "selected model"}. {selectedModel?.available ? "Ready for prediction." : selectedModel?.reason || "Unavailable."}
          </div>

          <div className="mt-4 flex flex-wrap gap-2.5">
            <button onClick={runPrediction} className="action-btn" disabled={thinking}>
              {thinking ? "Processing..." : "Run Prediction"}
            </button>
            <button onClick={reset} className="secondary-btn" disabled={thinking}>
              Clear
            </button>
          </div>
          <p className={`mt-3 text-sm ${statusTone === "error" ? "font-medium text-rose-600" : statusTone === "success" ? "text-emerald-700" : "text-slate-600"}`}>
            {status}
          </p>
        </motion.section>

        <div className="mt-5 grid gap-5 lg:grid-cols-[0.42fr_0.58fr] xl:grid-cols-[0.38fr_0.62fr]">
          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.12 }}
            className="surface-panel p-5 sm:p-6"
          >
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="font-display text-xl text-slate-900 sm:text-2xl">Model Cards</h2>
                <p className="mt-1 text-sm text-slate-600">
                  Select one trained model. Cards are arranged vertically for quick scanning.
                </p>
              </div>
              <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Card selector</p>
            </div>

            <div className="mt-4 flex flex-col gap-3">
              {availableModels.map((model, index) => (
                <ModelCard
                  key={model.key}
                  model={model}
                  selected={model.key === selectedModelKey}
                  delay={0.03 * index}
                  onSelect={() => setSelectedModelKey(model.key)}
                />
              ))}
              {!availableModels.length && (
                <div className="rounded-2xl border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-800">
                  No trained model is currently available. Check backend artifacts and reload.
                </div>
              )}
            </div>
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
                  <ThinkingSequence
                    stage={stage}
                    tokens={tokens}
                    confidence={result?.confidence || previewConfidence}
                    model={selectedModel}
                  />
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
                      model={selectedModel}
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

      </div>

      <AnimatePresence>
        {errorToast && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 12 }}
            transition={{ duration: 0.2 }}
            className="fixed bottom-5 left-1/2 z-50 w-[96%] max-w-3xl -translate-x-1/2 rounded-2xl border-2 border-rose-500 bg-rose-50 px-6 py-5 text-base font-bold text-rose-800 shadow-[0_20px_40px_-16px_rgba(190,24,93,0.55)]"
          >
            <p className="text-lg font-extrabold uppercase tracking-[0.08em] text-rose-700">Input Error</p>
            <p className="mt-1 text-base font-semibold leading-6 text-rose-800">{errorToast}</p>
          </motion.div>
        )}
      </AnimatePresence>
    </main>
  );
}

function MedicalBackdrop({ mode }) {
  const cinematic = mode === "cinematic";
  const floatingNodes = [
    { id: "plus-a", type: "plus", left: "8%", top: "14%", delay: 0.1, duration: 7.2 },
    { id: "pill-a", type: "pill", left: "17%", top: "76%", delay: 0.3, duration: 8.3 },
    { id: "plus-b", type: "plus", left: "29%", top: "30%", delay: 0.7, duration: 9.1 },
    { id: "pill-b", type: "pill", left: "42%", top: "84%", delay: 0.6, duration: 7.7 },
    { id: "plus-c", type: "plus", left: "58%", top: "20%", delay: 1.2, duration: 8.8 },
    { id: "pill-c", type: "pill", left: "67%", top: "68%", delay: 1.1, duration: 7.5 },
    { id: "plus-d", type: "plus", left: "79%", top: "34%", delay: 0.9, duration: 8.9 },
    { id: "pill-d", type: "pill", left: "87%", top: "81%", delay: 1.4, duration: 8.2 },
  ];

  return (
    <div className={`bg-live-layer ${cinematic ? "mode-cinematic" : "mode-calm"}`} aria-hidden="true">
      <div className="bg-aurora bg-aurora-a" />
      <div className="bg-aurora bg-aurora-b" />
      <div className="bg-aurora bg-aurora-c" />

      {cinematic && <div className="scan-sweep" />}

      <motion.svg className="ecg-loop ecg-loop-a" viewBox="0 0 1200 160" preserveAspectRatio="none">
        <motion.path
          d="M0 100 L140 100 L180 66 L228 132 L278 32 L328 116 L398 100 L560 100 L608 42 L668 138 L718 76 L770 100 L1200 100"
          fill="none"
          strokeWidth="2.5"
          strokeLinecap="round"
          className="ecg-path"
          animate={{ pathLength: [0, 1], opacity: [0, 0.9, 0] }}
          transition={{ duration: cinematic ? 5.5 : 8.5, ease: "linear", repeat: Infinity, repeatDelay: cinematic ? 0.2 : 0.45 }}
        />
      </motion.svg>

      <motion.svg className="ecg-loop ecg-loop-b" viewBox="0 0 1200 160" preserveAspectRatio="none">
        <motion.path
          d="M0 86 L180 86 L225 52 L272 118 L322 24 L368 108 L462 86 L626 86 L680 40 L742 128 L802 74 L860 86 L1200 86"
          fill="none"
          strokeWidth="2"
          strokeLinecap="round"
          className="ecg-path ecg-path-soft"
          animate={{ pathLength: [0, 1], opacity: [0, 0.75, 0] }}
          transition={{ duration: cinematic ? 6.4 : 9.8, ease: "linear", repeat: Infinity, repeatDelay: cinematic ? 0.45 : 0.8, delay: 1.1 }}
        />
      </motion.svg>

      {floatingNodes.map((node) => (
        <motion.div
          key={node.id}
          className={`med-node ${node.type === "plus" ? "med-node-plus" : "med-node-pill"}`}
          style={{ left: node.left, top: node.top }}
          animate={{ y: [0, -10, 0, 10, 0], rotate: [0, 4, -4, 0], opacity: cinematic ? [0.35, 0.9, 0.45] : [0.2, 0.5, 0.25] }}
          transition={{ duration: cinematic ? node.duration : node.duration * 1.5, delay: node.delay, repeat: Infinity, ease: "easeInOut" }}
        />
      ))}
    </div>
  );
}

function ResultReveal({ result, model, severity, expanded, onToggleExpanded, contributions }) {
  const modelTheme = getModelTheme(model?.key);
  const severityTone =
    severity === "high"
      ? "border-rose-200 bg-rose-100 text-rose-700"
      : severity === "medium"
        ? "border-amber-200 bg-amber-100 text-amber-700"
        : "border-emerald-200 bg-emerald-100 text-emerald-700";

  const matched = extractDetectedTerms(result.cleaned_text || "");

  return (
    <div className="space-y-4">
      <motion.button
        type="button"
        onClick={onToggleExpanded}
        initial={{ opacity: 0, scale: 0.96, filter: "blur(6px)" }}
        animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
        transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
        className={`relative w-full overflow-hidden rounded-3xl border ${modelTheme.panel} p-5 text-left shadow-soft`}
      >
        <div className="medical-mark absolute inset-0 opacity-50" />
        <div className="relative z-[1] flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Predicted condition</p>
            <h3 className="mt-1 text-lg font-semibold text-slate-900">{result.prediction}</h3>
            <p className="mt-1 text-xs text-slate-600">Model: {result.model}</p>
          </div>
          <div className="flex flex-col items-end gap-1">
            <p className={`rounded-full border px-3 py-1 text-xs font-semibold ${modelTheme.badge}`}>
              Confidence {(result.confidence * 100).toFixed(1)}%
            </p>
            <p className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.1em] ${severityTone}`}>
              {severity} severity
            </p>
          </div>
        </div>

        <div className="relative z-[1] mt-4 space-y-4">
          <PredictionTrends result={result} modelTheme={modelTheme} />
          <div>
            <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Matched symptom cues</p>
            <div className="mt-2 flex flex-wrap gap-2">
              {matched.map((term) => (
                <span
                  key={term}
                  className={`rounded-full border px-3 py-1 text-xs text-slate-700 ${modelTheme.cueChip}`}
                >
                  {term}
                </span>
              ))}
              {!matched.length && <span className="text-xs text-slate-500">No direct keyword match, prediction used broader context.</span>}
            </div>
          </div>

          <DrugRecommendationDeck recommendations={result.recommendations || []} modelTheme={modelTheme} />
        </div>
      </motion.button>

      <AnimatePresence>{expanded && <ExplainabilityPanel contributions={contributions} model={model} />}</AnimatePresence>
    </div>
  );
}

function PredictionTrends({ result, modelTheme }) {
  const classes = [...(result.class_probabilities || [])].sort((a, b) => b.probability - a.probability);
  const trendPoints = buildConfidenceTrend(result.confidence || 0, result.model_key);
  const path = trendPoints
    .map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(1)},${point.y.toFixed(1)}`)
    .join(" ");
  const [hoveredPoint, setHoveredPoint] = useState(null);
  const bestClass = classes[0];
  const finalPoint = trendPoints[trendPoints.length - 1] || { x: 0, y: 0 };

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
                    className={`h-2 rounded-full ${modelTheme.bar}`}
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
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Confidence progression</p>
          <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-emerald-700">
            Hover dots
          </span>
        </div>
        <div className="relative mt-4 overflow-visible rounded-2xl border border-slate-200 bg-gradient-to-br from-slate-50/80 to-white p-4">
          <svg viewBox="0 0 220 120" className="h-[140px] w-full">
            <defs>
              <linearGradient id={`trend-fill-${result.model_key}`} x1="0" x2="0" y1="0" y2="1">
                <stop offset="0%" stopColor={modelTheme.stroke} stopOpacity="0.32" />
                <stop offset="100%" stopColor={modelTheme.stroke} stopOpacity="0.04" />
              </linearGradient>
            </defs>
            <rect x="0" y="0" width="220" height="120" fill="transparent" rx="10" />
            <path d={`${path} L ${finalPoint.x} 110 L 24 110 Z`} fill={`url(#trend-fill-${result.model_key})`} stroke="none" />
            <path d={path} fill="none" stroke={modelTheme.stroke} strokeWidth="3.5" strokeLinecap="round" />
            
            {trendPoints.map((point, index) => (
              <circle
                key={`hover-zone-${index}`}
                cx={point.x}
                cy={point.y}
                r="12"
                fill="transparent"
                className="cursor-pointer"
                onMouseEnter={() => {
                  const pct = Math.max(0, Math.min(100, Math.round(((110 - point.y) / 80) * 100)));
                  const label = index === trendPoints.length - 1 ? "Peak confidence" : `Stage ${index + 1}`;
                  setHoveredPoint({ ...point, pct, label, index });
                }}
                onMouseLeave={() => setHoveredPoint(null)}
              />
            ))}

            {trendPoints.map((point, index) => (
              <g
                key={index}
                tabIndex={0}
                role="button"
                aria-label={`Confidence stage ${index + 1}`}
              >
                <motion.circle 
                  cx={point.x} 
                  cy={point.y} 
                  r="5.5"
                  fill={modelTheme.dot}
                  className="transition-all"
                  animate={hoveredPoint?.index === index ? { r: 6.8, filter: `drop-shadow(0 0 10px ${modelTheme.stroke})` } : { r: 5.5 }}
                />
                <circle cx={point.x} cy={point.y} r="3" fill="white" opacity="0.65" />
              </g>
            ))}
          </svg>

          <div className="pointer-events-none absolute inset-0 flex items-start justify-between gap-3 px-4 py-3">
            <motion.div
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2 }}
              className="rounded-2xl border border-emerald-200/80 bg-gradient-to-br from-white to-emerald-50/40 px-3 py-2.5 shadow-[0_12px_28px_-12px_rgba(4,120,87,0.35)] backdrop-blur-md"
            >
              <p className="text-[10px] uppercase tracking-[0.12em] text-slate-500 font-medium">Peak signal</p>
              <p className="mt-1 text-base font-bold text-emerald-700">{bestClass ? `${Math.round(bestClass.probability * 100)}%` : "—"}</p>
              <p className="text-[11px] text-emerald-600 font-medium mt-0.5 truncate">{bestClass?.condition || "No match"}</p>
            </motion.div>

            {hoveredPoint && (
              <motion.div
                initial={{ opacity: 0, x: 12, y: -8 }}
                animate={{ opacity: 1, x: 0, y: 0 }}
                exit={{ opacity: 0, x: 12, y: -8 }}
                transition={{ duration: 0.25, ease: "easeOut" }}
                className="rounded-2xl border border-slate-400/60 bg-gradient-to-br from-slate-800 to-slate-900 px-4 py-3 text-white shadow-[0_20px_50px_-16px_rgba(15,23,42,0.8)] backdrop-blur-lg"
              >
                <p className="text-[10px] uppercase tracking-[0.14em] text-slate-300 font-medium">{hoveredPoint.label}</p>
                <p className="mt-2 text-xl font-bold text-white">{hoveredPoint.pct}%</p>
                <p className="text-[11px] text-slate-400 mt-1">confidence</p>
              </motion.div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function DrugRecommendationDeck({ recommendations, modelTheme }) {
  const tones = [
    "from-emerald-50 to-teal-50 border-emerald-200",
    "from-cyan-50 to-sky-50 border-cyan-200",
    "from-amber-50 to-orange-50 border-amber-200",
    "from-violet-50 to-fuchsia-50 border-violet-200",
  ];

  return (
    <div className={`rounded-2xl border bg-white p-3 ${modelTheme.deckBorder}`}>
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs uppercase tracking-[0.14em] text-slate-600">Drug Recommendation Deck</p>
        <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.12em] ${modelTheme.deckTag}`}>
          Data-driven
        </span>
      </div>

      {!!recommendations.length && (
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {recommendations.slice(0, 4).map((drug, index) => (
            (() => {
              const drugTone = drugToneClass(drug.name);
              return (
            <motion.div
              key={drug.name}
              initial={{ opacity: 0, y: 10, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ delay: 0.06 * index, duration: 0.22 }}
              className={`relative overflow-hidden rounded-2xl border bg-gradient-to-br p-3 ${tones[index % tones.length]} ${drugTone}`}
            >
              <motion.div
                className="pointer-events-none absolute inset-y-0 -left-8 w-8 bg-gradient-to-r from-transparent via-white/55 to-transparent"
                animate={{ x: [0, 240] }}
                transition={{ duration: 1.2, delay: 0.3 + index * 0.15, ease: "easeOut" }}
              />
              <div className="flex items-start justify-between gap-2">
                <p className="text-sm font-semibold text-slate-800">{drug.name}</p>
                <span className="rounded-full bg-white/80 px-2 py-0.5 text-[10px] font-bold uppercase tracking-[0.1em] text-slate-700">
                  #{index + 1}
                </span>
              </div>
              <div className="mt-2 flex items-center justify-between text-xs text-slate-700">
                <span>Rating {Number(drug.avg_rating).toFixed(2)}</span>
                <span>{Number(drug.reviews).toLocaleString()} reviews</span>
              </div>
              <div className="mt-1 text-xs text-slate-700">Relevance {(Number(drug.input_match || 0) * 100).toFixed(0)}%</div>
              <div className="mt-2 h-1.5 rounded-full bg-white/70">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.min(100, Number(drug.avg_rating) * 10)}%` }}
                  transition={{ delay: 0.1 + 0.06 * index, duration: 0.3 }}
                  className="h-1.5 rounded-full bg-slate-700"
                />
              </div>
            </motion.div>
              );
            })()
          ))}
        </div>
      )}

      {!recommendations.length && (
        <p className="mt-2 text-xs text-slate-500">No matching drug recommendations found for this condition in training data.</p>
      )}
    </div>
  );
}

function buildConfidenceTrend(confidence, modelKey) {
  const finalPct = Math.max(0.05, Math.min(0.99, confidence));
  const templates = {
    tfidf_lr: [0.22, 0.34, 0.46, 0.74, 1],
    bilstm: [0.18, 0.26, 0.42, 0.68, 1],
    bert: [0.16, 0.25, 0.37, 0.79, 1],
    biobert: [0.2, 0.32, 0.51, 0.81, 1],
    clinicalbert: [0.19, 0.3, 0.49, 0.77, 1],
  };
  const base = templates[modelKey] || templates.tfidf_lr;
  const series = base.map((ratio) => Math.max(0.08, Math.min(0.99, finalPct * ratio)));
  return series.map((value, index) => ({
    x: 24 + index * 44,
    y: 102 - value * 80,
  }));
}

function estimatePreviewConfidence(model, tokens) {
  if (!model) {
    return 0.72;
  }

  const uniqueTokens = new Set(tokens).size;
  const richnessBoost = Math.min(0.08, uniqueTokens * 0.004);
  const baseline = model.accuracy * 0.8 + model.f1 * 0.2;
  return Math.max(0.45, Math.min(0.96, baseline + richnessBoost));
}

function getModelTheme(modelKey) {
  return MODEL_UI_THEMES[modelKey] || MODEL_UI_THEMES.tfidf_lr;
}

function drugToneClass(drugName) {
  const tones = [
    "shadow-[0_12px_24px_-18px_rgba(2,132,199,0.45)]",
    "shadow-[0_12px_24px_-18px_rgba(13,148,136,0.45)]",
    "shadow-[0_12px_24px_-18px_rgba(217,119,6,0.45)]",
    "shadow-[0_12px_24px_-18px_rgba(99,102,241,0.45)]",
  ];

  let hash = 0;
  for (let i = 0; i < drugName.length; i += 1) {
    hash = (hash + drugName.charCodeAt(i) * (i + 3)) % 97;
  }

  return tones[hash % tones.length];
}

