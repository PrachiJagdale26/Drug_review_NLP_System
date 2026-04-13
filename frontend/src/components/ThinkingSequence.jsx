import { motion } from "framer-motion";

const STAGE_LABELS = {
  "text-breakdown": "Text Breakdown",
  "neural-processing": "Neural Processing",
  "confidence-formation": "Confidence Formation",
};

const MODEL_PROFILES = {
  tfidf_lr: {
    accent: "sky",
    engine: "Sparse lexical scan",
    focus: "Keyword weight map",
  },
  bilstm: {
    accent: "teal",
    engine: "Sequential memory pass",
    focus: "Context windows",
  },
  bert: {
    accent: "indigo",
    engine: "Transformer attention",
    focus: "Bidirectional context",
  },
  biobert: {
    accent: "emerald",
    engine: "Biomedical attention",
    focus: "Clinical entities",
  },
  clinicalbert: {
    accent: "cyan",
    engine: "Clinical note encoder",
    focus: "Symptom timelines",
  },
};

function StageBreakdown({ tokens, modelKey }) {
  const displayTokens = [...new Set(tokens)].slice(0, 12);
  const profile = MODEL_PROFILES[modelKey] || MODEL_PROFILES.tfidf_lr;

  return (
    <div className="relative h-56 overflow-hidden rounded-2xl border border-sky-200 bg-white p-4">
      <div className="absolute left-1/2 top-1/2 h-24 w-24 -translate-x-1/2 -translate-y-1/2 rounded-full bg-sky-200/70 blur-xl" />
      {displayTokens.map((token, index) => {
        const angle = (index / Math.max(displayTokens.length, 1)) * Math.PI * 2;
        const radius = 130;
        const x = Math.cos(angle) * radius;
        const y = Math.sin(angle) * 66;
        const important = token.length > 6 || (profile.focus.includes("Keyword") && token.length > 4);

        return (
          <motion.span
            key={`${token}-${index}`}
            initial={{ x, y, opacity: 0, scale: 0.8 }}
            animate={{ x: 0, y: 0, opacity: 1, scale: important ? 1.1 : 0.95 }}
            transition={{ duration: 0.55, ease: "easeInOut", delay: index * 0.035 }}
            className={`absolute left-1/2 top-1/2 rounded-full px-2 py-1 text-xs ${important ? "bg-sky-100 text-sky-700" : "bg-slate-100 text-slate-600"}`}
          >
            {token || "term"}
          </motion.span>
        );
      })}
      {!displayTokens.length && (
        <p className="absolute inset-x-0 bottom-3 text-center text-xs text-slate-500">Type clinical details to build token map.</p>
      )}
    </div>
  );
}

function StageNeural({ model }) {
  const lanes = buildLaneSignals(model);

  return (
    <div className="h-56 rounded-2xl border border-sky-200 bg-white p-4">
      <div className="mb-3 flex items-center justify-between">
        <p className="text-xs uppercase tracking-[0.12em] text-slate-500">Inference lanes</p>
        <p className="text-xs text-slate-500">{model?.speed || "Unknown"} runtime</p>
      </div>
      <div className="space-y-2.5">
        {lanes.map((lane, index) => (
          <div key={lane.label}>
            <div className="mb-1 flex items-center justify-between text-xs text-slate-600">
              <span>{lane.label}</span>
              <span>{lane.score}%</span>
            </div>
            <div className="h-2.5 rounded-full bg-slate-200">
              <motion.div
                className="h-2.5 rounded-full bg-sky-500"
                initial={{ width: 0 }}
                animate={{ width: `${lane.score}%` }}
                transition={{ duration: 0.45, delay: index * 0.08 }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function StageConfidence({ confidence, model }) {
  const normalized = Math.max(0, Math.min(100, confidence * 100));
  const factorCards = buildFactorCards(normalized, model);

  return (
    <div className="grid h-56 grid-cols-[0.95fr_1.05fr] gap-3 rounded-2xl border border-sky-200 bg-white p-3">
      <div className="flex items-center justify-center">
        <div className="relative">
          <svg viewBox="0 0 140 140" className="h-36 w-36 -rotate-90">
            <circle cx="70" cy="70" r="58" className="fill-none stroke-slate-200" strokeWidth="10" />
            <motion.circle
              cx="70"
              cy="70"
              r="58"
              className="fill-none stroke-sky-500"
              strokeWidth="10"
              strokeLinecap="round"
              initial={{ pathLength: 0 }}
              animate={{ pathLength: normalized / 100 }}
              transition={{ duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
            />
          </svg>
          <motion.div
            className="absolute inset-0 flex items-center justify-center text-2xl font-semibold text-slate-700"
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.2 }}
          >
            {normalized.toFixed(1)}%
          </motion.div>
        </div>
      </div>

      <div className="space-y-2">
        {factorCards.map((factor, index) => (
          <motion.div
            key={factor.label}
            initial={{ opacity: 0, x: 10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.1 + index * 0.07 }}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2"
          >
            <p className="text-[11px] uppercase tracking-[0.12em] text-slate-500">{factor.label}</p>
            <div className="mt-1 flex items-center justify-between text-sm font-semibold text-slate-700">
              <span>{factor.note}</span>
              <span>{factor.value}%</span>
            </div>
          </motion.div>
        ))}
      </div>
    </div>
  );
}

export function ThinkingSequence({ stage, tokens, confidence, model }) {
  const profile = MODEL_PROFILES[model?.key] || MODEL_PROFILES.tfidf_lr;
  const stageLabel = STAGE_LABELS[stage] || stage;

  return (
    <motion.section
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="surface-panel space-y-3 rounded-3xl p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-2 text-xs uppercase tracking-[0.12em] text-slate-600">
        <div>
          <p>AI Thinking Mode</p>
          <p className="mt-1 text-[10px] text-slate-500 normal-case">{profile.engine}</p>
        </div>
        <div className="text-right">
          <p>{stageLabel}</p>
          <p className="mt-1 text-[10px] text-slate-500 normal-case">{model?.name || "Selected model"}</p>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2 text-xs">
        <MiniStat label="Focus" value={profile.focus} />
        <MiniStat label="Acc" value={`${((model?.accuracy || 0) * 100).toFixed(0)}%`} />
        <MiniStat label="F1" value={(model?.f1 || 0).toFixed(2)} />
      </div>

      {stage === "text-breakdown" && <StageBreakdown tokens={tokens} modelKey={model?.key} />}
      {stage === "neural-processing" && <StageNeural model={model} />}
      {stage === "confidence-formation" && <StageConfidence confidence={confidence} model={model} />}
    </motion.section>
  );
}

function MiniStat({ label, value }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50 px-2 py-1.5">
      <p className="text-[10px] uppercase tracking-[0.1em] text-slate-500">{label}</p>
      <p className="mt-1 truncate text-xs font-semibold text-slate-700">{value}</p>
    </div>
  );
}

function buildLaneSignals(model) {
  const accuracy = Math.round((model?.accuracy || 0.72) * 100);
  const f1 = Math.round((model?.f1 || 0.7) * 100);

  return [
    { label: "Token weighting", score: clampPct(accuracy - 7) },
    { label: "Context mapping", score: clampPct((accuracy + f1) / 2) },
    { label: "Class separation", score: clampPct(f1 + 4) },
  ];
}

function buildFactorCards(normalized, model) {
  const calibration = clampPct(((model?.accuracy || 0.75) * 100 + normalized) / 2);
  const context = clampPct(((model?.f1 || 0.74) * 100 + normalized * 0.9) / 2);
  const certainty = clampPct(normalized * 0.96 + 2);

  return [
    { label: "Calibration", note: "Model baseline", value: calibration },
    { label: "Context Match", note: "Input alignment", value: context },
    { label: "Certainty", note: "Final confidence", value: certainty },
  ];
}

function clampPct(value) {
  return Math.max(5, Math.min(99, Math.round(value)));
}
