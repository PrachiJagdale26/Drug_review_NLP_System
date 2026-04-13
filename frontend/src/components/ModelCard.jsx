import { motion } from "framer-motion";

const MODEL_THEMES = {
  tfidf_lr: {
    family: "Classical",
    glow: "bg-[radial-gradient(circle_at_top_right,rgba(14,165,233,0.18),transparent_42%)]",
    selectedTone: "border-sky-300 bg-sky-50 text-slate-900 shadow-soft",
    idleTone: "border-sky-100 bg-white text-slate-800 hover:border-sky-300 hover:shadow-soft",
    badge: "border-sky-300 bg-white text-sky-700",
    metric: "border-sky-200 bg-sky-50/60",
  },
  bilstm: {
    family: "Sequence",
    glow: "bg-[radial-gradient(circle_at_top_right,rgba(13,148,136,0.2),transparent_44%)]",
    selectedTone: "border-teal-300 bg-teal-50 text-slate-900 shadow-soft",
    idleTone: "border-teal-100 bg-white text-slate-800 hover:border-teal-300 hover:shadow-soft",
    badge: "border-teal-300 bg-white text-teal-700",
    metric: "border-teal-200 bg-teal-50/60",
  },
  bert: {
    family: "Transformer",
    glow: "bg-[radial-gradient(circle_at_top_right,rgba(99,102,241,0.2),transparent_44%)]",
    selectedTone: "border-indigo-300 bg-indigo-50 text-slate-900 shadow-soft",
    idleTone: "border-indigo-100 bg-white text-slate-800 hover:border-indigo-300 hover:shadow-soft",
    badge: "border-indigo-300 bg-white text-indigo-700",
    metric: "border-indigo-200 bg-indigo-50/60",
  },
  biobert: {
    family: "Biomedical",
    glow: "bg-[radial-gradient(circle_at_top_right,rgba(16,185,129,0.2),transparent_44%)]",
    selectedTone: "border-emerald-300 bg-emerald-50 text-slate-900 shadow-soft",
    idleTone: "border-emerald-100 bg-white text-slate-800 hover:border-emerald-300 hover:shadow-soft",
    badge: "border-emerald-300 bg-white text-emerald-700",
    metric: "border-emerald-200 bg-emerald-50/60",
  },
  clinicalbert: {
    family: "Clinical",
    glow: "bg-[radial-gradient(circle_at_top_right,rgba(6,182,212,0.2),transparent_44%)]",
    selectedTone: "border-cyan-300 bg-cyan-50 text-slate-900 shadow-soft",
    idleTone: "border-cyan-100 bg-white text-slate-800 hover:border-cyan-300 hover:shadow-soft",
    badge: "border-cyan-300 bg-white text-cyan-700",
    metric: "border-cyan-200 bg-cyan-50/60",
  },
};

export function ModelCard({ model, selected, onSelect, disabled, delay = 0 }) {
  const theme = MODEL_THEMES[model.key] || MODEL_THEMES.tfidf_lr;

  const tone = disabled
    ? "border-slate-200 bg-slate-50 text-slate-400"
    : selected
      ? theme.selectedTone
      : theme.idleTone;

  const statusLabel = disabled ? "Unavailable" : selected ? "Selected" : "Ready";

  return (
    <motion.button
      type="button"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay }}
      onClick={disabled ? undefined : onSelect}
      disabled={disabled}
      className={`group relative w-full overflow-hidden rounded-3xl border p-4 text-left transition ${tone}`}
    >
      <div className={`absolute inset-0 ${theme.glow}`} />
      <div className="relative z-[1] flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <p className="text-[11px] uppercase tracking-[0.18em] text-slate-500">Model Card</p>
            <span className="rounded-full border border-slate-200 bg-white/90 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-slate-600">
              {theme.family}
            </span>
          </div>
          <h3 className="mt-1 text-base font-semibold leading-tight">{model.name}</h3>
        </div>
        <span className={`rounded-full border px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.14em] ${selected ? theme.badge : disabled ? "border-slate-200 bg-white text-slate-400" : "border-slate-200 bg-slate-50 text-slate-600"}`}>
          {statusLabel}
        </span>
      </div>

      <p className="relative z-[1] mt-3 text-sm leading-6 text-slate-600">{model.description}</p>

      <div className="relative z-[1] mt-4 grid grid-cols-3 gap-2 text-xs">
        <Metric label="Accuracy" value={`${(model.accuracy * 100).toFixed(0)}%`} tone={theme.metric} />
        <Metric label="F1" value={model.f1.toFixed(2)} tone={theme.metric} />
        <Metric label="Speed" value={model.speed} tone={theme.metric} />
      </div>

      {disabled && model.reason && (
        <p className="relative z-[1] mt-3 text-[11px] leading-5 text-slate-400">{model.reason}</p>
      )}
    </motion.button>
  );
}

function Metric({ label, value, tone }) {
  return (
    <div className={`rounded-2xl border px-2 py-2 ${tone || "border-slate-200 bg-white/75"}`}>
      <p className="text-[10px] uppercase tracking-[0.12em] text-slate-500">{label}</p>
      <p className="mt-1 text-sm font-semibold text-slate-800">{value}</p>
    </div>
  );
}