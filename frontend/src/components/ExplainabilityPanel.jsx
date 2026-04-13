import { motion } from "framer-motion";

const MODEL_BAR_THEME = {
  tfidf_lr: "from-sky-500 via-cyan-400 to-sky-300",
  bilstm: "from-teal-500 via-emerald-400 to-teal-300",
  bert: "from-indigo-500 via-violet-400 to-indigo-300",
  biobert: "from-emerald-500 via-lime-400 to-emerald-300",
  clinicalbert: "from-cyan-500 via-blue-400 to-cyan-300",
};

export function ExplainabilityPanel({ contributions, model }) {
  const gradient = MODEL_BAR_THEME[model?.key] || MODEL_BAR_THEME.tfidf_lr;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10, height: 0 }}
      animate={{ opacity: 1, y: 0, height: "auto" }}
      exit={{ opacity: 0, y: -8, height: 0 }}
      className="overflow-hidden rounded-2xl border border-slate-200 bg-white p-4"
    >
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs uppercase tracking-[0.12em] text-slate-600">Why this result?</p>
        <p className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.1em] text-slate-600">
          {model?.name || "Model"} lens
        </p>
      </div>
      <div className="mt-3 space-y-3">
        {contributions.map((item, index) => (
          <motion.div key={item.label} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * 0.06 }}>
            <div className="mb-1 flex items-center justify-between text-sm text-slate-700">
              <span className="capitalize">{item.label}</span>
              <span>{Math.round(item.impact * 100)}%</span>
            </div>
            <div className="relative h-2 overflow-hidden rounded-full bg-slate-200">
              <motion.div
                className={`h-2 rounded-full bg-gradient-to-r ${gradient}`}
                initial={{ width: 0 }}
                animate={{ width: `${Math.round(item.impact * 100)}%` }}
                transition={{ duration: 0.45, delay: index * 0.05 }}
              />
              <motion.div
                className="absolute inset-y-0 w-10 bg-gradient-to-r from-transparent via-white/60 to-transparent"
                initial={{ x: -48, opacity: 0 }}
                animate={{ x: 220, opacity: [0, 0.8, 0] }}
                transition={{ duration: 1.25, delay: 0.25 + index * 0.08 }}
              />
            </div>
          </motion.div>
        ))}
      </div>
    </motion.div>
  );
}
