import { motion } from "framer-motion";

export function ConfidenceRing({ confidence }) {
  const percent = Math.max(0, Math.min(100, confidence * 100));

  return (
    <div className="group relative h-44 w-44">
      <svg viewBox="0 0 160 160" className="h-full w-full -rotate-90">
        <circle cx="80" cy="80" r="68" className="fill-none stroke-slate-200" strokeWidth="12" />
        <motion.circle
          cx="80"
          cy="80"
          r="68"
          className="fill-none stroke-sky-500"
          strokeWidth="12"
          strokeLinecap="round"
          initial={{ pathLength: 0 }}
          animate={{ pathLength: percent / 100 }}
          transition={{ duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-800">
        <p className="text-[11px] uppercase tracking-[0.14em] text-slate-500">Confidence</p>
        <p className="text-3xl font-semibold">{percent.toFixed(1)}%</p>
      </div>

      <div className="pointer-events-none absolute -bottom-20 left-1/2 w-56 -translate-x-1/2 rounded-xl border border-slate-200 bg-white p-3 text-xs text-slate-600 opacity-0 shadow-lg transition group-hover:opacity-100">
        Why this prediction? The model matched key symptom language and semantic context with the top class signature.
      </div>
    </div>
  );
}
