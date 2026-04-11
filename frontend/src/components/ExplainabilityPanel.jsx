import { motion } from "framer-motion";

export function ExplainabilityPanel({ contributions }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10, height: 0 }}
      animate={{ opacity: 1, y: 0, height: "auto" }}
      exit={{ opacity: 0, y: -8, height: 0 }}
      className="overflow-hidden rounded-2xl border border-slate-200 bg-white p-4"
    >
      <p className="text-xs uppercase tracking-[0.12em] text-slate-600">Why this result?</p>
      <div className="mt-3 space-y-3">
        {contributions.map((item) => (
          <div key={item.label}>
            <div className="mb-1 flex items-center justify-between text-sm text-slate-700">
              <span className="capitalize">{item.label}</span>
              <span>{Math.round(item.impact * 100)}%</span>
            </div>
            <div className="h-2 rounded-full bg-slate-200">
              <motion.div
                className="h-2 rounded-full bg-gradient-to-r from-sky-500 to-teal-400"
                initial={{ width: 0 }}
                animate={{ width: `${Math.round(item.impact * 100)}%` }}
                transition={{ duration: 0.45 }}
              />
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  );
}
