import { useState } from "react";
import { motion } from "framer-motion";

export function DrugCard({ drug, index }) {
  const [flipped, setFlipped] = useState(false);

  return (
    <motion.button
      type="button"
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.08 * index }}
      whileHover={{ y: -6, rotateX: 4, rotateY: -4, scale: 1.01 }}
      onClick={() => setFlipped((prev) => !prev)}
      className="group perspective h-44 w-full rounded-2xl text-left"
    >
      <motion.div
        animate={{ rotateY: flipped ? 180 : 0 }}
        transition={{ duration: 0.45 }}
        className="relative h-full w-full rounded-2xl border border-cyan-200/30 bg-slate-900/70 p-4 shadow-soft transition group-hover:shadow-[0_0_32px_rgba(34,211,238,0.28)] preserve-3d"
      >
        <div className="absolute inset-0 backface-hidden p-4">
          <p className="text-xs uppercase tracking-[0.2em] text-cyan-200/80">Recommended drug</p>
          <h4 className="mt-2 text-xl font-semibold text-cyan-50">{drug.name}</h4>
          <p className="mt-8 text-xs text-slate-300">Tap to flip for usage insight</p>
        </div>

        <div className="absolute inset-0 rotate-y-180 backface-hidden p-4">
          <p className="text-sm text-slate-200">Average rating</p>
          <div className="mt-2 flex items-end gap-2">
            <span className="text-3xl font-semibold text-cyan-100">{drug.avg_rating}</span>
            <span className="pb-1 text-xs text-slate-400">/10</span>
          </div>
          <div className="mt-3 h-2 rounded-full bg-slate-700">
            <motion.div
              initial={{ width: 0 }}
              animate={{ width: `${Math.min(100, drug.avg_rating * 10)}%` }}
              className="h-2 rounded-full bg-gradient-to-r from-cyan-400 to-emerald-300"
            />
          </div>
          <p className="mt-3 text-xs text-slate-300">{drug.reviews} community reviews</p>
          <p className="mt-2 text-xs text-cyan-200/85">Educational recommendation only.</p>
        </div>
      </motion.div>
    </motion.button>
  );
}
