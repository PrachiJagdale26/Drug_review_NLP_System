import { motion } from "framer-motion";

function StageBreakdown({ tokens }) {
  return (
    <div className="relative h-56 overflow-hidden rounded-2xl border border-sky-200 bg-white p-4">
      <div className="absolute left-1/2 top-1/2 h-24 w-24 -translate-x-1/2 -translate-y-1/2 rounded-full bg-sky-200/70 blur-xl" />
      {tokens.slice(0, 12).map((token, index) => {
        const angle = (index / Math.max(tokens.length, 1)) * Math.PI * 2;
        const radius = 130;
        const x = Math.cos(angle) * radius;
        const y = Math.sin(angle) * 66;
        const important = token.length > 6;

        return (
          <motion.span
            key={`${token}-${index}`}
            initial={{ x, y, opacity: 0, scale: 0.8 }}
            animate={{ x: 0, y: 0, opacity: 1, scale: important ? 1.1 : 0.95 }}
            transition={{ duration: 0.55, ease: "easeInOut", delay: index * 0.035 }}
            className={`absolute left-1/2 top-1/2 rounded-full px-2 py-1 text-xs ${important ? "bg-sky-100 text-sky-700" : "bg-slate-100 text-slate-600"}`}
          >
            {token}
          </motion.span>
        );
      })}
    </div>
  );
}

function StageNeural() {
  const nodes = new Array(10).fill(0);
  return (
    <div className="relative h-56 overflow-hidden rounded-2xl border border-sky-200 bg-white">
      <div className="absolute inset-0 neural-grid opacity-40" />
      {nodes.map((_, index) => (
        <motion.div
          key={index}
          className="absolute h-3 w-3 rounded-full bg-sky-400"
          style={{ left: `${14 + (index % 5) * 18}%`, top: `${22 + Math.floor(index / 5) * 44}%` }}
          animate={{ scale: [1, 1.7, 1], opacity: [0.5, 1, 0.5] }}
          transition={{ duration: 1.1, repeat: Infinity, delay: index * 0.09 }}
        />
      ))}
      {new Array(6).fill(0).map((_, index) => (
        <motion.div
          key={`line-${index}`}
          className="absolute h-[2px] bg-gradient-to-r from-transparent via-sky-400 to-transparent"
          style={{
            left: `${15 + index * 10}%`,
            top: `${30 + (index % 3) * 20}%`,
            width: `${34 + (index % 2) * 18}%`,
            transform: `rotate(${index % 2 === 0 ? 18 : -18}deg)`,
          }}
          animate={{ opacity: [0.2, 0.85, 0.2], scaleX: [0.7, 1, 0.7] }}
          transition={{ duration: 1.2, repeat: Infinity, delay: index * 0.12 }}
        />
      ))}
    </div>
  );
}

function StageConfidence({ confidence }) {
  const normalized = Math.max(0, Math.min(100, confidence * 100));
  return (
    <div className="flex h-56 items-center justify-center rounded-2xl border border-sky-200 bg-white">
      <div className="relative">
        <svg viewBox="0 0 140 140" className="h-40 w-40 -rotate-90">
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
  );
}

export function ThinkingSequence({ stage, tokens, confidence }) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="surface-panel space-y-3 rounded-3xl p-5"
    >
      <div className="flex items-center justify-between text-xs uppercase tracking-[0.12em] text-slate-600">
        <span>AI Thinking Mode</span>
        <span>{stage}</span>
      </div>

      {stage === "text-breakdown" && <StageBreakdown tokens={tokens} />}
      {stage === "neural-processing" && <StageNeural />}
      {stage === "confidence-formation" && <StageConfidence confidence={confidence} />}
    </motion.section>
  );
}
