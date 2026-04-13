import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { extractDetectedTerms, toHighlightedHtml } from "../lib/utils";

function getCaretOffset(container) {
  const selection = window.getSelection();
  if (!selection || selection.rangeCount === 0) {
    return 0;
  }

  const range = selection.getRangeAt(0);
  const preCaretRange = range.cloneRange();
  preCaretRange.selectNodeContents(container);
  preCaretRange.setEnd(range.endContainer, range.endOffset);
  return preCaretRange.toString().length;
}

function setCaretOffset(container, offset) {
  const selection = window.getSelection();
  if (!selection) {
    return;
  }

  const range = document.createRange();
  let current = 0;
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, null);
  let node = walker.nextNode();

  while (node) {
    const next = current + node.textContent.length;
    if (offset <= next) {
      range.setStart(node, Math.max(0, offset - current));
      range.collapse(true);
      selection.removeAllRanges();
      selection.addRange(range);
      return;
    }
    current = next;
    node = walker.nextNode();
  }

  range.selectNodeContents(container);
  range.collapse(false);
  selection.removeAllRanges();
  selection.addRange(range);
}

export function AiInput({ value, onChange, onSubmit, disabled }) {
  const editorRef = useRef(null);
  const [focused, setFocused] = useState(false);
  const [caretGlow, setCaretGlow] = useState({ x: 24, y: 28, visible: false });

  const terms = useMemo(() => extractDetectedTerms(value), [value]);

  useEffect(() => {
    if (!editorRef.current) {
      return;
    }

    const html = toHighlightedHtml(value, terms);
    const current = editorRef.current.innerText.replace(/\n\n/g, "\n");
    if (current !== value) {
      editorRef.current.innerHTML = html;
    }
  }, [value, terms]);

  function updateCaretGlow() {
    const selection = window.getSelection();
    const editor = editorRef.current;
    if (!editor || !selection || selection.rangeCount === 0) {
      return;
    }

    const range = selection.getRangeAt(0).cloneRange();
    range.collapse(true);
    const rect = range.getBoundingClientRect();
    const base = editor.getBoundingClientRect();

    if (!rect.width && !rect.height) {
      setCaretGlow((prev) => ({ ...prev, visible: false }));
      return;
    }

    setCaretGlow({
      x: rect.left - base.left + 8,
      y: rect.top - base.top + 12,
      visible: true,
    });
  }

  function handleInput() {
    if (!editorRef.current) {
      return;
    }

    const caret = getCaretOffset(editorRef.current);
    const text = editorRef.current.innerText.replace(/\n\n/g, "\n");
    onChange(text);

    const html = toHighlightedHtml(text, extractDetectedTerms(text));
    editorRef.current.innerHTML = html;
    setCaretOffset(editorRef.current, caret);
    updateCaretGlow();
  }

  function handleKeyDown(event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      onSubmit();
    }
  }

  return (
    <section className="space-y-4">
      <div className={`input-shell ${focused ? "listening" : ""}`}>
        <motion.div
          className="caret-orb"
          animate={{
            opacity: caretGlow.visible ? 0.95 : 0,
            x: caretGlow.x,
            y: caretGlow.y,
            scale: focused ? 1 : 0.75,
          }}
          transition={{ type: "spring", stiffness: 260, damping: 28 }}
        />
        {!value && <p className="input-placeholder">Example: headache for 3 days, BP 150/95, dizziness after medicine.</p>}
        <div
          ref={editorRef}
          contentEditable={!disabled}
          suppressContentEditableWarning
          onInput={handleInput}
          onFocus={() => setFocused(true)}
          onBlur={() => {
            setFocused(false);
            setCaretGlow((prev) => ({ ...prev, visible: false }));
          }}
          onKeyUp={updateCaretGlow}
          onMouseUp={updateCaretGlow}
          onKeyDown={handleKeyDown}
          className="ai-editor"
          aria-label="Patient text input"
          role="textbox"
        />
      </div>

      <div className="flex flex-wrap gap-2 min-h-8">
        <AnimatePresence>
          {terms.map((term) => (
            <motion.span
              key={term}
              initial={{ opacity: 0, y: 8, scale: 0.96 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -6, scale: 0.94 }}
                className="rounded-full border border-sky-200 bg-sky-100 px-3 py-1 text-xs font-semibold tracking-wide text-slate-700"
            >
              {term}
            </motion.span>
          ))}
        </AnimatePresence>
      </div>
    </section>
  );
}
