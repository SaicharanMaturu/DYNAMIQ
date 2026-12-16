"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";

interface MathBlockProps {
  latex: string;
  display?: boolean;
  className?: string;
}

function splitTopLevelLatexTerms(rhs: string): string[] {
  const terms: string[] = [];
  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;
  let start = 0;

  for (let i = 0; i < rhs.length; i++) {
    const ch = rhs[i];
    if (ch === "{") braceDepth++;
    else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
    else if (ch === "(") parenDepth++;
    else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
    else if (ch === "[") bracketDepth++;
    else if (ch === "]") bracketDepth = Math.max(0, bracketDepth - 1);
    else if (
      (ch === "+" || ch === "-") &&
      braceDepth === 0 &&
      parenDepth === 0 &&
      bracketDepth === 0
    ) {
      const prev = rhs.slice(start, i).trim();
      if (prev.length > 0) {
        terms.push(prev);
        start = i;
      }
    }
  }
  const tail = rhs.slice(start).trim();
  if (tail.length > 0) terms.push(tail);
  return terms;
}

function wrapLatexEquation(latex: string): string | null {
  if (!latex || latex.includes("\\begin{") || latex.includes("\\\\")) {
    return null;
  }
  // Find first top-level '='
  let braceDepth = 0;
  let eqIdx = -1;
  for (let i = 0; i < latex.length; i++) {
    const ch = latex[i];
    if (ch === "{") braceDepth++;
    else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
    else if (ch === "=" && braceDepth === 0) {
      eqIdx = i;
      break;
    }
  }
  if (eqIdx === -1) return null;

  const lhs = latex.slice(0, eqIdx).trim();
  const rhs = latex.slice(eqIdx + 1).trim();
  const terms = splitTopLevelLatexTerms(rhs);
  if (terms.length <= 2) return null;

  // Group into balanced readable rows (~2 terms or ~48 chars per row)
  const rows: string[] = [];
  let cur = "";
  let count = 0;
  for (let i = 0; i < terms.length; i++) {
    const t = terms[i];
    if (!cur) {
      cur = t;
      count = 1;
    } else if (count >= 2 && cur.length + t.length > 42) {
      rows.push(cur);
      cur = t;
      count = 1;
    } else {
      cur = `${cur} ${t}`;
      count++;
    }
  }
  if (cur) rows.push(cur);
  if (rows.length <= 1) return null;

  const lines = rows.map((r, idx) =>
    idx === 0 ? `${lhs} &= ${r}` : `&\\quad ${r}`
  );
  return `\\begin{aligned}\n${lines.join(" \\\\\n")}\n\\end{aligned}`;
}

export function MathBlock({
  latex,
  display = true,
  className = "",
}: MathBlockProps) {
  const [wrapped, setWrapped] = useState(false);
  const [isOverflowing, setIsOverflowing] = useState(false);
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const dragStateRef = useRef<{ active: boolean; startX: number; scrollLeft: number }>({
    active: false,
    startX: 0,
    scrollLeft: 0,
  });

  const wrappedLatex = useMemo(
    () => (display ? wrapLatexEquation(latex) : null),
    [display, latex]
  );

  useEffect(() => {
    setWrapped(false);
  }, [latex]);

  const effectiveLatex = display && wrapped && wrappedLatex ? wrappedLatex : latex;

  const html = useMemo(() => {
    try {
      return katex.renderToString(effectiveLatex, {
        displayMode: display,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return "";
    }
  }, [effectiveLatex, display]);

  const syncScrollState = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const overflow = el.scrollWidth > el.clientWidth + 4;
    setIsOverflowing(overflow);
    setCanScrollLeft(el.scrollLeft > 2);
    setCanScrollRight(el.scrollLeft + el.clientWidth < el.scrollWidth - 2);
  }, []);

  useEffect(() => {
    if (!display) return;
    syncScrollState();
    const el = scrollRef.current;
    if (!el) return;

    const ro = new ResizeObserver(() => syncScrollState());
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);

    const onWheel = (e: WheelEvent) => {
      if (wrapped || el.scrollWidth <= el.clientWidth + 4) return;
      const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      if (delta === 0) return;
      const atStart = el.scrollLeft <= 0 && delta < 0;
      const atEnd = el.scrollLeft + el.clientWidth >= el.scrollWidth - 1 && delta > 0;
      if (!atStart && !atEnd) {
        e.preventDefault();
        el.scrollLeft += delta;
        syncScrollState();
      }
    };

    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      ro.disconnect();
      el.removeEventListener("wheel", onWheel);
    };
  }, [display, html, wrapped, syncScrollState]);

  const slideBy = (dx: number) => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollBy({ left: dx, behavior: "smooth" });
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch" || wrapped || !isOverflowing || e.button !== 0) return;
    const el = scrollRef.current;
    if (!el) return;
    dragStateRef.current = {
      active: true,
      startX: e.clientX,
      scrollLeft: el.scrollLeft,
    };
    el.setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    const el = scrollRef.current;
    if (!drag.active || !el) return;
    const dx = e.clientX - drag.startX;
    el.scrollLeft = drag.scrollLeft - dx;
    syncScrollState();
  };

  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStateRef.current.active) return;
    dragStateRef.current.active = false;
    try {
      scrollRef.current?.releasePointerCapture(e.pointerId);
    } catch {
      // ignore if already released
    }
  };

  if (!html) {
    return <code className={`font-mono text-xs text-cyan-300 break-words ${className}`}>{latex}</code>;
  }

  if (!display) {
    return (
      <span
        className={className}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  return (
    <div className="w-full min-w-0">
      <div
        ref={scrollRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onScroll={syncScrollState}
        title={isOverflowing && !wrapped ? "Drag, mouse wheel, or use arrows to slide equation" : undefined}
        className={`math-scroll-viewport math-scrollbar w-full min-w-0 max-w-full overflow-x-auto overflow-y-hidden pb-1 ${
          isOverflowing && !wrapped ? "cursor-grab active:cursor-grabbing select-none" : ""
        } ${className}`}
      >
        <div
          className={`katex-inner-wrap ${isOverflowing && !wrapped ? "text-left" : "text-center"}`}
          dangerouslySetInnerHTML={{ __html: html }}
        />
      </div>

      {(isOverflowing || wrapped) && (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2.5 border-t border-slate-800/70 pt-2 text-xs">
          {!wrapped ? (
            <div className="inline-flex items-center gap-2 text-slate-400">
              <button
                type="button"
                onClick={() => slideBy(-220)}
                disabled={!canScrollLeft}
                aria-label="Slide equation left"
                className="inline-flex items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs font-semibold text-cyan-300 hover:border-cyan-400/60 hover:text-white disabled:opacity-35 disabled:cursor-not-allowed transition-colors"
              >
                ‹ Slide Left
              </button>
              <button
                type="button"
                onClick={() => slideBy(220)}
                disabled={!canScrollRight}
                aria-label="Slide equation right"
                className="inline-flex items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs font-semibold text-cyan-300 hover:border-cyan-400/60 hover:text-white disabled:opacity-35 disabled:cursor-not-allowed transition-colors"
              >
                Slide Right ›
              </button>
              <span className="hidden sm:inline text-xs text-slate-500">
                or drag / wheel
              </span>
            </div>
          ) : (
            <span className="text-xs text-emerald-300/90 font-medium">Multi-line aligned view</span>
          )}

          {wrappedLatex && (
            <button
              type="button"
              onClick={() => {
                setWrapped((w) => !w);
                if (scrollRef.current) scrollRef.current.scrollLeft = 0;
              }}
              className="inline-flex items-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20 transition-colors"
            >
              {wrapped ? "Single Line" : "Wrap Equation"}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
