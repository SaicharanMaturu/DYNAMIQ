"use client";

import React from "react";
import { MathBlock } from "./MathBlock";

interface MarkdownProseProps {
  text: string;
}

/** Lightweight scientific prose renderer supporting headings, bullets, inline code, and $...$ KaTeX math. */
export function MarkdownProse({ text }: MarkdownProseProps) {
  const lines = text.split("\n");

  const renderMathAndCode = (textSegment: string, keyPrefix: string) => {
    const parts = textSegment.split(/(\$[^$\n]+\$|`[^`\n]+`)/g);
    return parts.map((part, idx) => {
      if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
        return <MathBlock key={`${keyPrefix}-${idx}`} latex={part.slice(1, -1)} display={false} className="mx-0.5" />;
      }
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        return (
          <code key={`${keyPrefix}-${idx}`} className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-xs text-cyan-300 border border-slate-800">
            {part.slice(1, -1)}
          </code>
        );
      }
      return <span key={`${keyPrefix}-${idx}`}>{part}</span>;
    });
  };

  const renderInline = (line: string) => {
    const parts = line.split(/(\*\*[^*\n]+\*\*)/g);
    return parts.map((part, idx) => {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        return (
          <strong key={idx} className="font-semibold text-slate-100">
            {renderMathAndCode(part.slice(2, -2), `b-${idx}`)}
          </strong>
        );
      }
      return <React.Fragment key={idx}>{renderMathAndCode(part, `t-${idx}`)}</React.Fragment>;
    });
  };

  return (
    <div className="space-y-2 text-sm leading-relaxed text-slate-300">
      {lines.map((raw, i) => {
        const line = raw.trimEnd();
        if (!line.trim()) return <div key={i} className="h-1" />;
        if (line.startsWith("### ")) {
          return (
            <h4 key={i} className="pt-2 text-xs font-semibold uppercase tracking-wider text-cyan-400">
              {line.slice(4)}
            </h4>
          );
        }
        if (line.startsWith("## ")) {
          return (
            <h3 key={i} className="pt-2 text-sm font-semibold text-slate-100 border-b border-slate-800 pb-1">
              {line.slice(3)}
            </h3>
          );
        }
        if (line.startsWith("# ")) {
          return (
            <h2 key={i} className="text-base font-bold text-white">
              {line.slice(2)}
            </h2>
          );
        }
        if (line.startsWith("> ")) {
          return (
            <div key={i} className="rounded-md border-l-2 border-amber-500 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-200">
              {renderInline(line.slice(2))}
            </div>
          );
        }
        if (line.trimStart().startsWith("- ")) {
          const indent = line.startsWith("  ") ? "pl-6" : "pl-2";
          return (
            <div key={i} className={`flex items-start gap-2 ${indent}`}>
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-500" />
              <div className="flex-1">{renderInline(line.trimStart().slice(2))}</div>
            </div>
          );
        }
        return <p key={i}>{renderInline(line)}</p>;
      })}
    </div>
  );
}
