"use client";

import React, { useState } from "react";
import { Check, Copy } from "lucide-react";
import { MathBlock } from "./MathBlock";

interface MarkdownProseProps {
  text: string;
}

type BlockNode =
  | { type: "math"; latex: string }
  | { type: "code"; lang: string; code: string }
  | { type: "table"; headers: string[]; rows: string[][] }
  | { type: "quote"; lines: string[] }
  | { type: "heading"; level: 1 | 2 | 3; text: string }
  | { type: "ul"; items: { indent: boolean; text: string }[] }
  | { type: "ol"; items: { num: string; text: string }[] }
  | { type: "p"; text: string };

function CodeBlockCard({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard denial
    }
  };
  return (
    <div className="sci-subsurface overflow-hidden my-2">
      <div
        style={{ borderColor: "var(--border-subtle)" }}
        className="flex items-center justify-between border-b px-3 py-1.5 text-[10px] font-mono uppercase tracking-wider"
      >
        <span style={{ color: "var(--text-muted)" }}>{lang || "equation / data"}</span>
        <button
          type="button"
          onClick={handleCopy}
          style={{ color: "var(--text-muted)" }}
          className="inline-flex items-center gap-1 hover:opacity-100 opacity-80"
        >
          {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre
        style={{ color: "var(--text-primary)" }}
        className="overflow-x-auto px-3.5 py-2.5 font-mono text-xs leading-relaxed"
      >
        <code>{code}</code>
      </pre>
    </div>
  );
}

function parseBlocks(rawText: string): BlockNode[] {
  const lines = rawText.replace(/\r\n/g, "\n").split("\n");
  const blocks: BlockNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      i++;
      continue;
    }

    // 1. Display Math $$ ... $$
    if (trimmed.startsWith("$$")) {
      if (trimmed.endsWith("$$") && trimmed.length > 4) {
        blocks.push({ type: "math", latex: trimmed.slice(2, -2).trim() });
        i++;
        continue;
      }
      const mathLines: string[] = [];
      const firstTail = trimmed.slice(2).trim();
      if (firstTail) mathLines.push(firstTail);
      i++;
      while (i < lines.length) {
        const cur = lines[i];
        const endIdx = cur.indexOf("$$");
        if (endIdx !== -1) {
          const head = cur.slice(0, endIdx).trim();
          if (head) mathLines.push(head);
          i++;
          break;
        }
        mathLines.push(cur);
        i++;
      }
      blocks.push({ type: "math", latex: mathLines.join("\n").trim() });
      continue;
    }

    // 2. Fenced Code Block ```
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length && lines[i].trim().startsWith("```")) i++;
      blocks.push({ type: "code", lang, code: codeLines.join("\n") });
      continue;
    }

    // 3. Markdown Table (header | next line separator | rows...)
    if (
      trimmed.startsWith("|") &&
      i + 1 < lines.length &&
      /^\s*\|[\s:-]+(?:\|[\s:-]+)+\|?\s*$/.test(lines[i + 1])
    ) {
      const splitCells = (row: string) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = splitCells(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(splitCells(lines[i]));
        i++;
      }
      blocks.push({ type: "table", headers, rows });
      continue;
    }

    // 4. Headings
    if (trimmed.startsWith("### ")) {
      blocks.push({ type: "heading", level: 3, text: trimmed.slice(4) });
      i++;
      continue;
    }
    if (trimmed.startsWith("## ")) {
      blocks.push({ type: "heading", level: 2, text: trimmed.slice(3) });
      i++;
      continue;
    }
    if (trimmed.startsWith("# ")) {
      blocks.push({ type: "heading", level: 1, text: trimmed.slice(2) });
      i++;
      continue;
    }

    // 5. Blockquotes
    if (trimmed.startsWith("> ")) {
      const qLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("> ")) {
        qLines.push(lines[i].trim().slice(2));
        i++;
      }
      blocks.push({ type: "quote", lines: qLines });
      continue;
    }

    // 6. Unordered Bullet List
    if (/^\s*[-*]\s+/.test(lines[i])) {
      const items: { indent: boolean; text: string }[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const raw = lines[i];
        items.push({
          indent: raw.startsWith("  "),
          text: raw.trimStart().replace(/^[-*]\s+/, ""),
        });
        i++;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    // 7. Numbered Ordered List
    if (/^\s*\d+[.)]\s+/.test(lines[i])) {
      const items: { num: string; text: string }[] = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        const m = lines[i].trim().match(/^(\d+)[.)]\s+(.*)$/);
        if (m) items.push({ num: m[1], text: m[2] });
        i++;
      }
      blocks.push({ type: "ol", items });
      continue;
    }

    // 8. Paragraph
    blocks.push({ type: "p", text: lines[i].trimEnd() });
    i++;
  }

  return blocks;
}

export function MarkdownProse({ text }: MarkdownProseProps) {
  const renderMathAndCode = (textSegment: string, keyPrefix: string) => {
    const parts = textSegment.split(/(\$[^$\n]+\$|`[^`\n]+`)/g);
    return parts.map((part, idx) => {
      if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
        return (
          <MathBlock
            key={`${keyPrefix}-${idx}`}
            latex={part.slice(1, -1)}
            display={false}
            className="mx-0.5"
          />
        );
      }
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        return (
          <code
            key={`${keyPrefix}-${idx}`}
            style={{
              backgroundColor: "var(--bg-surface-2)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
            className="rounded-md border px-1.5 py-0.5 font-mono text-[11.5px]"
          >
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
          <strong key={idx} style={{ color: "var(--text-primary)" }} className="font-semibold">
            {renderMathAndCode(part.slice(2, -2), `b-${idx}`)}
          </strong>
        );
      }
      return <React.Fragment key={idx}>{renderMathAndCode(part, `t-${idx}`)}</React.Fragment>;
    });
  };

  const blocks = parseBlocks(text || "");

  return (
    <div style={{ color: "var(--text-secondary)" }} className="space-y-3 text-[13.5px] leading-relaxed">
      {blocks.map((blk, i) => {
        if (blk.type === "math") {
          return (
            <div key={i} className="sci-subsurface px-3.5 py-2.5 my-1">
              <MathBlock latex={blk.latex} display />
            </div>
          );
        }
        if (blk.type === "code") {
          return <CodeBlockCard key={i} lang={blk.lang} code={blk.code} />;
        }
        if (blk.type === "table") {
          return (
            <div key={i} className="sci-subsurface overflow-x-auto my-2">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-surface-2)" }} className="border-b">
                    {blk.headers.map((h, hi) => (
                      <th
                        key={hi}
                        style={{ color: "var(--text-primary)" }}
                        className="px-3 py-2 font-mono text-[10.5px] font-semibold uppercase tracking-wider whitespace-nowrap"
                      >
                        {renderInline(h)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {blk.rows.map((row, ri) => (
                    <tr
                      key={ri}
                      style={{ borderColor: "var(--border-subtle)" }}
                      className="border-b last:border-b-0 transition-colors hover:bg-white/[0.025]"
                    >
                      {blk.headers.map((_, ci) => (
                        <td key={ci} className="px-3 py-2 align-top tabular-nums">
                          {renderInline(row[ci] ?? "")}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        if (blk.type === "heading") {
          if (blk.level === 1) {
            return (
              <h2 key={i} style={{ color: "var(--text-primary)" }} className="font-heading text-base font-bold pt-1">
                {renderInline(blk.text)}
              </h2>
            );
          }
          if (blk.level === 2) {
            return (
              <h3
                key={i}
                style={{ color: "var(--text-primary)", borderColor: "var(--border-subtle)" }}
                className="font-heading pt-2.5 pb-1 text-sm font-semibold border-b flex items-center gap-2"
              >
                <span className="h-2 w-0.5 rounded-full bg-cyan-400 shrink-0" />
                <span>{renderInline(blk.text)}</span>
              </h3>
            );
          }
          return (
            <h4 key={i} className="pt-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-cyan-400">
              {renderInline(blk.text)}
            </h4>
          );
        }
        if (blk.type === "quote") {
          return (
            <div key={i} className="sci-pill-warn rounded-xl px-3.5 py-2 text-xs space-y-1">
              {blk.lines.map((ql, qi) => (
                <div key={qi}>{renderInline(ql)}</div>
              ))}
            </div>
          );
        }
        if (blk.type === "ul") {
          return (
            <div key={i} className="space-y-1.5">
              {blk.items.map((it, li) => (
                <div key={li} className={`flex items-start gap-2.5 ${it.indent ? "pl-6" : "pl-1"}`}>
                  <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                  <div className="flex-1">{renderInline(it.text)}</div>
                </div>
              ))}
            </div>
          );
        }
        if (blk.type === "ol") {
          return (
            <div key={i} className="space-y-1.5 pl-1">
              {blk.items.map((it, li) => (
                <div key={li} className="flex items-start gap-2.5">
                  <span
                    style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                    className="mt-0.5 h-5 min-w-[1.25rem] rounded-md border px-1 font-mono text-[10px] font-semibold flex items-center justify-center shrink-0"
                  >
                    {it.num}
                  </span>
                  <div className="flex-1">{renderInline(it.text)}</div>
                </div>
              ))}
            </div>
          );
        }
        return <p key={i}>{renderInline(blk.text)}</p>;
      })}
    </div>
  );
}
