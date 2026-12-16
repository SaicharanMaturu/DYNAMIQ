"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Bot,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Database,
  Download,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import { apiRequest, mergeLocalExperiments, SystemSpec } from "@/lib/api";
import { MarkdownProse } from "@/components/MarkdownProse";
import { ASSISTANT_HANDOFF_KEY } from "@/components/ExplainWithAssistantButton";

const PROMPT_PRESETS = [
  {
    label: "Derive & Intuit Euler-Lagrange",
    prompt: "Walk me step-by-step through the Euler-Lagrange equation derivation, generalized coordinates, and equilibrium dynamics for this system.",
  },
  {
    label: "Conservation & Dissipation",
    prompt: "Explain energy conservation or dissipation in this system, when Noether's theorem holds, and what Work-Energy validation checks.",
  },
  {
    label: "Interpret PCAMD 2.0 Equations",
    prompt: "Interpret PCAMD 2.0 discovered equations, L2 column normalization, inferred physical priors, and comparison against standard SINDy.",
  },
  {
    label: "Euler-Lagrange in LNN",
    prompt: "Explain how a Lagrangian Neural Network uses Hessian automatic differentiation and why low training loss alone does not prove physical validity.",
  },
  {
    label: "Audit Video Tracking Limits",
    prompt: "Summarize the computer vision tracking accuracy, metric calibration state, measurement uncertainty, and camera parallax limitations.",
  },
];

export default function ScientificAssistantPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [experimentId, setExperimentId] = useState<string>("");
  const [handoffCtx, setHandoffCtx] = useState<Record<string, any> | null>(null);

  const [sessionId] = useState<string>("dynamiq-research-session");
  const [messages, setMessages] = useState<any[]>([]);
  const [input, setInput] = useState<string>(
    "Explain the verified governing equations, conservation regime, and physical assumptions for this system."
  );
  const [geminiConfigured, setGeminiConfigured] = useState<boolean>(false);
  const [geminiModel, setGeminiModel] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [openFactsIdx, setOpenFactsIdx] = useState<Record<number, boolean>>({});
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const qExp =
      typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("experiment") : null;
    if (typeof window !== "undefined") {
      try {
        const raw = window.localStorage.getItem(ASSISTANT_HANDOFF_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (parsed.system_id) setSystemId(parsed.system_id);
          if (parsed.question) setInput(parsed.question);
          if (parsed.verified_context) setHandoffCtx(parsed.verified_context);
          window.localStorage.removeItem(ASSISTANT_HANDOFF_KEY);
        }
      } catch {
        // ignore storage errors
      }
    }

    Promise.all([
      apiRequest("/api/health"),
      apiRequest("/api/library/systems"),
      apiRequest("/api/experiments"),
      apiRequest(`/api/assistant/history/${sessionId}`),
    ])
      .then(([h, s, e, hist]) => {
        setGeminiConfigured(Boolean(h.gemini_configured));
        setGeminiModel(h.gemini_model || null);
        setSystems(s.systems || []);
        setExperiments(mergeLocalExperiments(e.experiments || []));
        if (qExp) setExperimentId(qExp);
        setMessages(hist.messages || []);
      })
      .catch((err) => setError(err.message));
  }, [sessionId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, loading]);

  const sendMessage = async (msgText?: string) => {
    const query = (msgText ?? input).trim();
    if (!query || loading) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest("/api/assistant/chat", {
        method: "POST",
        body: JSON.stringify({
          message: query,
          session_id: sessionId,
          system_id: systemId || null,
          experiment_id: experimentId || null,
          verified_context: handoffCtx,
        }),
      });
      setMessages((prev) => [
        ...prev,
        { role: "user", mode: "user", content: query },
        {
          role: "assistant",
          mode: res.mode,
          model: res.model,
          content: res.answer,
          verified_facts: res.verified_facts,
        },
      ]);
      if (!msgText) setInput("");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const copyAnswer = async (text: string, idx: number) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      window.setTimeout(() => setCopiedIdx(null), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  const downloadAnswerMd = (text: string, idx: number) => {
    const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `dynamiq_${systemId || "scientific"}_answer_${idx + 1}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="sci-eyebrow mb-1">Grounded Scientific Synthesis</div>
          <h1
            style={{ color: "var(--text-primary)" }}
            className="font-heading text-2xl font-semibold flex items-center gap-2.5"
          >
            <Bot className="h-5 w-5 text-violet-400" />
            AI Scientific Assistant
          </h1>
          <p style={{ color: "var(--text-muted)" }} className="text-xs mt-1 max-w-3xl">
            Every response separates verified SymPy, SciPy, PCAMD 2.0, LNN &amp; OpenCV outputs from physical interpretation — zero invented numbers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-mono ${
              geminiConfigured ? "sci-pill-pass" : "sci-pill-warn"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            {geminiConfigured
              ? `Gemini Active (${geminiModel || "Server-Side"})`
              : "Verified Engine Synthesis (No GEMINI_API_KEY)"}
          </span>
          {messages.length > 0 && (
            <button
              type="button"
              onClick={() => setMessages([])}
              className="sci-btn-secondary py-1.5 px-3 text-xs"
              title="Clear visible chat view"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear View
            </button>
          )}
        </div>
      </div>

      {/* Grounded Context Bar */}
      <div className="sci-panel p-4 grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
        <div className="md:col-span-5">
          <label className="sci-metric-label">Mechanical System Context</label>
          <select value={systemId} onChange={(e) => setSystemId(e.target.value)} className="sci-input w-full text-xs">
            <option value="">None Selected</option>
            {systems.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </div>
        <div className="md:col-span-5">
          <label className="sci-metric-label">Attach Saved Experiment Record</label>
          <select
            value={experimentId}
            onChange={(e) => setExperimentId(e.target.value)}
            className="sci-input w-full text-xs"
          >
            <option value="">No Stored Experiment Attached</option>
            {experiments.map((ex) => (
              <option key={ex.id} value={ex.id}>
                {ex.title} ({ex.system_id})
              </option>
            ))}
          </select>
        </div>
        <div className="md:col-span-2 flex justify-end">
          {handoffCtx ? (
            <div className="sci-pill-info rounded-full px-3 py-1.5 text-[11px] font-mono flex items-center gap-1.5 w-full justify-center truncate">
              <Sparkles className="h-3.5 w-3.5 shrink-0" />
              <span className="truncate">{Object.keys(handoffCtx).length} Engine Contexts</span>
            </div>
          ) : (
            <div
              style={{ color: "var(--text-muted)", borderColor: "var(--border-subtle)" }}
              className="rounded-full border px-3 py-1.5 text-[11px] font-mono w-full text-center"
            >
              Auto SymPy Context
            </div>
          )}
        </div>
      </div>

      {/* Quick Insight Studio Chips */}
      <div className="flex flex-wrap gap-2">
        {PROMPT_PRESETS.map((qp) => (
          <button
            key={qp.label}
            type="button"
            onClick={() => sendMessage(qp.prompt)}
            disabled={loading}
            className="sci-btn-secondary py-1.5 px-3 text-[11.5px]"
          >
            <Sparkles className="h-3 w-3 text-cyan-400" />
            {qp.label}
          </button>
        ))}
      </div>

      {error && <div className="sci-pill-fail rounded-xl px-3.5 py-2.5 text-xs">{error}</div>}

      {/* Conversation Feed */}
      <div className="sci-panel p-4 sm:p-5 space-y-4 min-h-[340px] max-h-[640px] overflow-y-auto">
        {messages.length === 0 ? (
          <div className="py-14 text-center space-y-2 max-w-md mx-auto">
            <div
              style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-surface-2)" }}
              className="h-11 w-11 rounded-2xl border mx-auto flex items-center justify-center"
            >
              <Sparkles className="h-5 w-5 text-cyan-400" />
            </div>
            <div style={{ color: "var(--text-primary)" }} className="font-heading text-sm font-semibold">
              Ask Any Question Grounded in Real Physics Engines
            </div>
            <p style={{ color: "var(--text-muted)" }} className="text-xs leading-relaxed">
              Select a mechanical system, attach a run, or hand off Video-to-Physics tracking results to generate structured mathematical equations, tables, and physical intuition.
            </p>
          </div>
        ) : (
          messages.map((m, idx) => {
            const isUser = m.role === "user";
            const factsOpen = Boolean(openFactsIdx[idx]);
            return (
              <div
                key={idx}
                className={
                  isUser
                    ? "sci-subsurface p-4 ml-auto max-w-3xl"
                    : "sci-answer-surface p-4 sm:p-5 space-y-3 mr-0 lg:mr-6"
                }
              >
                <div className="flex flex-wrap items-center justify-between gap-2 pb-1.5 border-b" style={{ borderColor: "var(--border-subtle)" }}>
                  <div className="flex items-center gap-2">
                    <span
                      style={{ color: "var(--text-primary)" }}
                      className="font-mono text-[10.5px] font-semibold uppercase tracking-wider"
                    >
                      {isUser ? "Researcher Query" : `DYNAMIQ Verified Synthesis`}
                    </span>
                    {!isUser && (
                      <span className="sci-pill-info rounded-full px-2 py-0.5 text-[10px] font-mono">
                        {m.model ? `${m.mode} · ${m.model}` : m.mode}
                      </span>
                    )}
                  </div>

                  {!isUser && (
                    <div className="flex items-center gap-1.5">
                      {m.verified_facts && (
                        <button
                          type="button"
                          onClick={() => setOpenFactsIdx((p) => ({ ...p, [idx]: !p[idx] }))}
                          className="sci-btn-secondary py-1 px-2.5 text-[10.5px] font-mono"
                        >
                          <Database className="h-3 w-3 text-emerald-400" />
                          Verified Engine JSON
                          {factsOpen ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => copyAnswer(m.content, idx)}
                        className="sci-btn-secondary py-1 px-2.5 text-[10.5px]"
                      >
                        {copiedIdx === idx ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                        {copiedIdx === idx ? "Copied" : "Copy"}
                      </button>
                      <button
                        type="button"
                        onClick={() => downloadAnswerMd(m.content, idx)}
                        className="sci-btn-secondary py-1 px-2.5 text-[10.5px]"
                      >
                        <Download className="h-3 w-3" />
                        .md
                      </button>
                    </div>
                  )}
                </div>

                {!isUser && factsOpen && m.verified_facts && (
                  <pre
                    style={{ borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
                    className="sci-subsurface max-h-60 overflow-auto p-3 font-mono text-[11px] leading-relaxed"
                  >
                    {JSON.stringify(m.verified_facts, null, 2)}
                  </pre>
                )}

                {isUser ? (
                  <p style={{ color: "var(--text-primary)" }} className="text-sm leading-relaxed">
                    {m.content}
                  </p>
                ) : (
                  <MarkdownProse text={m.content} />
                )}
              </div>
            );
          })
        )}

        {loading && (
          <div className="sci-answer-surface p-4 flex items-center gap-3">
            <span className="h-2.5 w-2.5 rounded-full bg-cyan-400 animate-ping" />
            <div className="space-y-1">
              <div style={{ color: "var(--text-primary)" }} className="text-xs font-semibold">
                Synthesizing Grounded Scientific Answer...
              </div>
              <div style={{ color: "var(--text-muted)" }} className="font-mono text-[10.5px]">
                Injecting verified SymPy / SciPy / PCAMD 2.0 context → formatting KaTeX &amp; diagnostic comparison
              </div>
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Prompt Input Bar */}
      <div className="sci-panel p-2.5 flex flex-col sm:flex-row gap-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              sendMessage();
            }
          }}
          placeholder="Ask about Euler-Lagrange derivations, RK4 drift, PCAMD 2.0 equations, LNN residuals, or video calibration..."
          className="sci-input flex-1 text-xs"
        />
        <button type="button" onClick={() => sendMessage()} disabled={loading} className="sci-btn-primary">
          <Send className="h-3.5 w-3.5" />
          {loading ? "Synthesizing..." : "Generate Answer"}
        </button>
      </div>
    </div>
  );
}
