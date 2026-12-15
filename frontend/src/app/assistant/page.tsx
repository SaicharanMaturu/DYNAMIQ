"use client";

import React, { useEffect, useState } from "react";
import { Bot, Send, Sparkles } from "lucide-react";
import { apiRequest, SystemSpec } from "@/lib/api";
import { MarkdownProse } from "@/components/MarkdownProse";
import { ASSISTANT_HANDOFF_KEY } from "@/components/ExplainWithAssistantButton";

export default function ScientificAssistantPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [experimentId, setExperimentId] = useState<string>("");
  const [handoffCtx, setHandoffCtx] = useState<Record<string, any> | null>(null);

  const [sessionId] = useState<string>("dynamiq-research-session");
  const [messages, setMessages] = useState<any[]>([]);
  const [input, setInput] = useState<string>(
    "Explain the verified equations, energy conservation regime, and physical assumptions for this system."
  );
  const [geminiConfigured, setGeminiConfigured] = useState<boolean>(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const qExp = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("experiment") : null;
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
        setSystems(s.systems || []);
        setExperiments(e.experiments || []);
        if (qExp) setExperimentId(qExp);
        setMessages(hist.messages || []);
      })
      .catch((err) => setError(err.message));
  }, [sessionId]);

  const sendMessage = async (msgText?: string) => {
    const query = (msgText ?? input).trim();
    if (!query) return;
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
        { role: "assistant", mode: res.mode, content: res.answer, verified_facts: res.verified_facts },
      ]);
      if (!msgText) setInput("");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Bot className="h-5 w-5 text-violet-400" />
            AI Scientific Assistant
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Answers strictly grounded in verified SymPy derivations, SciPy simulations, PCAMD 2.0/SINDy equations, and OpenCV vision metrics. Clearly separates calculated outputs from AI interpretations.
          </p>
        </div>
        <span
          className={`rounded border px-2.5 py-1 text-[11px] font-mono ${
            geminiConfigured
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              : "border-amber-500/40 bg-amber-500/15 text-amber-200"
          }`}
        >
          {geminiConfigured ? "Gemini API Active (Server-Side)" : "Verified Engine Fallback (No GEMINI_API_KEY)"}
        </span>
      </div>

      {/* Grounded Context Selectors */}
      <div className="sci-panel p-4 flex flex-wrap items-end gap-3">
        <div className="min-w-[200px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">Mechanical System Context</label>
          <select value={systemId} onChange={(e) => setSystemId(e.target.value)} className="sci-input w-full text-xs">
            <option value="">None Selected</option>
            {systems.map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
        </div>
        <div className="min-w-[230px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">Attach Saved Experiment Record</label>
          <select value={experimentId} onChange={(e) => setExperimentId(e.target.value)} className="sci-input w-full text-xs">
            <option value="">No Stored Experiment Attached</option>
            {experiments.map((ex) => (
              <option key={ex.id} value={ex.id}>{ex.title} ({ex.system_id})</option>
            ))}
          </select>
        </div>
        {handoffCtx && (
          <div className="rounded border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1.5 text-[11px] text-cyan-200 flex items-center gap-1.5">
            <Sparkles className="h-3.5 w-3.5" />
            Live Lab Payload Attached ({Object.keys(handoffCtx).join(", ")})
          </div>
        )}
      </div>

      {/* Quick Prompts */}
      <div className="flex flex-wrap gap-2">
        {[
          "Explain energy conservation or dissipation in this system",
          "Interpret PCAMD 2.0 discovered equations and physical constraints",
          "Explain why LNN uses Euler-Lagrange automatic differentiation",
          "Summarize the computer vision tracking accuracy and camera limitations",
        ].map((qp) => (
          <button
            key={qp}
            onClick={() => sendMessage(qp)}
            disabled={loading}
            className="sci-btn-secondary py-1 px-2.5 text-[11px]"
          >
            {qp}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {/* Conversation History */}
      <div className="sci-panel p-4 space-y-4 min-h-[300px] max-h-[520px] overflow-y-auto">
        {messages.length === 0 ? (
          <p className="text-xs text-slate-500 text-center py-10">
            Ask a question below to receive verified mathematical & physical explanations directly from DYNAMIQ engines.
          </p>
        ) : (
          messages.map((m, idx) => (
            <div
              key={idx}
              className={`rounded-lg p-3.5 ${
                m.role === "user"
                  ? "bg-cyan-950/30 border border-cyan-500/30 ml-8"
                  : "bg-slate-950/90 border border-slate-800 mr-4"
              }`}
            >
              <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-1.5">
                <span>{m.role === "user" ? "Researcher" : `DYNAMIQ Assistant (${m.mode})`}</span>
              </div>
              {m.role === "user" ? (
                <p className="text-sm text-slate-100">{m.content}</p>
              ) : (
                <MarkdownProse text={m.content} />
              )}
            </div>
          ))
        )}
      </div>

      {/* Prompt Bar */}
      <div className="flex gap-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              sendMessage();
            }
          }}
          placeholder="Ask about derivations, numerical solvers, PCAMD 2.0 discovery, LNNs, or vision analysis..."
          className="sci-input flex-1 text-xs"
        />
        <button onClick={() => sendMessage()} disabled={loading} className="sci-btn-primary">
          <Send className="h-3.5 w-3.5" />
          {loading ? "Thinking..." : "Send"}
        </button>
      </div>
    </div>
  );
}
