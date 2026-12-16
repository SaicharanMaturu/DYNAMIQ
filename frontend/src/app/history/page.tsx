"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, FileText, History, Trash2 } from "lucide-react";
import {
  apiRequest,
  deleteLocalExperiment,
  getLocalExperimentReport,
  mergeLocalDatasets,
  mergeLocalExperiments,
  mergeLocalRuns,
} from "@/lib/api";
import { MarkdownProse } from "@/components/MarkdownProse";

function formatMetricVal(v: any): string {
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    return Math.abs(v) > 0 && Math.abs(v) < 1e-2 ? v.toExponential(2) : v.toFixed(4);
  }
  if (typeof v === "boolean") return v ? "Yes" : "No";
  if (v === null || v === undefined) return "—";
  if (Array.isArray(v)) {
    return v.length === 0 ? "None" : v.slice(0, 3).map(formatMetricVal).join(", ");
  }
  if (typeof v === "object") {
    const entries = Object.entries(v);
    if (entries.length === 0) return "—";
    if (entries.every(([, val]) => typeof val === "boolean")) {
      const ok = entries.filter(([, val]) => Boolean(val)).length;
      return `${ok}/${entries.length} passed`;
    }
    return entries
      .slice(0, 3)
      .map(([k, val]) => `${k.replace(/_/g, " ")}: ${formatMetricVal(val)}`)
      .join(" | ");
  }
  return String(v);
}

export default function ExperimentHistoryPage() {
  const [experiments, setExperiments] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [report, setReport] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [eRes, dRes, rRes] = await Promise.all([
        apiRequest("/api/experiments"),
        apiRequest("/api/datasets"),
        apiRequest("/api/runs"),
      ]);
      setExperiments(mergeLocalExperiments(eRes.experiments || []));
      setDatasets(mergeLocalDatasets(dRes.datasets || []));
      setRuns(mergeLocalRuns(rRes.runs || []));
    } catch (e: any) {
      setExperiments(mergeLocalExperiments([]));
      setDatasets(mergeLocalDatasets([]));
      setRuns(mergeLocalRuns([]));
      setError(e.message);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const viewReport = async (id: string) => {
    setError(null);
    const localRep = getLocalExperimentReport(id);
    if (localRep) {
      setReport(localRep);
      return;
    }
    try {
      const res = await apiRequest(`/api/experiments/${id}/report`);
      setReport(res);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const deleteExperiment = async (id: string) => {
    deleteLocalExperiment(id);
    try {
      await apiRequest(`/api/experiments/${id}`, { method: "DELETE" });
    } catch {
      // ignore 404 when synced across stateless cloud containers
    }
    if (report?.experiment_id === id) setReport(null);
    loadAll();
  };

  const downloadMdReport = () => {
    if (!report?.markdown_report) return;
    const blob = new Blob([report.markdown_report], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `experiment_${report.experiment_id}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div>
        <div className="sci-eyebrow mb-1">Archived Runs, Datasets &amp; Synthesis Briefs</div>
        <h1 style={{ color: "var(--text-primary)" }} className="font-heading text-2xl font-semibold flex items-center gap-2">
          <History className="h-5 w-5 text-cyan-400" />
          Experiment History, Datasets &amp; Scientific Reports
        </h1>
        <p style={{ color: "var(--text-muted)" }} className="text-xs mt-1">
          Inspect saved workflow records (synced across SQLite &amp; browser session), download formatted Markdown reports, and reuse captured motion datasets in AI Discovery.
        </p>
      </div>

      {error && (
        <div className="sci-pill-fail rounded-xl px-3.5 py-2 text-xs">{error}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Experiments List */}
        <div className="lg:col-span-6 sci-panel p-4 space-y-3">
          <h2 style={{ color: "var(--text-primary)" }} className="font-heading text-sm font-semibold">
            Saved End-to-End Experiments ({experiments.length})
          </h2>
          {experiments.length === 0 ? (
            <p style={{ color: "var(--text-muted)" }} className="text-xs py-4">
              No experiments saved yet. Execute one in the Experiment Workflow Dashboard.
            </p>
          ) : (
            <div className="space-y-2 max-h-96 overflow-y-auto">
              {experiments.map((ex) => (
                <div key={ex.id} className="sci-subsurface p-3 flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div style={{ color: "var(--text-primary)" }} className="text-xs font-semibold truncate">
                      {ex.title}
                    </div>
                    <div style={{ color: "var(--text-muted)" }} className="text-[11px] font-mono">
                      {ex.system_id} | Val: {ex.validation_status || "—"} | {new Date(ex.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button type="button" onClick={() => viewReport(ex.id)} className="sci-btn-secondary py-1 px-2 text-xs">
                      <FileText className="h-3 w-3 text-cyan-400" />
                      Report
                    </button>
                    <button type="button" onClick={() => deleteExperiment(ex.id)} className="sci-btn-secondary py-1 px-2 text-xs text-rose-400">
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Report Reader */}
        <div className="lg:col-span-6 sci-panel p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 style={{ color: "var(--text-primary)" }} className="font-heading text-sm font-semibold">
              Scientific Report Preview
            </h2>
            {report && (
              <button type="button" onClick={downloadMdReport} className="sci-btn-primary py-1 px-2.5 text-xs">
                <Download className="h-3 w-3" />
                Download .md
              </button>
            )}
          </div>
          {!report ? (
            <p style={{ color: "var(--text-muted)" }} className="text-xs py-10 text-center">
              Select any saved experiment to preview its full report.
            </p>
          ) : (
            <div className="sci-subsurface p-4 max-h-96 overflow-y-auto">
              <MarkdownProse text={report.markdown_report} />
            </div>
          )}
        </div>
      </div>

      {/* Motion Datasets & Model Runs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="sci-panel p-4 space-y-3">
          <h2 style={{ color: "var(--text-primary)" }} className="font-heading text-sm font-semibold">
            Captured Motion &amp; Vision Datasets ({datasets.length})
          </h2>
          <div className="space-y-2 max-h-80 overflow-y-auto">
            {datasets.length === 0 ? (
              <p style={{ color: "var(--text-muted)" }} className="text-xs py-4">
                No captured datasets yet. Run Video-to-Physics or Discovery first.
              </p>
            ) : (
              datasets.map((ds) => (
                <div key={ds.id} className="sci-subsurface p-3 flex items-center justify-between gap-2 text-xs">
                  <div className="min-w-0">
                    <div style={{ color: "var(--text-primary)" }} className="font-semibold truncate">{ds.name}</div>
                    <div style={{ color: "var(--text-muted)" }} className="text-[11px] font-mono">
                      {ds.source_type} | {ds.row_count} rows | cols: {(ds.columns || []).join(", ")}
                    </div>
                  </div>
                  <Link
                    href={`/discovery?system=${ds.system_id || "simple_pendulum"}&dataset=${ds.id}`}
                    className="sci-btn-secondary py-1 px-2.5 text-[11px] shrink-0"
                  >
                    Open in Discovery
                  </Link>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="sci-panel p-4 space-y-3">
          <h2 style={{ color: "var(--text-primary)" }} className="font-heading text-sm font-semibold">
            Recent AI / Deep Learning Model Runs ({runs.length})
          </h2>
          <div className="space-y-2.5 max-h-80 overflow-y-auto">
            {runs.slice(0, 15).map((r) => {
              const metricEntries = Object.entries(r.metrics || {}).slice(0, 6);
              return (
                <div key={r.id} className="sci-subsurface p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2 font-mono">
                    <span className="sci-pill-info rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase">
                      {String(r.run_type || "").replace(/_/g, " ")}
                    </span>
                    <span style={{ color: "var(--text-primary)" }} className="font-semibold">
                      {r.system_id}
                    </span>
                  </div>
                  {metricEntries.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {metricEntries.map(([mk, mv]) => (
                        <span
                          key={mk}
                          style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-surface-2)" }}
                          className="rounded-md border px-2 py-0.5 font-mono text-[10.5px]"
                        >
                          <span style={{ color: "var(--text-muted)" }}>{mk.replace(/_/g, " ")}: </span>
                          <span style={{ color: "var(--text-primary)" }} className="font-semibold">
                            {formatMetricVal(mv)}
                          </span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
