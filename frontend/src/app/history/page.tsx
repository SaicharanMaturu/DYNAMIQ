"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, FileText, History, Trash2 } from "lucide-react";
import { apiRequest } from "@/lib/api";
import { MarkdownProse } from "@/components/MarkdownProse";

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
      setExperiments(eRes.experiments || []);
      setDatasets(dRes.datasets || []);
      setRuns(rRes.runs || []);
    } catch (e: any) {
      setError(e.message);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const viewReport = async (id: string) => {
    try {
      const res = await apiRequest(`/api/experiments/${id}/report`);
      setReport(res);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const deleteExperiment = async (id: string) => {
    try {
      await apiRequest(`/api/experiments/${id}`, { method: "DELETE" });
      if (report?.experiment_id === id) setReport(null);
      loadAll();
    } catch (e: any) {
      setError(e.message);
    }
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
        <h1 className="text-xl font-bold text-white flex items-center gap-2">
          <History className="h-5 w-5 text-cyan-400" />
          Experiment History, Datasets & Scientific Reports
        </h1>
        <p className="text-xs text-slate-400 mt-1">
          Inspect saved SQLite workflow records, download formatted Markdown reports, and reuse captured motion datasets in AI Discovery.
        </p>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Experiments List */}
        <div className="lg:col-span-6 sci-panel p-4 space-y-3">
          <h2 className="text-sm font-bold text-white">Saved End-to-End Experiments ({experiments.length})</h2>
          {experiments.length === 0 ? (
            <p className="text-xs text-slate-500 py-4">No experiments saved yet. Execute one in the Experiment Dashboard.</p>
          ) : (
            <div className="space-y-2 max-h-96 overflow-y-auto">
              {experiments.map((ex) => (
                <div key={ex.id} className="rounded bg-slate-950 border border-slate-800 p-3 flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-white">{ex.title}</div>
                    <div className="text-[11px] font-mono text-slate-400">
                      {ex.system_id} | Val: {ex.validation_status || "—"} | {new Date(ex.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button onClick={() => viewReport(ex.id)} className="sci-btn-secondary py-1 px-2 text-xs">
                      <FileText className="h-3 w-3 text-cyan-400" />
                      Report
                    </button>
                    <button onClick={() => deleteExperiment(ex.id)} className="sci-btn-secondary py-1 px-2 text-xs text-rose-300">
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
            <h2 className="text-sm font-bold text-white">Scientific Report Preview</h2>
            {report && (
              <button onClick={downloadMdReport} className="sci-btn-primary py-1 px-2.5 text-xs">
                <Download className="h-3 w-3" />
                Download .md
              </button>
            )}
          </div>
          {!report ? (
            <p className="text-xs text-slate-500 py-10 text-center">Select any saved experiment to preview its full report.</p>
          ) : (
            <div className="rounded bg-slate-950 border border-slate-800 p-4 max-h-96 overflow-y-auto">
              <MarkdownProse text={report.markdown_report} />
            </div>
          )}
        </div>
      </div>

      {/* Motion Datasets & Model Runs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="sci-panel p-4 space-y-3">
          <h2 className="text-sm font-bold text-white">Captured Motion & Vision Datasets ({datasets.length})</h2>
          <div className="space-y-2 max-h-72 overflow-y-auto">
            {datasets.map((ds) => (
              <div key={ds.id} className="rounded bg-slate-950 border border-slate-800 p-2.5 flex items-center justify-between text-xs">
                <div>
                  <div className="font-semibold text-slate-100">{ds.name}</div>
                  <div className="text-[11px] font-mono text-slate-400">
                    {ds.source_type} | {ds.row_count} rows | cols: {(ds.columns || []).join(", ")}
                  </div>
                </div>
                <Link
                  href={`/discovery?system=${ds.system_id || "simple_pendulum"}&dataset=${ds.id}`}
                  className="sci-btn-secondary py-1 px-2 text-[11px]"
                >
                  Open in Discovery
                </Link>
              </div>
            ))}
          </div>
        </div>

        <div className="sci-panel p-4 space-y-3">
          <h2 className="text-sm font-bold text-white">Recent AI / Deep Learning Model Runs ({runs.length})</h2>
          <div className="space-y-2 max-h-72 overflow-y-auto">
            {runs.slice(0, 15).map((r) => (
              <div key={r.id} className="rounded bg-slate-950 border border-slate-800 p-2.5 text-xs font-mono">
                <div className="flex justify-between text-cyan-300">
                  <span className="uppercase font-bold">{r.run_type}</span>
                  <span>{r.system_id}</span>
                </div>
                <div className="text-[11px] text-slate-400 mt-1 truncate">
                  Metrics: {JSON.stringify(r.metrics)}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
