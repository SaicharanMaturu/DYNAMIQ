"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { FlaskConical, Play } from "lucide-react";
import { apiRequest, mergeLocalDatasets, peekVisionHandoff, saveLocalExperiment, SystemSpec } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { MarkdownProse } from "@/components/MarkdownProse";
import { PhysicsScene3D } from "@/components/PhysicsScene3D";
import { PlotlyChart } from "@/components/PlotlyChart";

export default function ExperimentDashboardPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);

  const [title, setTitle] = useState("Simple Pendulum Discovery Run");
  const [systemId, setSystemId] = useState("simple_pendulum");
  const [datasetId, setDatasetId] = useState("");
  const [integrator, setIntegrator] = useState("rk4");
  const [discoveryMethod, setDiscoveryMethod] = useState("pcamd_v2");
  const [noiseStd, setNoiseStd] = useState(0.01);

  const [workflow, setWorkflow] = useState<any>(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const sp = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
    const qSys = sp ? sp.get("system") : null;
    const qDs = sp ? sp.get("dataset") : null;
    const handoff = peekVisionHandoff();
    Promise.all([apiRequest("/api/library/systems"), apiRequest("/api/datasets")])
      .then(([sRes, dRes]) => {
        setSystems(sRes.systems);
        const merged = mergeLocalDatasets(dRes.datasets || []);
        setDatasets(merged);
        const targetSys = qSys || handoff?.system_id;
        if (targetSys && sRes.systems.some((s: SystemSpec) => s.id === targetSys)) {
          setSystemId(targetSys);
          const sObj = sRes.systems.find((s: SystemSpec) => s.id === targetSys);
          if (sObj) setTitle(`${sObj.name} Video Discovery Pipeline`);
        }
        const targetDs = qDs || handoff?.dataset_id;
        if (targetDs && merged.some((d: any) => d.id === targetDs)) {
          setDatasetId(targetDs);
        }
      })
      .catch((e) => setError(e.message));
  }, []);

  const runFullWorkflow = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest("/api/experiments/run-workflow", {
        method: "POST",
        body: JSON.stringify({
          title,
          system_id: systemId,
          dataset_id: datasetId || null,
          integrator,
          discovery_method: discoveryMethod,
          noise_std: noiseStd,
          run_assistant_summary: true,
        }),
      });
      setWorkflow(res);
      saveLocalExperiment(
        {
          id: res.experiment_id,
          title: res.title,
          system_id: res.system_id,
          validation_status: res.validation?.overall_status,
          created_at: new Date().toISOString(),
        },
        res.markdown_report ||
          (res.assistant_summary
            ? `# DYNAMIQ Experiment Report (${res.title})\n\n- **Experiment ID:** \`${res.experiment_id}\`\n- **System:** \`${res.system_id}\`\n- **Validation Verdict:** \`${res.validation?.overall_status || "unknown"}\`\n\n${res.assistant_summary}`
            : undefined)
      );
      setFrameIdx(Math.min(20, Math.max(0, (res.simulation?.time?.length || 1) - 1)));
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!workflow?.simulation?.time?.length) return;
    const t = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % workflow.simulation.time.length);
    }, 30);
    return () => window.clearInterval(t);
  }, [workflow]);

  const discoveredEqs =
    workflow?.discovery?.equations ||
    workflow?.discovery?.best_candidate?.equations ||
    workflow?.discovery?.discovered_equations ||
    [];

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-bold text-white flex items-center gap-2">
          <FlaskConical className="h-5 w-5 text-amber-400" />
          Integrated Experiment Workflow Dashboard
        </h1>
        <p className="text-xs text-slate-400 mt-1">
          Execute the complete closed-loop DYNAMIQ pipeline (System or Vision Dataset → SymPy Derivation → ODE Simulation → PCAMD 2.0 / SINDy → Validation → Assistant Report) and save to SQLite history.
        </p>
      </div>

      <div className="sci-panel p-4 grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-3 items-end">
        <div className="lg:col-span-2">
          <label className="block text-[11px] text-slate-400 mb-1">Experiment Title</label>
          <input value={title} onChange={(e) => setTitle(e.target.value)} className="sci-input w-full text-xs" />
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Mechanical System</label>
          <select
            value={systemId}
            onChange={(e) => {
              setSystemId(e.target.value);
              const s = systems.find((item) => item.id === e.target.value);
              if (s) setTitle(`${s.name} Discovery Experiment`);
            }}
            className="sci-input w-full text-xs"
          >
            {systems.map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Source Dataset (Optional Vision)</label>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className="sci-input w-full text-xs">
            <option value="">Generate Synthetic Obs.</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name} ({d.source_type})</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Discovery Engine</label>
          <select value={discoveryMethod} onChange={(e) => setDiscoveryMethod(e.target.value)} className="sci-input w-full text-xs">
            <option value="pcamd_v2">PCAMD 2.0</option>
            <option value="pcamd">PCAMD v1.0</option>
            <option value="sindy">PySINDy STLSQ</option>
          </select>
        </div>
        <button onClick={runFullWorkflow} disabled={loading} className="sci-btn-primary justify-center">
          <Play className="h-3.5 w-3.5" />
          {loading ? "Running Workflow..." : "Execute Full Pipeline"}
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {workflow && (
        <div className="space-y-4">
          <div className="sci-panel p-4 flex flex-wrap items-center justify-between gap-2 border-emerald-500/40">
            <div className="text-sm font-bold text-white">
              Saved Experiment #{workflow.experiment_id}: {workflow.title}
            </div>
            <div className="flex gap-2">
              <Link href={`/assistant?experiment=${workflow.experiment_id}`} className="sci-btn-secondary text-xs">
                Inspect in Scientific Assistant
              </Link>
              <Link href="/history" className="sci-btn-secondary text-xs">
                View History & Export Report
              </Link>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-5 sci-panel p-4 space-y-3">
              <div className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                1. Derived & Discovered Governing Laws
              </div>
              <div className="space-y-1.5 min-w-0">
                <div className="text-[11px] text-slate-400">SymPy Analytical ODE:</div>
                {workflow.derivation?.governing_equations?.map((g: any, i: number) => (
                  <div key={i} className="rounded bg-slate-950 border border-slate-800 px-2.5 py-2 min-w-0">
                    <MathBlock latex={g.explicit_latex || g.latex} display />
                  </div>
                ))}
                <div className="text-[11px] text-emerald-300 pt-1">AI Discovered ODE ({discoveryMethod}):</div>
                {discoveredEqs.map((eq: any, i: number) => (
                  <div key={i} className="rounded bg-emerald-950/20 border border-emerald-500/40 px-2.5 py-2 min-w-0">
                    <MathBlock latex={eq.latex || eq.equation} display />
                  </div>
                ))}
              </div>
            </div>

            <div className="lg:col-span-7 sci-panel p-4 space-y-3">
              <PhysicsScene3D
                systemId={workflow.system_id}
                simulation={workflow.simulation}
                frameIndex={frameIdx}
                height={270}
              />
              {workflow.validation && (
                <div className="flex flex-wrap gap-2 text-xs">
                  <span className="rounded bg-slate-950 border border-slate-800 px-2.5 py-1 font-mono text-white">
                    Validation: <strong className="text-emerald-300">{workflow.validation.overall_status.toUpperCase()}</strong>
                  </span>
                  {workflow.validation.checks?.map((c: any) => (
                    <span key={c.name} className="rounded bg-slate-950 border border-slate-800 px-2 py-1 text-[11px] text-slate-300">
                      {c.name}: <strong className="text-cyan-300">{c.status}</strong>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>

          {workflow.simulation && (
            <div className="sci-panel p-3">
              <PlotlyChart
                title="Energy Evolution Across Workflow Run"
                xLabel="Time (s)"
                yLabel="Energy (J)"
                height={230}
                traces={[
                  { x: workflow.simulation.time, y: workflow.simulation.energy.kinetic, name: "Kinetic T", line: { color: "#10b981", width: 1.8 } },
                  { x: workflow.simulation.time, y: workflow.simulation.energy.potential, name: "Potential V", line: { color: "#a78bfa", width: 1.8 } },
                  { x: workflow.simulation.time, y: workflow.simulation.energy.total, name: "Total E", line: { color: "#22d3ee", width: 2 } },
                ]}
              />
            </div>
          )}

          {workflow.assistant_summary && (
            <div className="sci-panel p-4 space-y-2">
              <div className="text-xs font-semibold uppercase tracking-wider text-violet-300">
                Verified Scientific Assistant Summary ({workflow.assistant_mode})
              </div>
              <MarkdownProse text={workflow.assistant_summary} />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
