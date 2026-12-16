"use client";

import React, { useEffect, useState } from "react";
import { Calculator, ChevronLeft, ChevronRight, Play, RotateCcw } from "lucide-react";
import { apiRequest, getDefaultICs, getDefaultParams, peekVisionHandoff, SystemSpec } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

const SOLVER_COLORS: Record<string, string> = {
  rk4: "#22d3ee",
  verlet: "#10b981",
  rk45: "#a78bfa",
  dop853: "#f59e0b",
  radau: "#f472b6",
};

export default function NumericalMethodsLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [params, setParams] = useState<Record<string, number>>({});
  const [ics, setIcs] = useState<Record<string, number>>({});

  const [dt, setDt] = useState<number>(0.08);
  const [nSteps, setNSteps] = useState<number>(25);
  const [stepIdx, setStepIdx] = useState<number>(0);

  const [rk4Trace, setRk4Trace] = useState<any>(null);
  const [solverComp, setSolverComp] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const qSys = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("system") : null;
    const handoff = peekVisionHandoff();
    apiRequest("/api/library/systems")
      .then((res) => {
        setSystems(res.systems);
        const found = res.systems.find((s: SystemSpec) => s.id === qSys) || res.systems.find((s: SystemSpec) => s.id === "simple_pendulum") || res.systems[0];
        if (found) {
          setSystemId(found.id);
          const dp = getDefaultParams(found);
          const dic = getDefaultICs(found);
          if (handoff && handoff.system_id === found.id) {
            if (handoff.parameters) {
              for (const [k, v] of Object.entries(handoff.parameters)) {
                if (k in dp && typeof v === "number" && Number.isFinite(v)) dp[k] = v;
              }
            }
            if (handoff.initial_conditions) {
              for (const [k, v] of Object.entries(handoff.initial_conditions)) {
                if (k in dic && typeof v === "number" && Number.isFinite(v)) dic[k] = v;
              }
            }
          }
          setParams(dp);
          setIcs(dic);
          runNumericalAnalysis(found.id, dp, dic, 0.08, 25);
        }
      })
      .catch((e) => setError(e.message));
  }, []);

  const runNumericalAnalysis = async (
    sid: string,
    p: Record<string, number>,
    ic: Record<string, number>,
    stepDt: number,
    stepsCount: number
  ) => {
    setLoading(true);
    setError(null);
    try {
      const [traceRes, compRes] = await Promise.all([
        apiRequest("/api/numerical/rk4-trace", {
          method: "POST",
          body: JSON.stringify({
            system_id: sid,
            parameters: p,
            initial_conditions: ic,
            dt: stepDt,
            n_steps: stepsCount,
          }),
        }),
        apiRequest("/api/numerical/compare", {
          method: "POST",
          body: JSON.stringify({
            system_id: sid,
            parameters: p,
            initial_conditions: ic,
            dt: stepDt,
            t_end: Math.max(4.0, stepDt * 60),
          }),
        }),
      ]);
      setRk4Trace(traceRes);
      setSolverComp(compRes);
      setStepIdx(0);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSystemChange = (sid: string) => {
    setSystemId(sid);
    const spec = systems.find((s) => s.id === sid);
    if (spec) {
      const dp = getDefaultParams(spec);
      const dic = getDefaultICs(spec);
      setParams(dp);
      setIcs(dic);
      runNumericalAnalysis(sid, dp, dic, dt, nSteps);
    }
  };

  const steps: any[] = rk4Trace?.steps || [];
  const curStep = steps[stepIdx] || null;
  const primaryState: string = rk4Trace?.state_names?.[0] || "theta";
  const spec = systems.find((s) => s.id === systemId) || null;

  // Build RK4 local slope visualization trace from curStep
  const slopeTraces: any[] = [];
  if (curStep && rk4Trace) {
    const t0 = curStep.t_n;
    const h = curStep.h;
    const y0 = curStep.y_n[primaryState];
    const k1 = curStep.k1[primaryState];
    const yM1 = curStep.y_mid1[primaryState];
    const k2 = curStep.k2[primaryState];
    const yM2 = curStep.y_mid2[primaryState];
    const k3 = curStep.k3[primaryState];
    const yE = curStep.y_end[primaryState];
    const k4 = curStep.k4[primaryState];
    const yNxt = curStep.y_next[primaryState];

    slopeTraces.push(
      { x: [t0, t0 + 0.5 * h], y: [y0, y0 + 0.5 * h * k1], name: "k1 (start slope)", mode: "lines+markers", line: { color: "#22d3ee", width: 2, dash: "dot" } },
      { x: [t0 + 0.5 * h, t0 + h], y: [yM1, yM1 + 0.5 * h * k2], name: "k2 (mid-1 slope)", mode: "lines+markers", line: { color: "#34d399", width: 2, dash: "dash" } },
      { x: [t0 + 0.5 * h, t0 + h], y: [yM2, yM2 + 0.5 * h * k3], name: "k3 (mid-2 slope)", mode: "lines+markers", line: { color: "#a78bfa", width: 2, dash: "dash" } },
      { x: [t0, t0 + h], y: [y0, y0 + h * k4], name: "k4 (end slope)", mode: "lines+markers", line: { color: "#f59e0b", width: 1.5, dash: "dot" } },
      { x: [t0, t0 + h], y: [y0, yNxt], name: "Weighted RK4 Step y_(n+1)", mode: "lines+markers", line: { color: "#ffffff", width: 3 }, marker: { size: 8, color: "#10b981" } },
      { x: [t0 + h], y: [curStep.y_ref[primaryState]], name: "DOP853 Reference", mode: "markers", marker: { size: 10, color: "#f43f5e" } }
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Calculator className="h-5 w-5 text-cyan-400" />
            Numerical Methods & Solver Laboratory
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Inspect second-order to first-order state reduction, advance single RK4 stages (<MathBlock latex="k_1, k_2, k_3, k_4" display={false} />), and benchmark 5 scientific integrators.
          </p>
        </div>
        {solverComp && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Compare the accuracy, energy drift, and suitability of RK4, Velocity Verlet, RK45, DOP853, and Radau for ${solverComp.system_name} at dt=${dt}s.`}
            contextPayload={{ numerical: solverComp }}
          />
        )}
      </div>

      {/* Controls */}
      <div className="sci-panel p-4 flex flex-wrap items-end gap-4">
        <div className="min-w-[220px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">Mechanical System</label>
          <select value={systemId} onChange={(e) => handleSystemChange(e.target.value)} className="sci-input w-full text-xs">
            {systems.map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
        </div>
        <div className="w-40">
          <label className="block text-[11px] text-slate-400 mb-1">Time Step h = dt ({dt.toFixed(3)} s)</label>
          <input
            type="range"
            min={0.01}
            max={0.25}
            step={0.005}
            value={dt}
            onChange={(e) => setDt(Number(e.target.value))}
            className="w-full accent-cyan-400"
          />
        </div>
        <div className="w-28">
          <label className="block text-[11px] text-slate-400 mb-1">RK4 Trace Steps</label>
          <input
            type="number"
            min={5}
            max={80}
            value={nSteps}
            onChange={(e) => setNSteps(Number(e.target.value))}
            className="sci-input w-full text-xs font-mono"
          />
        </div>
        <button
          onClick={() => runNumericalAnalysis(systemId, params, ics, dt, nSteps)}
          disabled={loading}
          className="sci-btn-primary"
        >
          <Play className="h-3.5 w-3.5" />
          {loading ? "Computing..." : "Compute Trace & Compare"}
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {/* 1. First-order reduction panel */}
      {rk4Trace && (
        <div className="sci-panel p-4 space-y-3">
          <h2 className="text-sm font-bold text-white">1. First-Order State-Space Conversion</h2>
          <p className="text-xs text-slate-400">
            Explicit ODE solvers integrate first-order vector systems <MathBlock latex="\dot{\mathbf{z}} = \mathbf{f}(t, \mathbf{z})" display={false} />. Second-order mechanics coordinates are expanded into position and rate states:
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
            {rk4Trace.z_mapping.map((zm: any) => (
              <div key={zm.z_var} className="rounded bg-slate-950 border border-slate-800 px-3 py-2">
                <div className="text-xs font-mono text-cyan-300">
                  <MathBlock latex={`${zm.z_var} = ${zm.state_var.replace("_", "\\_")}`} display={false} />
                </div>
                <div className="text-[10px] text-slate-500 mt-0.5 uppercase">{String(zm.role || "").replace(/_/g, " ")}</div>
              </div>
            ))}
          </div>
          {spec && (
            <div className="rounded bg-slate-900/70 border border-slate-800 px-3 py-2 text-xs text-slate-300 overflow-x-auto">
              <MathBlock latex={String.raw`y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)`} display />
            </div>
          )}
        </div>
      )}

      {/* 2. Interactive Single-Step RK4 Visualizer */}
      {curStep && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-6 sci-panel p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-white">
                2. Single-Step RK4 Inspector (Step {curStep.step + 1} / {steps.length})
              </h2>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => setStepIdx(0)}
                  className="sci-btn-secondary py-1 px-2 text-xs"
                  title="Reset to Step 1"
                >
                  <RotateCcw className="h-3 w-3" />
                </button>
                <button
                  onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
                  disabled={stepIdx === 0}
                  className="sci-btn-secondary py-1 px-2.5 text-xs disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  Step Back
                </button>
                <button
                  onClick={() => setStepIdx((i) => Math.min(steps.length - 1, i + 1))}
                  disabled={stepIdx >= steps.length - 1}
                  className="sci-btn-primary py-1 px-2.5 text-xs disabled:opacity-40"
                >
                  Advance 1 Step
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 text-xs">
              <div className="rounded bg-slate-950 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-500">Time Interval</div>
                <div className="font-mono text-slate-100">{curStep.t_n.toFixed(3)} → {curStep.t_next.toFixed(3)} s</div>
              </div>
              <div className="rounded bg-slate-950 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-500">Weighted Slope ({primaryState})</div>
                <div className="font-mono text-emerald-300">{curStep.weighted_slope[primaryState].toFixed(5)}</div>
              </div>
              <div className="rounded bg-slate-950 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-500">L2 Error vs DOP853</div>
                <div className="font-mono text-amber-300">{curStep.abs_error_l2.toExponential(2)}</div>
              </div>
            </div>

            {/* 4 Intermediate Slope Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {[
                { key: "k1", stateKey: "y_n", label: "k1 = f(t_n, y_n)", color: "border-cyan-500/40" },
                { key: "k2", stateKey: "y_mid1", label: "k2 = f(t_n + h/2, y_n + h*k1/2)", color: "border-emerald-500/40" },
                { key: "k3", stateKey: "y_mid2", label: "k3 = f(t_n + h/2, y_n + h*k2/2)", color: "border-violet-500/40" },
                { key: "k4", stateKey: "y_end", label: "k4 = f(t_n + h, y_n + h*k3)", color: "border-amber-500/40" },
              ].map((st) => (
                <div key={st.key} className={`rounded-md bg-slate-950/90 border ${st.color} p-2.5 space-y-1`}>
                  <div className="text-[11px] font-mono font-semibold text-slate-200">{st.label}</div>
                  <div className="text-[11px] font-mono text-slate-400">
                    Slope: {rk4Trace.state_names.map((sn: string) => `${sn}'=${curStep[st.key][sn].toFixed(4)}`).join(", ")}
                  </div>
                  <div className="text-[10px] font-mono text-slate-500">
                    Eval state: {rk4Trace.state_names.map((sn: string) => `${sn}=${curStep[st.stateKey][sn].toFixed(4)}`).join(", ")}
                  </div>
                </div>
              ))}
            </div>

            <div className="rounded-md bg-emerald-950/20 border border-emerald-500/30 p-3 text-xs font-mono">
              <span className="text-emerald-300 font-semibold">Next State y_(n+1): </span>
              {rk4Trace.state_names.map((sn: string) => `${sn}=${curStep.y_next[sn].toFixed(5)}`).join(" | ")}
            </div>
          </div>

          <div className="lg:col-span-6 sci-panel p-4">
            <PlotlyChart
              title={`RK4 Local Predictor Geometry for ${primaryState} (h = ${curStep.h.toFixed(3)} s)`}
              xLabel="Time (s)"
              yLabel={primaryState}
              height={350}
              traces={slopeTraces}
            />
          </div>
        </div>
      )}

      {/* 3. Multi-Solver Comparison Matrix & Plots */}
      {solverComp && (
        <div className="space-y-4">
          <div className="sci-panel p-4 space-y-3">
            <h2 className="text-sm font-bold text-white">
              3. Multi-Solver Trajectory, Accuracy, Energy Drift & Cost Comparison (h = {solverComp.dt} s)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Integrator</th>
                    <th className="py-2 pr-3">Order / Property</th>
                    <th className="py-2 pr-3">RMSE vs DOP853</th>
                    <th className="py-2 pr-3">Max Energy Drift</th>
                    <th className="py-2 pr-3">CPU (ms)</th>
                    <th className="py-2">Scientific Suitability</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {solverComp.comparisons.map((c: any) => (
                    <tr key={c.integrator} className="hover:bg-slate-900/50">
                      <td className="py-2 pr-3 font-semibold text-white">{c.label}</td>
                      <td className="py-2 pr-3 font-mono text-cyan-300">{c.order}</td>
                      <td className="py-2 pr-3 font-mono text-emerald-300">{Number(c.rmse_vs_dop853).toExponential(2)}</td>
                      <td className="py-2 pr-3 font-mono text-amber-300">{Number(c.max_rel_energy_drift).toExponential(2)}</td>
                      <td className="py-2 pr-3 font-mono text-slate-300">{Number(c.elapsed_ms).toFixed(2)}</td>
                      <td className="py-2 text-slate-400 max-w-md">{c.suitability}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="sci-panel p-3">
              <PlotlyChart
                title={`Solver Trajectory Overlay (${solverComp.primary_coord})`}
                xLabel="Time (s)"
                yLabel={solverComp.primary_coord}
                height={290}
                traces={solverComp.comparisons.map((c: any) => ({
                  x: solverComp.time,
                  y: c.primary_series,
                  name: c.integrator.toUpperCase(),
                  line: { color: SOLVER_COLORS[c.integrator] || "#cbd5e1", width: c.integrator === "dop853" ? 2.5 : 1.7 },
                }))}
              />
            </div>
            <div className="sci-panel p-3">
              <PlotlyChart
                title="Total Mechanical Energy E(t) Across Integrators"
                xLabel="Time (s)"
                yLabel="Total Energy (J)"
                height={290}
                traces={solverComp.comparisons.map((c: any) => ({
                  x: solverComp.time,
                  y: c.total_energy,
                  name: c.integrator.toUpperCase(),
                  line: { color: SOLVER_COLORS[c.integrator] || "#cbd5e1", width: 1.8 },
                }))}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
