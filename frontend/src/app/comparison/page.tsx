"use client";

import React, { useEffect, useState } from "react";
import { Play, Sparkles } from "lucide-react";
import { apiRequest, getDefaultICs, getDefaultParams, SystemSpec } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

export default function ExperimentComparisonLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [systemId, setSystemId] = useState("simple_pendulum");
  const [noiseStd, setNoiseStd] = useState(0.01);
  const [includeLnn, setIncludeLnn] = useState(false);

  const [simRes, setSimRes] = useState<any>(null);
  const [compRes, setCompRes] = useState<any>(null);
  const [lnnRes, setLnnRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runComparisonSuite = async (sid: string, noise: number, trainLnnFlag: boolean) => {
    setLoading(true);
    setError(null);
    try {
      const spec = systems.find((s) => s.id === sid);
      const p = spec ? getDefaultParams(spec) : undefined;
      const ic = spec ? getDefaultICs(spec) : undefined;

      const [sOut, dOut] = await Promise.all([
        apiRequest("/api/simulation/run", {
          method: "POST",
          body: JSON.stringify({ system_id: sid, parameters: p, initial_conditions: ic, t_end: 6.0, dt: 0.01, integrator: "dop853" }),
        }),
        apiRequest("/api/discovery/compare", {
          method: "POST",
          body: JSON.stringify({ system_id: sid, parameters: p, initial_conditions: ic, t_end: 6.0, dt: 0.01, noise_std: noise, seed: 42 }),
        }),
      ]);
      setSimRes(sOut);
      setCompRes(dOut);

      if (trainLnnFlag && (sid === "simple_pendulum" || sid === "spring_mass" || sid === "double_pendulum")) {
        const lOut = await apiRequest("/api/deep-learning/lnn/train", {
          method: "POST",
          body: JSON.stringify({ system_id: sid, epochs: 120, n_trajectories: 5, t_end: 4.0, dt: 0.02, seed: 42 }),
        });
        setLnnRes(lOut);
      } else {
        setLnnRes(null);
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    apiRequest("/api/library/systems")
      .then((res) => {
        setSystems(res.systems);
        runComparisonSuite("simple_pendulum", 0.01, false);
      })
      .catch((e) => setError(e.message));
  }, []);

  const primary = compRes?.shared_observation?.primary_coord || "theta";
  const stlsq = compRes?.methods?.pysindy_stlsq;
  const sr3 = compRes?.methods?.pysindy_sr3;
  const pcamd2 = compRes?.methods?.pcamd_v2;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-cyan-400" />
            Experiment Comparison Lab
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Unified side-by-side comparison across Analytical Theory, Numerical ODE Solver, PySINDy STLSQ, PySINDy SR3, PCAMD 2.0, and optional PyTorch LNN.
          </p>
        </div>
        {compRes && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Compare how analytical theory, numerical integration, PySINDy, PCAMD 2.0${lnnRes ? ", and the Lagrangian Neural Network" : ""} agree or diverge for ${systemId}.`}
            contextPayload={{ simulation: simRes, pcamd_v2: pcamd2, discovery: stlsq, deep_learning: lnnRes }}
          />
        )}
      </div>

      <div className="sci-panel p-4 flex flex-wrap items-end gap-4">
        <div className="min-w-[210px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">System</label>
          <select value={systemId} onChange={(e) => setSystemId(e.target.value)} className="sci-input w-full text-xs">
            {systems.filter((s) => s.id !== "euler_rigid_body").map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
        </div>
        <div className="w-36">
          <label className="block text-[11px] text-slate-400 mb-1">Observation Noise ({(noiseStd * 100).toFixed(1)}%)</label>
          <input type="range" min={0} max={0.05} step={0.005} value={noiseStd} onChange={(e) => setNoiseStd(Number(e.target.value))} className="w-full accent-amber-400" />
        </div>
        <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer pb-1.5">
          <input type="checkbox" checked={includeLnn} onChange={(e) => setIncludeLnn(e.target.checked)} className="accent-violet-400" />
          Include PyTorch LNN (slower)
        </label>
        <button onClick={() => runComparisonSuite(systemId, noiseStd, includeLnn)} disabled={loading} className="sci-btn-primary">
          <Play className="h-3.5 w-3.5" />
          {loading ? "Benchmarking All Paradigms..." : "Run Multi-Model Comparison"}
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {compRes && simRes && (
        <div className="space-y-4">
          {/* Quantitative Comparison Table */}
          <div className="sci-panel p-4 overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Model / Paradigm</th>
                  <th className="py-2 pr-3">Discovered / Governing Form</th>
                  <th className="py-2 pr-3">Active Terms</th>
                  <th className="py-2 pr-3">Unseen IC RMSE</th>
                  <th className="py-2">Physical Consistency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                <tr>
                  <td className="py-2.5 pr-3 font-sans font-semibold text-white">DOP853 Numerical Ground Truth</td>
                  <td className="py-2.5 pr-3 text-cyan-300">{compRes.ground_truth_equations.join("; ")}</td>
                  <td className="py-2.5 pr-3">Ref</td>
                  <td className="py-2.5 pr-3 text-emerald-300">0.00e+0</td>
                  <td className="py-2.5 text-emerald-300">E-Drift: {Number(simRes.energy.max_rel_drift).toExponential(2)}</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-3 font-sans font-semibold text-cyan-300">PySINDy STLSQ</td>
                  <td className="py-2.5 pr-3 text-slate-200">{stlsq?.discovered_equations?.map((e: any) => e.equation).join("; ")}</td>
                  <td className="py-2.5 pr-3">{stlsq?.metrics?.total_active_terms}</td>
                  <td className="py-2.5 pr-3">{stlsq?.metrics?.unseen_ic_rollout_rmse?.toExponential(2) ?? "Diverged"}</td>
                  <td className="py-2.5 text-slate-400">Unconstrained</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-3 font-sans font-semibold text-violet-300">PySINDy SR3</td>
                  <td className="py-2.5 pr-3 text-slate-200">{sr3?.discovered_equations?.map((e: any) => e.equation).join("; ")}</td>
                  <td className="py-2.5 pr-3">{sr3?.metrics?.total_active_terms}</td>
                  <td className="py-2.5 pr-3">{sr3?.metrics?.unseen_ic_rollout_rmse?.toExponential(2) ?? "Diverged"}</td>
                  <td className="py-2.5 text-slate-400">Unconstrained</td>
                </tr>
                <tr className="bg-emerald-950/20">
                  <td className="py-2.5 pr-3 font-sans font-semibold text-emerald-300">PCAMD 2.0</td>
                  <td className="py-2.5 pr-3 text-emerald-200">{pcamd2?.equations?.map((e: any) => e.equation).join("; ")}</td>
                  <td className="py-2.5 pr-3">{pcamd2?.selected_summary?.active_terms}</td>
                  <td className="py-2.5 pr-3 text-emerald-300">{pcamd2?.selected_summary?.unseen_ic_rollout_rmse?.toExponential(2) ?? "Diverged"}</td>
                  <td className="py-2.5 text-emerald-300">Score: {Number(pcamd2?.selected_summary?.physical_consistency_score ?? 0).toFixed(2)}</td>
                </tr>
                {lnnRes && (
                  <tr>
                    <td className="py-2.5 pr-3 font-sans font-semibold text-amber-300">Lagrangian Neural Network</td>
                    <td className="py-2.5 pr-3 text-slate-300">Implicit neural scalar L_theta(q, q_dot)</td>
                    <td className="py-2.5 pr-3">{lnnRes.architecture.total_trainable_params} params</td>
                    <td className="py-2.5 pr-3 text-amber-300">{lnnRes.metrics.unseen_ic_full_state_rmse?.toExponential(2) ?? "—"}</td>
                    <td className="py-2.5 text-amber-300">H-Drift: {lnnRes.metrics.learned_hamiltonian_rel_drift?.toExponential(2) ?? "—"}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {/* Trajectory Comparison Overlay */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="sci-panel p-3">
              <PlotlyChart
                title={`Training Horizon Trajectory Overlay (${primary})`}
                xLabel="Time (s)"
                yLabel={primary}
                height={290}
                traces={[
                  { x: simRes.time, y: simRes.states[primary], name: "DOP853 Ground Truth", line: { color: "#ffffff", width: 2.2 } },
                  ...(simRes.analytical_comparison?.available
                    ? [{
                        x: simRes.time,
                        y: simRes.analytical_comparison.series[primary] || Object.values(simRes.analytical_comparison.series)[0],
                        name: simRes.analytical_comparison.is_linear_approximation ? "Analytical (Linear Approx.)" : "Analytical Exact",
                        line: { color: "#f59e0b", width: 1.8, dash: "dot" as const },
                      }]
                    : []),
                  ...(pcamd2?.stage_data?.rollout_q?.[primary]
                    ? [{ x: pcamd2.stage_data.time, y: pcamd2.stage_data.rollout_q[primary], name: "PCAMD 2.0", line: { color: "#10b981", width: 2, dash: "dash" as const } }]
                    : []),
                  ...(stlsq?.trajectories?.discovered_rollout?.[primary]
                    ? [{ x: stlsq.trajectories.time, y: stlsq.trajectories.discovered_rollout[primary], name: "PySINDy STLSQ", line: { color: "#22d3ee", width: 1.6, dash: "dot" as const } }]
                    : []),
                ]}
              />
            </div>

            {pcamd2?.unseen_ic?.available && (
              <div className="sci-panel p-3">
                <PlotlyChart
                  title={`Unseen Initial Condition Generalization (${primary})`}
                  xLabel="Time (s)"
                  yLabel={primary}
                  height={290}
                  traces={[
                    { x: pcamd2.unseen_ic.time, y: pcamd2.unseen_ic.ground_truth[primary], name: "True Unseen IC", line: { color: "#ffffff", width: 2.2 } },
                    ...(pcamd2.unseen_ic.predicted?.[primary]
                      ? [{ x: pcamd2.unseen_ic.time, y: pcamd2.unseen_ic.predicted[primary], name: "PCAMD 2.0", line: { color: "#10b981", width: 2, dash: "dash" as const } }]
                      : []),
                    ...(stlsq?.trajectories?.unseen_discovered_rollout?.[primary]
                      ? [{ x: stlsq.trajectories.unseen_time, y: stlsq.trajectories.unseen_discovered_rollout[primary], name: "PySINDy STLSQ", line: { color: "#22d3ee", width: 1.8, dash: "dot" as const } }]
                      : []),
                  ]}
                />
              </div>
            )}
          </div>

          <div className="sci-panel p-4">
            <div className="text-xs font-semibold text-slate-300 mb-2">PCAMD 2.0 Discovered LaTeX Expression</div>
            <div className="space-y-1.5">
              {pcamd2?.equations?.map((eq: any, i: number) => (
                <div key={i} className="rounded bg-slate-950 border border-emerald-500/40 px-3 py-2">
                  <MathBlock latex={eq.latex} display />
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
