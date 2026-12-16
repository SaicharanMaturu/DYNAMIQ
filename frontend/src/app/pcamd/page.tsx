"use client";

import React, { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, FlaskConical, Play } from "lucide-react";
import { apiRequest, peekVisionHandoff, SystemSpec } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

const PIPELINE_STAGES = [
  "1. Observation Input",
  "2. Noise Estimation (MAD)",
  "3. Physical-Time Smoothing",
  "4. Mechanics-Aware Library",
  "5. Column & Target Normalization",
  "6. Normalized STLSQ + Pruning",
  "7. Normalized OMP Candidates",
  "8. 5 Physical Constraint Checks",
  "9. Validation Split Ranking",
  "10. Final Refit & Unseen IC",
];

export default function PCAMDResearchLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [datasetId, setDatasetId] = useState<string>("");
  const [noiseStd, setNoiseStd] = useState<number>(0.03);
  const [dt, setDt] = useState<number>(0.01);
  const [tEnd, setTEnd] = useState<number>(6.0);

  // Live ablation flags mirroring PCAMDV2Config
  const [enableNorm, setEnableNorm] = useState(true);
  const [enablePhysTime, setEnablePhysTime] = useState(true);
  const [enableUnitGate, setEnableUnitGate] = useState(true);
  const [enablePhysicsChecks, setEnablePhysicsChecks] = useState(true);
  const [enableValRank, setEnableValRank] = useState(true);
  const [enableOmp, setEnableOmp] = useState(true);
  const [enablePrune, setEnablePrune] = useState(true);

  const [stageIdx, setStageIdx] = useState<number>(0);
  const [res, setRes] = useState<any>(null);
  const [benchmarks, setBenchmarks] = useState<any>(null);
  const [benchSys, setBenchSys] = useState<string>("simple_pendulum");
  const [benchNoise, setBenchNoise] = useState<string>("0.03");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runLivePcamdV2 = async (sid: string, dsIdOverride?: string) => {
    setLoading(true);
    setError(null);
    const useDs = dsIdOverride !== undefined ? dsIdOverride : datasetId;
    try {
      const out = await apiRequest("/api/discovery/pcamd-v2", {
        method: "POST",
        body: JSON.stringify({
          system_id: sid,
          dataset_id: useDs || null,
          t_end: tEnd,
          dt,
          noise_std: noiseStd,
          poly_degree: 3,
          enable_column_normalization: enableNorm,
          enable_physical_time_smoothing: enablePhysTime,
          enable_unit_gating: enableUnitGate,
          enable_physical_constraints: enablePhysicsChecks,
          enable_validation_ranking: enableValRank,
          enable_omp_candidates: enableOmp,
          enable_backward_pruning: enablePrune,
          seed: 42,
        }),
      });
      setRes(out);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const sp = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
    const qSys = sp ? sp.get("system") : null;
    const qDs = sp ? sp.get("dataset") : null;
    const handoff = peekVisionHandoff();
    const effDs = qDs || (handoff?.system_id === qSys ? handoff?.dataset_id || "" : "") || "";
    setDatasetId(effDs);
    Promise.all([apiRequest("/api/library/systems"), apiRequest("/api/research/pcamd-benchmarks")])
      .then(([sysData, benchData]) => {
        setSystems(sysData.systems);
        setBenchmarks(benchData);
        const sid = qSys && sysData.systems.some((s: SystemSpec) => s.id === qSys && s.id !== "euler_rigid_body") ? qSys : "simple_pendulum";
        setSystemId(sid);
        runLivePcamdV2(sid, effDs);
      })
      .catch((e) => setError(e.message));
  }, []);

  const coord0 = res?.coord_names?.[0] || "theta";
  const vel0 = res?.vel_names?.[0] || "omega";
  const acc0 = res?.acc_names?.[0] || "omega_dot";
  const matchedCell = benchmarks?.matched_library_comparison?.[benchSys]?.[benchNoise];
  const nativeCell = benchmarks?.native_pipeline_comparison?.[benchSys]?.[benchNoise];
  const ablationCell = benchmarks?.ablation_study?.[benchSys]?.[benchNoise];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <FlaskConical className="h-5 w-5 text-emerald-400" />
            PCAMD 2.0 Interactive Research Laboratory
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Inspect every implemented stage of Physics-Constrained Adaptive Mechanics Discovery 2.0 alongside empirical v1.0 vs v2.0 five-seed benchmark results.
          </p>
        </div>
        {res && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Explain PCAMD 2.0's column normalization, inferred physical priors, 5 constraint checks, and why its ranking selected this equation for ${systemId}.`}
            contextPayload={{ pcamd_v2: res }}
          />
        )}
      </div>

      {/* Config & Live Ablation Switches */}
      <div className="sci-panel p-4 space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-[200px] flex-1">
            <label className="block text-[11px] text-slate-400 mb-1">System</label>
            <select value={systemId} onChange={(e) => { setSystemId(e.target.value); setDatasetId(""); }} className="sci-input w-full text-xs">
              {systems.filter((s) => s.id !== "euler_rigid_body").map((s) => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </select>
            {datasetId && (
              <div className="mt-1 text-[10px] font-mono text-cyan-300 flex items-center gap-2">
                <span>Using Vision Dataset {datasetId}</span>
                <button onClick={() => setDatasetId("")} className="text-rose-300 hover:underline">Clear</button>
              </div>
            )}
          </div>
          <div className="w-32">
            <label className="block text-[11px] text-slate-400 mb-1">Noise ({(noiseStd * 100).toFixed(1)}%)</label>
            <input type="range" min={0} max={0.08} step={0.005} value={noiseStd} onChange={(e) => setNoiseStd(Number(e.target.value))} className="w-full accent-emerald-400" />
          </div>
          <div className="w-24">
            <label className="block text-[11px] text-slate-400 mb-1">dt (s)</label>
            <input type="number" step="0.01" min={0.005} max={0.1} value={dt} onChange={(e) => setDt(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
          </div>
          <div className="w-24">
            <label className="block text-[11px] text-slate-400 mb-1">Duration (s)</label>
            <input type="number" step="1" min={3} max={15} value={tEnd} onChange={(e) => setTEnd(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
          </div>
          <button onClick={() => runLivePcamdV2(systemId)} disabled={loading} className="sci-btn-primary">
            <Play className="h-3.5 w-3.5" />
            {loading ? "Running PCAMD 2.0..." : "Execute All 10 Stages"}
          </button>
        </div>

        <div className="flex flex-wrap gap-3 pt-2 border-t border-slate-800 text-xs text-slate-300">
          {[
            { label: "L2 Column Normalization", v: enableNorm, set: setEnableNorm },
            { label: "Physical-Time Smoothing", v: enablePhysTime, set: setEnablePhysTime },
            { label: "Unit Gating", v: enableUnitGate, set: setEnableUnitGate },
            { label: "5 Physical Checks", v: enablePhysicsChecks, set: setEnablePhysicsChecks },
            { label: "Validation Split Ranking", v: enableValRank, set: setEnableValRank },
            { label: "OMP Greedy Candidates", v: enableOmp, set: setEnableOmp },
            { label: "Backward Pruning", v: enablePrune, set: setEnablePrune },
          ].map((sw) => (
            <label key={sw.label} className="flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={sw.v} onChange={(e) => sw.set(e.target.checked)} className="accent-cyan-400" />
              {sw.label}
            </label>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {/* 10-Stage Interactive Stepper */}
      {res && (
        <div className="sci-panel p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-white">Interactive Stage-by-Stage Pipeline Inspector</h2>
            <div className="flex gap-1.5">
              <button onClick={() => setStageIdx((s) => Math.max(0, s - 1))} disabled={stageIdx === 0} className="sci-btn-secondary py-1 px-2 text-xs disabled:opacity-40">
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev Stage
              </button>
              <button onClick={() => setStageIdx((s) => Math.min(9, s + 1))} disabled={stageIdx === 9} className="sci-btn-primary py-1 px-2 text-xs disabled:opacity-40">
                Next Stage
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {PIPELINE_STAGES.map((st, idx) => (
              <button
                key={st}
                onClick={() => setStageIdx(idx)}
                className={`px-2 py-1 rounded text-[11px] border ${
                  idx === stageIdx
                    ? "bg-emerald-500/20 border-emerald-400 text-emerald-200 font-semibold"
                    : "bg-slate-950 border-slate-800 text-slate-400 hover:text-slate-200"
                }`}
              >
                {st}
              </button>
            ))}
          </div>

          {/* Stage Details View */}
          {stageIdx <= 2 && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-5 space-y-2.5 text-xs">
                <div className="rounded bg-slate-950 border border-slate-800 p-3 space-y-1">
                  <div className="text-[11px] font-semibold text-cyan-300">Stages 1-3: Observation → MAD Noise → Physical-Time S-G</div>
                  <p className="text-slate-300">
                    Noise estimated blindly from 4th finite differences without knowing the ground truth. Dominant period <code className="text-cyan-300">τ_dom</code> bounds smoothing windows below 0.25 τ_dom so oscillatory peaks stay intact even at coarse dt.
                  </p>
                </div>
                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded bg-slate-950 p-2.5 border border-slate-800">
                    <span className="block text-[10px] text-slate-500">Est. Rel Noise</span>
                    <span className="text-amber-300">{(Number(res.smoothing.est_rel_noise) * 100).toFixed(3)}%</span>
                  </div>
                  <div className="rounded bg-slate-950 p-2.5 border border-slate-800">
                    <span className="block text-[10px] text-slate-500">Dominant Period</span>
                    <span className="text-cyan-300">{Number(res.smoothing.dominant_period).toFixed(3)} s</span>
                  </div>
                  <div className="rounded bg-slate-950 p-2.5 border border-slate-800">
                    <span className="block text-[10px] text-slate-500">Window (pts / s)</span>
                    <span className="text-emerald-300">{res.smoothing.window_pts} pts ({Number(res.smoothing.window_seconds).toFixed(2)}s)</span>
                  </div>
                  <div className="rounded bg-slate-950 p-2.5 border border-slate-800">
                    <span className="block text-[10px] text-slate-500">S-G Poly Order</span>
                    <span className="text-white">{res.smoothing.poly_order}</span>
                  </div>
                </div>
              </div>
              <div className="lg:col-span-7">
                <PlotlyChart
                  title={`Raw Noisy ${coord0} vs Physical-Time Smoothed State & ${acc0}`}
                  xLabel="Time (s)"
                  yLabel="Amplitude"
                  height={250}
                  traces={[
                    { x: res.stage_data.time, y: res.stage_data.raw_q[coord0], name: `Noisy ${coord0}`, mode: "markers", marker: { color: "#64748b", size: 3 } },
                    { x: res.stage_data.time, y: res.stage_data.smooth_q[coord0], name: `Smoothed ${coord0}`, line: { color: "#22d3ee", width: 2 } },
                    { x: res.stage_data.time, y: res.stage_data.estimated_acc[acc0], name: `Est. ${acc0}`, line: { color: "#a78bfa", width: 1.5, dash: "dot" } },
                  ]}
                />
              </div>
            </div>
          )}

          {(stageIdx === 3 || stageIdx === 4 || stageIdx === 5 || stageIdx === 6) && (
            <div className="space-y-3">
              <div className="text-xs text-slate-300">
                <strong className="text-cyan-300">Stages 4-7 Mathematical Formulation:</strong> Transcendental features (<code className="text-cyan-300">sin</code>/<code className="text-cyan-300">cos</code>) are restricted by coordinate dimension (<code className="text-cyan-300">{res.coord_units.join(", ")}</code>) without checking any <code className="text-cyan-300">system_id</code>. STLSQ thresholds dimensionless unit-norm weights <MathBlock latex="|\tilde{w}_j| \ge \lambda" display={false} /> before unbiased OLS refitting, paired with greedy Normalized OMP candidates.
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-1.5 pr-3">Term</th>
                      <th className="py-1.5 pr-3">Dim</th>
                      <th className="py-1.5 pr-3">L2 Col Norm</th>
                      <th className="py-1.5 pr-3">Normalized Weight</th>
                      <th className="py-1.5 pr-3">Physical Coeff</th>
                      <th className="py-1.5">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono">
                    {res.library_metadata.map((m: any) => (
                      <tr key={m.name} className={m.selected ? "bg-emerald-950/20" : ""}>
                        <td className="py-1.5 pr-3 text-slate-100">{m.name}</td>
                        <td className="py-1.5 pr-3 text-slate-400">{m.dim}</td>
                        <td className="py-1.5 pr-3 text-cyan-300">{Number(m.col_norm_l2).toFixed(3)}</td>
                        <td className="py-1.5 pr-3 text-violet-300">{m.normalized_weights.map((v: number) => v.toFixed(4)).join(", ")}</td>
                        <td className="py-1.5 pr-3 text-emerald-300">{m.coefficients.map((v: number) => v.toFixed(4)).join(", ")}</td>
                        <td className="py-1.5">
                          <span className={`px-2 py-0.5 rounded text-[10px] ${m.selected ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-900 text-slate-500"}`}>
                            {m.selected ? "SELECTED" : "PRUNED"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {stageIdx === 7 && (
            <div className="space-y-3">
              <div className="text-xs text-slate-300">
                <strong className="text-emerald-300">Stage 8 Zero-Leakage Inferred Priors & 5 Independent Physical Checks:</strong>{" "}
                Regimes inferred solely from data: <code className="text-cyan-300">dissipation={res.inferred_priors.dissipation_regime}</code>,{" "}
                <code className="text-cyan-300">oscillatory={String(res.inferred_priors.is_oscillatory)}</code>,{" "}
                <code className="text-cyan-300">restoring_corr={res.inferred_priors.restoring_corr?.map((v: number) => v.toFixed(3)).join(", ")}</code>.
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                {Object.entries(res.selected_summary.physical_checks || {}).map(([cname, ck]: any) => (
                  <div key={cname} className="rounded bg-slate-950 border border-slate-800 p-3 space-y-1 text-xs">
                    <div className="flex justify-between items-center">
                      <span className="font-semibold text-white">{cname.replace(/_/g, " ")}</span>
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${ck.passed ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300"}`}>
                        {ck.applicable === false ? "N/A" : ck.passed ? "PASS" : "FAIL"}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400">score={Number(ck.score ?? 1).toFixed(3)} {ck.reason ? `— ${ck.reason}` : ""}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(stageIdx === 8 || stageIdx === 9) && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-1 min-w-0 flex-1">
                  <div className="text-xs text-emerald-300 font-semibold">Stages 9-10: Winner Selected via Causal Validation Rollout</div>
                  <div className="space-y-1 min-w-0">
                    {res.equations.map((eq: any, i: number) => (
                      <div key={i} className="rounded bg-slate-950 border border-emerald-500/40 px-3 py-2 min-w-0">
                        <MathBlock latex={eq.latex} display />
                      </div>
                    ))}
                  </div>
                </div>
                {res.unseen_ic?.available && (
                  <div className="text-xs font-mono rounded bg-slate-950 border border-slate-800 p-3">
                    <div>Train Rollout RMSE: <strong className="text-cyan-300">{res.selected_summary.train_rollout_rmse?.toExponential(2) ?? "—"}</strong></div>
                    <div>Unseen IC Rollout RMSE: <strong className="text-emerald-300">{res.selected_summary.unseen_ic_rollout_rmse?.toExponential(2) ?? "Diverged"}</strong></div>
                    <div>Physics Consistency: <strong className="text-white">{Number(res.selected_summary.physical_consistency_score).toFixed(3)}</strong></div>
                  </div>
                )}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-1.5 pr-3">Rank</th>
                      <th className="py-1.5 pr-3">Candidate Equation</th>
                      <th className="py-1.5 pr-3">Terms</th>
                      <th className="py-1.5 pr-3">Val NRMSE</th>
                      <th className="py-1.5 pr-3">Physics</th>
                      <th className="py-1.5">Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono">
                    {res.candidate_ranking.map((c: any, idx: number) => (
                      <tr key={idx} className={idx === 0 ? "bg-emerald-950/25" : ""}>
                        <td className="py-1.5 pr-3 text-cyan-300">#{idx + 1}</td>
                        <td className="py-1.5 pr-3 text-slate-200">{c.equations.join("; ")}</td>
                        <td className="py-1.5 pr-3">{c.active_terms}</td>
                        <td className="py-1.5 pr-3">{Number(c.rollout_nrmse).toFixed(4)}</td>
                        <td className="py-1.5 pr-3 text-emerald-300">{Number(c.physical_consistency_score).toFixed(2)}</td>
                        <td className="py-1.5 text-white">{Number(c.composite_score).toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Saved PCAMD v1 vs PCAMD 2.0 Empirical Benchmark Explorer */}
      {benchmarks && (
        <div className="sci-panel p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-bold text-white">
                Empirical Benchmark Archive: PCAMD v1.0 vs PCAMD 2.0 vs PySINDy (5 Seeds, Saved Benchmark Suite)
              </h2>
              <p className="text-xs text-slate-400">
                Real archived metrics loaded from <code className="text-cyan-300">pcamd_v2_results.json</code> across {benchmarks.metadata?.seeds?.length || 5} random seeds and {benchmarks.metadata?.noise_levels?.length || 5} noise levels.
              </p>
            </div>
            <div className="flex gap-2">
              <select value={benchSys} onChange={(e) => setBenchSys(e.target.value)} className="sci-input text-xs">
                {(benchmarks.metadata?.systems || ["simple_pendulum", "spring_mass", "damped_spring_mass", "double_pendulum"]).map((s: string) => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </select>
              <select value={benchNoise} onChange={(e) => setBenchNoise(e.target.value)} className="sci-input text-xs font-mono">
                {(benchmarks.metadata?.noise_levels || [0, 0.005, 0.01, 0.03, 0.05]).map((n: number) => (
                  <option key={String(n)} value={String(n)}>noise={n}</option>
                ))}
              </select>
            </div>
          </div>

          {nativeCell && matchedCell && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-1.5 pr-2">Pipeline (Native)</th>
                      <th className="py-1.5 pr-2">Exact Recovery</th>
                      <th className="py-1.5 pr-2">Unseen RMSE (Mean±SD)</th>
                      <th className="py-1.5">Terms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono">
                    {Object.entries(nativeCell).map(([m, vals]: any) => (
                      <tr key={m} className={m === "pcamd_v2_full" ? "bg-emerald-950/20" : ""}>
                        <td className="py-1.5 pr-2 text-slate-100">{m}</td>
                        <td className="py-1.5 pr-2 text-emerald-300">{((vals.exact_support_rate || 0) * 100).toFixed(0)}%</td>
                        <td className="py-1.5 pr-2 text-cyan-300">
                          {vals.unseen_rmse_mean !== null ? `${vals.unseen_rmse_mean.toFixed(4)}±${(vals.unseen_rmse_std || 0).toFixed(4)}` : "Diverged"}
                        </td>
                        <td className="py-1.5 text-slate-300">{Number(vals.active_terms_mean || 0).toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div>
                <PlotlyChart
                  title={`Exact Support Recovery Rate (%) — ${benchSys} @ noise=${benchNoise}`}
                  yLabel="Exact Recovery (%)"
                  height={240}
                  barmode="group"
                  traces={[
                    {
                      type: "bar",
                      x: Object.keys(ablationCell || matchedCell),
                      y: Object.values(ablationCell || matchedCell).map((v: any) => (v.exact_support_rate || 0) * 100),
                      name: "Support Recovery (%)",
                      marker: { color: "#10b981" },
                    },
                  ]}
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
