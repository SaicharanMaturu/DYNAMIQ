"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Sparkles, FlaskConical, SlidersHorizontal, ArrowRight } from "lucide-react";
import { apiRequest, SystemSpec } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

export default function AIDiscoveryLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);

  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [datasetId, setDatasetId] = useState<string>("");
  const [noiseStd, setNoiseStd] = useState<number>(0.02);
  const [tEnd, setTEnd] = useState<number>(6.0);
  const [dt, setDt] = useState<number>(0.01);
  const [sindyThreshold, setSindyThreshold] = useState<number>(0.05);
  const [sindyLibrary, setSindyLibrary] = useState<string>("trig_poly");

  const [activeTab, setActiveTab] = useState<"compare" | "parameters">("compare");
  const [compRes, setCompRes] = useState<any>(null);
  const [paramRes, setParamRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const qSys = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("system") : null;
    const qDs = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("dataset") : null;

    Promise.all([apiRequest("/api/library/systems"), apiRequest("/api/datasets")])
      .then(([sysRes, dsRes]) => {
        setSystems(sysRes.systems);
        setDatasets(dsRes.datasets || []);
        const chosenSys = qSys && sysRes.systems.some((s: SystemSpec) => s.id === qSys) ? qSys : "simple_pendulum";
        setSystemId(chosenSys);
        if (qDs) setDatasetId(qDs);
        runFairComparison(chosenSys, qDs || "", 0.02, 6.0, 0.01, 0.05, "trig_poly");
      })
      .catch((e) => setError(e.message));
  }, []);

  const runFairComparison = async (
    sid: string,
    dsId: string,
    noise: number,
    dur: number,
    step: number,
    thresh: number,
    lib: string
  ) => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest("/api/discovery/compare", {
        method: "POST",
        body: JSON.stringify({
          system_id: sid,
          dataset_id: dsId || null,
          noise_std: noise,
          t_end: dur,
          dt: step,
          sindy_threshold: thresh,
          sindy_library_type: lib,
          sindy_poly_degree: 2,
          seed: 42,
        }),
      });
      setCompRes(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const runParamEst = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest("/api/discovery/parameters", {
        method: "POST",
        body: JSON.stringify({
          system_id: systemId,
          dataset_id: datasetId || null,
          t_end: tEnd,
          dt: Math.max(dt, 0.02),
          noise_std: noiseStd,
          seed: 42,
        }),
      });
      setParamRes(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const stlsq = compRes?.methods?.pysindy_stlsq;
  const sr3 = compRes?.methods?.pysindy_sr3;
  const pcamd2 = compRes?.methods?.pcamd_v2;
  const primaryCoord = compRes?.shared_observation?.primary_coord || "theta";

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-amber-400" />
            AI Equation Discovery Visualizer
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Inspect the complete sparse discovery pipeline: noisy motion → adaptive smoothing → candidate matrix <MathBlock latex="\Theta(X)" display={false} /> → PySINDy STLSQ vs SR3 vs PCAMD 2.0 on identical data.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link href={`/pcamd?system=${systemId}`} className="sci-btn-secondary">
            <FlaskConical className="h-3.5 w-3.5 text-emerald-400" />
            Open PCAMD 2.0 Deep Dive
          </Link>
          {pcamd2 && (
            <ExplainWithAssistantButton
              systemId={systemId}
              question={`Compare PySINDy STLSQ, PySINDy SR3, and PCAMD 2.0 discovered equations and unseen-IC generalization for ${systemId}.`}
              contextPayload={{ pcamd_v2: pcamd2, discovery: stlsq }}
            />
          )}
        </div>
      </div>

      {/* Pipeline Bar */}
      <div className="sci-panel p-3 flex flex-wrap items-center gap-2 text-[11px] text-slate-300">
        {[
          "1. Motion Data",
          "2. Noise & Smoothing",
          "3. Derivative Est.",
          "4. Candidate Library Theta(X)",
          "5. Sparse Regression",
          "6. Physics Constraints & Selection",
          "7. Unseen IC Rollout",
        ].map((step, i) => (
          <React.Fragment key={step}>
            <span className="rounded bg-slate-900 border border-slate-800 px-2 py-1 font-medium text-cyan-200">{step}</span>
            {i < 6 && <ArrowRight className="h-3 w-3 text-slate-600" />}
          </React.Fragment>
        ))}
      </div>

      {/* Mode Switch */}
      <div className="flex gap-2">
        <button
          onClick={() => setActiveTab("compare")}
          className={`px-3 py-1.5 rounded text-xs font-medium border ${
            activeTab === "compare" ? "bg-cyan-500/20 border-cyan-400 text-cyan-200" : "bg-slate-900 border-slate-800 text-slate-400"
          }`}
        >
          STLSQ vs SR3 vs PCAMD 2.0 Discovery
        </button>
        <button
          onClick={() => setActiveTab("parameters")}
          className={`px-3 py-1.5 rounded text-xs font-medium border ${
            activeTab === "parameters" ? "bg-cyan-500/20 border-cyan-400 text-cyan-200" : "bg-slate-900 border-slate-800 text-slate-400"
          }`}
        >
          Physical Parameter Estimation (PyTorch + SciPy)
        </button>
      </div>

      {/* Controls */}
      <div className="sci-panel p-4 flex flex-wrap items-end gap-3">
        <div className="min-w-[200px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">Mechanical System</label>
          <select value={systemId} onChange={(e) => setSystemId(e.target.value)} className="sci-input w-full text-xs">
            {systems.filter((s) => s.id !== "euler_rigid_body").map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
        </div>

        <div className="min-w-[200px]">
          <label className="block text-[11px] text-slate-400 mb-1">Observation Source</label>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className="sci-input w-full text-xs">
            <option value="">Synthetic Simulation + Controlled Noise</option>
            {datasets.map((ds) => (
              <option key={ds.id} value={ds.id}>{ds.name} ({ds.source_type})</option>
            ))}
          </select>
        </div>

        <div className="w-32">
          <label className="block text-[11px] text-slate-400 mb-1">Noise Level ({(noiseStd * 100).toFixed(1)}%)</label>
          <input
            type="range"
            min={0}
            max={0.08}
            step={0.005}
            value={noiseStd}
            disabled={!!datasetId}
            onChange={(e) => setNoiseStd(Number(e.target.value))}
            className="w-full accent-amber-400"
          />
        </div>

        <div className="w-24">
          <label className="block text-[11px] text-slate-400 mb-1">SINDy λ</label>
          <input
            type="number"
            step="0.01"
            min={0.005}
            max={1}
            value={sindyThreshold}
            onChange={(e) => setSindyThreshold(Number(e.target.value))}
            className="sci-input w-full text-xs font-mono"
          />
        </div>

        <div className="w-32">
          <label className="block text-[11px] text-slate-400 mb-1">SINDy Library</label>
          <select value={sindyLibrary} onChange={(e) => setSindyLibrary(e.target.value)} className="sci-input w-full text-xs">
            <option value="trig_poly">Trig + Poly</option>
            <option value="polynomial">Polynomial</option>
            <option value="fourier">Fourier</option>
          </select>
        </div>

        {activeTab === "compare" ? (
          <button
            onClick={() => runFairComparison(systemId, datasetId, noiseStd, tEnd, dt, sindyThreshold, sindyLibrary)}
            disabled={loading}
            className="sci-btn-primary"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            {loading ? "Running Discovery..." : "Run Controlled Comparison"}
          </button>
        ) : (
          <button onClick={runParamEst} disabled={loading} className="sci-btn-primary">
            {loading ? "Optimizing..." : "Estimate Parameters"}
          </button>
        )}
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {activeTab === "compare" && compRes && (
        <div className="space-y-5">
          {/* Ground Truth Banner */}
          {compRes.ground_truth_equations?.length > 0 && (
            <div className="rounded-md border border-slate-700 bg-slate-900/70 px-4 py-2.5 text-xs">
              <span className="text-slate-400 font-semibold mr-2">Theoretical Reference:</span>
              {compRes.ground_truth_equations.map((gt: string, i: number) => (
                <code key={i} className="text-cyan-300 font-mono mr-3">{gt}</code>
              ))}
            </div>
          )}

          {/* 3-Method Fair Comparison Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {[
              {
                title: "PySINDy STLSQ Baseline",
                badge: "Iterative Hard-Thresholding",
                border: "border-cyan-500/30",
                eqs: stlsq?.discovered_equations || [],
                derivR2: stlsq?.metrics?.derivative_r2,
                unseenRmse: stlsq?.metrics?.unseen_ic_rollout_rmse,
                bounded: stlsq?.metrics?.unseen_ic_bounded,
                terms: stlsq?.metrics?.total_active_terms,
                extra: `Threshold=${sindyThreshold}, Lib=${sindyLibrary}`,
              },
              {
                title: "PySINDy SR3 Baseline",
                badge: "Relaxed Regularized Regression",
                border: "border-violet-500/30",
                eqs: sr3?.discovered_equations || [],
                derivR2: sr3?.metrics?.derivative_r2,
                unseenRmse: sr3?.metrics?.unseen_ic_rollout_rmse,
                bounded: sr3?.metrics?.unseen_ic_bounded,
                terms: sr3?.metrics?.total_active_terms,
                extra: `L0 Reg Weight=${(sindyThreshold * 0.5).toFixed(3)}`,
              },
              {
                title: "PCAMD 2.0 (Proposed)",
                badge: "Normalized Sparse + Physical Audit",
                border: "border-emerald-500/50",
                eqs: pcamd2?.equations || [],
                derivR2: null,
                unseenRmse: pcamd2?.selected_summary?.unseen_ic_rollout_rmse,
                bounded: pcamd2?.selected_summary?.unseen_ic_bounded,
                terms: pcamd2?.selected_summary?.active_terms,
                extra: `Physics Score=${Number(pcamd2?.selected_summary?.physical_consistency_score ?? 0).toFixed(2)}`,
              },
            ].map((card) => (
              <div key={card.title} className={`sci-panel p-4 space-y-3 min-w-0 ${card.border}`}>
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-sm font-bold text-white">{card.title}</h3>
                  <span className="rounded bg-slate-950 border border-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                    {card.badge}
                  </span>
                </div>
                <div className="space-y-1.5 min-w-0">
                  {card.eqs.map((eq: any, i: number) => (
                    <div key={i} className="rounded bg-slate-950/90 border border-slate-800 px-2.5 py-2 min-w-0">
                      <MathBlock latex={eq.latex || eq.equation} display />
                    </div>
                  ))}
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                  <div className="rounded bg-slate-950 p-2 border border-slate-800">
                    <span className="block text-[10px] text-slate-500">Active Terms</span>
                    <span className="text-slate-100">{card.terms ?? "—"}</span>
                  </div>
                  <div className="rounded bg-slate-950 p-2 border border-slate-800">
                    <span className="block text-[10px] text-slate-500">Unseen IC RMSE</span>
                    <span className={card.bounded ? "text-emerald-300" : "text-rose-400"}>
                      {card.unseenRmse !== null && card.unseenRmse !== undefined
                        ? Number(card.unseenRmse).toExponential(2)
                        : card.bounded === false
                          ? "Diverged"
                          : "—"}
                    </span>
                  </div>
                </div>
                <div className="text-[11px] text-slate-400">{card.extra}</div>
              </div>
            ))}
          </div>

          {/* Interactive Candidate Feature Matrix Theta(X) & Selected/Rejected Terms */}
          {pcamd2 && (
            <div className="sci-panel p-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-white">
                    Candidate Feature Matrix <MathBlock latex="\Theta(X)" display={false} /> & Term Selection Audit
                  </h2>
                  <p className="text-xs text-slate-400">
                    Inspect mechanics-aware basis functions, L2 column norms, normalized importance, and whether each term was selected or pruned.
                  </p>
                </div>
                <span className="rounded border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-300">
                  {pcamd2.library_metadata.filter((m: any) => m.selected).length} selected / {pcamd2.library_metadata.length} candidate features
                </span>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {pcamd2.library_metadata.map((m: any) => (
                  <span
                    key={m.name}
                    className={`rounded px-2 py-1 text-xs font-mono border ${
                      m.selected
                        ? "bg-emerald-500/20 border-emerald-400 text-emerald-200 font-semibold"
                        : "bg-slate-950 border-slate-800 text-slate-500 line-through"
                    }`}
                    title={`Dim: ${m.dim} | ||col||=${Number(m.col_norm_l2).toFixed(2)} | coeff=${m.coefficients.map((c: number) => c.toFixed(4)).join(", ")}`}
                  >
                    {m.name} {m.selected ? `(${m.coefficients.filter((v: number) => Math.abs(v) > 1e-12).map((v: number) => v.toFixed(3)).join(", ")})` : ""}
                  </span>
                ))}
              </div>

              {pcamd2.theta_preview?.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px] font-mono text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-1.5 pr-3">t (s)</th>
                        {pcamd2.feature_names.slice(0, 9).map((fname: string, j: number) => (
                          <th
                            key={fname}
                            className={`py-1.5 pr-3 ${pcamd2.library_metadata[j]?.selected ? "text-emerald-300 font-bold" : ""}`}
                          >
                            {fname}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {pcamd2.theta_preview.map((row: any, rIdx: number) => (
                        <tr key={rIdx} className="hover:bg-slate-900/50">
                          <td className="py-1 pr-3 text-cyan-300">{row.t.toFixed(3)}</td>
                          {row.values.slice(0, 9).map((val: number, j: number) => (
                            <td
                              key={j}
                              className={`py-1 pr-3 ${
                                pcamd2.library_metadata[j]?.selected ? "text-emerald-200" : "text-slate-500"
                              }`}
                            >
                              {val.toFixed(4)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* Plots: Raw/Smoothed & Unseen IC Generalization Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {pcamd2?.stage_data && (
              <div className="sci-panel p-3">
                <PlotlyChart
                  title={`Stage 1-3: Raw Observed Noise vs Smoothed State (${primaryCoord})`}
                  xLabel="Time (s)"
                  yLabel={primaryCoord}
                  height={280}
                  traces={[
                    {
                      x: pcamd2.stage_data.time,
                      y: pcamd2.stage_data.raw_q[primaryCoord] || [],
                      name: "Noisy Observation",
                      mode: "markers",
                      marker: { color: "#64748b", size: 3 },
                    },
                    {
                      x: pcamd2.stage_data.time,
                      y: pcamd2.stage_data.smooth_q[primaryCoord] || [],
                      name: "Adaptive Savitzky-Golay Smoothed",
                      line: { color: "#22d3ee", width: 2 },
                    },
                    ...(pcamd2.stage_data.rollout_q?.[primaryCoord]
                      ? [{
                          x: pcamd2.stage_data.time,
                          y: pcamd2.stage_data.rollout_q[primaryCoord],
                          name: "PCAMD 2.0 Rollout",
                          line: { color: "#10b981", width: 2, dash: "dash" as const },
                        }]
                      : []),
                  ]}
                />
              </div>
            )}

            {pcamd2?.unseen_ic?.available && (
              <div className="sci-panel p-3">
                <PlotlyChart
                  title="Unseen Initial Condition Generalization Rollout"
                  xLabel="Time (s)"
                  yLabel={primaryCoord}
                  height={280}
                  traces={[
                    {
                      x: pcamd2.unseen_ic.time,
                      y: pcamd2.unseen_ic.ground_truth[primaryCoord] || [],
                      name: "True Unseen IC",
                      line: { color: "#ffffff", width: 2.2 },
                    },
                    ...(pcamd2.unseen_ic.predicted?.[primaryCoord]
                      ? [{
                          x: pcamd2.unseen_ic.time,
                          y: pcamd2.unseen_ic.predicted[primaryCoord],
                          name: "PCAMD 2.0",
                          line: { color: "#10b981", width: 2, dash: "dash" as const },
                        }]
                      : []),
                    ...(stlsq?.trajectories?.unseen_discovered_rollout?.[primaryCoord]
                      ? [{
                          x: stlsq.trajectories.unseen_time,
                          y: stlsq.trajectories.unseen_discovered_rollout[primaryCoord],
                          name: "PySINDy STLSQ",
                          line: { color: "#22d3ee", width: 1.8, dash: "dot" as const },
                        }]
                      : []),
                    ...(sr3?.trajectories?.unseen_discovered_rollout?.[primaryCoord]
                      ? [{
                          x: sr3.trajectories.unseen_time,
                          y: sr3.trajectories.unseen_discovered_rollout[primaryCoord],
                          name: "PySINDy SR3",
                          line: { color: "#a78bfa", width: 1.8, dash: "dot" as const },
                        }]
                      : []),
                  ]}
                />
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === "parameters" && (
        <div className="sci-panel p-4 space-y-4">
          {!paramRes ? (
            <p className="text-xs text-slate-400 text-center py-6">
              Click Estimate Parameters above to recover unknown constants (stiffness k, damping c, pendulum length l, gravity g) with SciPy + PyTorch gradient shooting.
            </p>
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-3">Parameter</th>
                      <th className="py-2 pr-3">Ground Truth</th>
                      <th className="py-2 pr-3">SciPy NLLS Estimate</th>
                      <th className="py-2 pr-3">PyTorch Grad Estimate</th>
                      <th className="py-2">Relative Error</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono">
                    {paramRes.parameter_estimates?.map((pe: any) => (
                      <tr key={pe.parameter}>
                        <td className="py-2 pr-3 text-cyan-300 font-bold">{pe.parameter}</td>
                        <td className="py-2 pr-3 text-slate-300">{Number(pe.true_value).toFixed(4)}</td>
                        <td className="py-2 pr-3 text-emerald-300">{Number(pe.estimated_scipy).toFixed(4)}</td>
                        <td className="py-2 pr-3 text-violet-300">
                          {pe.estimated_pytorch !== null && pe.estimated_pytorch !== undefined
                            ? Number(pe.estimated_pytorch).toFixed(4)
                            : "—"}
                        </td>
                        <td className="py-2 text-amber-300">
                          {pe.rel_error_defined === false || Math.abs(Number(pe.true_value)) <= 1e-6
                            ? `N/A (|Δ| = ${Number(pe.abs_error ?? Math.abs(Number(pe.estimated_scipy) - Number(pe.true_value))).toFixed(4)})`
                            : `${Number(pe.rel_error_pct).toFixed(2)}%`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {paramRes.identifiability_note && (
                <div className="rounded bg-slate-950 border border-slate-800 p-3 text-xs text-slate-400">
                  <strong className="text-slate-200">Identifiability Note: </strong>
                  {paramRes.identifiability_note}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
