"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowUpRight,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Compass,
  Download,
  FileCode2,
  Printer,
  ShieldCheck,
  Sigma,
  Sparkles,
  XCircle,
} from "lucide-react";
import { saveVisionHandoff } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { MarkdownProse } from "@/components/MarkdownProse";
import { PlotlyChart } from "@/components/PlotlyChart";

interface UnderstandingPanelProps {
  understanding: any;
  onSelectCategory?: (category: string) => void;
}

export function UnderstandingPanel({ understanding, onSelectCategory }: UnderstandingPanelProps) {
  const [expanded, setExpanded] = useState(true);
  if (!understanding) return null;

  const scene = understanding.scene || {};
  const q = understanding.quantities || {};
  const diagnostics = understanding.diagnostic_confidences || [];
  const hypotheses = understanding.motion_hypotheses || [];
  const laws = understanding.candidate_physical_laws || [];
  const missing = understanding.missing_information || [];

  return (
    <div className="sci-panel p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-cyan-400" />
          <h3 className="text-sm font-semibold text-white">Automatic Experiment Understanding Report</h3>
          {understanding.requires_manual_confirmation ? (
            <span className="rounded-full border border-amber-500/40 bg-amber-950/40 px-2 py-0.5 text-[10px] font-mono text-amber-300">
              AMBIGUOUS — CONFIRMATION RECOMMENDED
            </span>
          ) : (
            <span className="rounded-full border border-emerald-500/40 bg-emerald-950/30 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
              HIGH HYPOTHESIS SEPARATION
            </span>
          )}
        </div>
        <button onClick={() => setExpanded((v) => !v)} className="sci-btn-secondary text-xs py-1 px-2.5">
          {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          {expanded ? "Collapse" : "Expand Report"}
        </button>
      </div>

      <p className="text-xs text-slate-300 leading-relaxed">{understanding.understanding_summary}</p>

      {expanded && (
        <div className="space-y-4">
          {/* Scene & Hypotheses */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="sci-subsurface p-3 space-y-2 text-xs">
              <div className="font-semibold text-cyan-300 uppercase tracking-wider text-[10px]">
                Scene Inventory & Camera Audit
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div>Moving objects: <strong className="text-white font-mono">{scene.moving_object_count ?? 1}</strong></div>
                <div>Stationary zones: <strong className="text-white font-mono">{scene.stationary_region_count ?? 0}</strong></div>
                <div>Camera motion: <strong className="text-white">{scene.camera_motion?.is_camera_moving ? "Shaking / Pan" : "Stable"}</strong></div>
                <div>Impacts detected: <strong className="text-white">{scene.collision_detected ? "Yes" : "None"}</strong></div>
              </div>
              <div className="border-t border-slate-800 pt-2">
                <div className="text-[10px] text-slate-400 uppercase mb-1">Ranked Motion Hypotheses (Click to Override)</div>
                <div className="flex flex-wrap gap-1.5">
                  {hypotheses.map((h: any) => (
                    <button
                      key={h.category}
                      onClick={() => onSelectCategory?.(h.category)}
                      className={`rounded px-2 py-1 text-[11px] font-mono border transition ${
                        h.category === understanding.predicted_category
                          ? "bg-cyan-500/20 border-cyan-500/50 text-cyan-200"
                          : "border-slate-700 text-slate-400 hover:text-white"
                      }`}
                    >
                      {h.label}: {Math.round((h.diagnostic_score || 0) * 100)}%
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Candidate Physical Laws */}
            <div className="sci-subsurface p-3 space-y-2 text-xs">
              <div className="font-semibold text-violet-300 uppercase tracking-wider text-[10px]">
                Candidate Physical Laws & Models to Test
              </div>
              <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1">
                {laws.map((l: any, idx: number) => (
                  <div key={idx} className="border-l-2 border-violet-500/50 pl-2">
                    <div className="font-semibold text-slate-100 text-[11px]">{l.law}</div>
                    <div className="text-[10px] text-slate-400">{l.applicability}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* 4-Column Measurability Audit */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-[11px]">
            <div className="sci-subsurface p-2.5">
              <div className="text-[10px] font-semibold uppercase text-emerald-300 mb-1">Directly Measured</div>
              <ul className="space-y-0.5 text-slate-300 font-mono text-[10px]">
                {(q.directly_measured || []).map((k: string) => <li key={k}>• {k}</li>)}
              </ul>
            </div>
            <div className="sci-subsurface p-2.5">
              <div className="text-[10px] font-semibold uppercase text-cyan-300 mb-1">Differentiated</div>
              <ul className="space-y-0.5 text-slate-300 font-mono text-[10px]">
                {(q.numerically_differentiated || []).map((k: string) => <li key={k}>• {k}</li>)}
              </ul>
            </div>
            <div className="sci-subsurface p-2.5">
              <div className="text-[10px] font-semibold uppercase text-violet-300 mb-1">Estimated / Inferred</div>
              <ul className="space-y-0.5 text-slate-300 font-mono text-[10px]">
                {(q.estimated_or_inferred || []).length > 0
                  ? q.estimated_or_inferred.map((k: string) => <li key={k}>• {k}</li>)
                  : <li className="text-slate-500">None yet</li>}
              </ul>
            </div>
            <div className="sci-subsurface p-2.5">
              <div className="text-[10px] font-semibold uppercase text-rose-300 mb-1">Unavailable</div>
              <ul className="space-y-0.5 text-slate-400 font-mono text-[10px]">
                {(q.unavailable || []).slice(0, 5).map((k: string) => <li key={k}>• {k}</li>)}
              </ul>
            </div>
          </div>

          {/* Missing Information */}
          {missing.length > 0 && (
            <div className="sci-subsurface p-3 space-y-1.5 text-xs">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5" /> Missing Experimental Information Audit
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-[11px]">
                {missing.map((m: any, i: number) => (
                  <div key={i} className="rounded border border-slate-800/80 p-2 bg-slate-950/60">
                    <div className="font-semibold text-white">{m.item}</div>
                    <div className="text-amber-200/80 text-[10px] mt-0.5">Impact: {m.impact}</div>
                    <div className="text-emerald-300/80 text-[10px] mt-0.5">Still valid: {m.can_still_compute}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 8-Stage Diagnostic Confidence Matrix */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                8-Stage Scientific Confidence & Evidence Matrix
              </div>
              <span className="text-[10px] text-slate-500 italic">{understanding.confidence_disclaimer}</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
              {diagnostics.map((d: any) => {
                const sc = d.diagnostic_score;
                const pct = sc != null ? Math.round(sc * 100) : null;
                return (
                  <div key={d.stage} className="sci-subsurface p-2.5 text-[11px] space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-100">{d.label}</span>
                      <span className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                        pct == null ? "bg-slate-800 text-slate-400" : pct >= 70 ? "bg-emerald-950/60 text-emerald-300" : "bg-amber-950/60 text-amber-300"
                      }`}>
                        {pct != null ? `${pct}%` : "PENDING"}
                      </span>
                    </div>
                    <div className="text-[10px] text-slate-300 leading-snug">{d.evidence}</div>
                    <div className="text-[10px] text-slate-500 leading-snug">Limit: {d.limitation}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function HierarchicalMathPanel({ hierMath }: { hierMath: any }) {
  const [openTier, setOpenTier] = useState<number>(1);
  const [stepIdx, setStepIdx] = useState<number>(0);
  if (!hierMath) return null;

  const essential = hierMath.tier_1_essential || [];
  const derived = hierMath.tier_2_derived_quantities || [];
  const complete = hierMath.tier_3_complete_derivation || {};
  const expForm = hierMath.tier_4_experimental_formulation || {};
  const adv = hierMath.tier_5_advanced_and_ai || {};
  const steps = complete.steps || [];
  const curStep = steps[Math.min(stepIdx, Math.max(0, steps.length - 1))];

  const tiers = [
    { id: 1, title: "1. Essential Governing Equations (Concise)" },
    { id: 2, title: "2. Derived Physical Quantities & Units" },
    { id: 3, title: `3. Complete SymPy Mathematical Derivation (${complete.steps?.length || 0} steps)` },
    { id: 4, title: "4. Experimentally Fitted Formulation (Holdout)" },
    { id: 5, title: "5. Extended Drag / Nonlinear & AI-Discovered Equations" },
  ];

  return (
    <div className="sci-panel p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sigma className="h-4 w-4 text-violet-400" />
          <h3 className="text-sm font-semibold text-white">Hierarchical Mathematical Formulation</h3>
        </div>
        <span className="text-[11px] text-slate-400">{hierMath.distinction_note}</span>
      </div>

      <div className="space-y-2">
        {tiers.map((t) => {
          const isOpen = openTier === t.id;
          return (
            <div key={t.id} className="sci-subsurface overflow-hidden">
              <button
                onClick={() => setOpenTier(isOpen ? 0 : t.id)}
                className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-semibold text-slate-100 hover:bg-slate-900/40"
              >
                <span>{t.title}</span>
                {isOpen ? <ChevronUp className="h-4 w-4 text-cyan-400" /> : <ChevronDown className="h-4 w-4 text-slate-400" />}
              </button>

              {isOpen && t.id === 1 && (
                <div className="p-3.5 border-t border-slate-800 space-y-2.5">
                  {essential.map((eq: any, idx: number) => (
                    <div key={idx} className="rounded border border-slate-800/80 p-3 bg-slate-950/60 space-y-1">
                      <div className="text-xs font-semibold text-cyan-300">{eq.title}</div>
                      <MathBlock latex={eq.latex} display />
                      <div className="text-[11px] text-slate-400">{eq.meaning}</div>
                    </div>
                  ))}
                </div>
              )}

              {isOpen && t.id === 2 && (
                <div className="p-3.5 border-t border-slate-800 overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="text-[10px] uppercase text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-1.5 pr-3">Quantity</th>
                        <th className="py-1.5 pr-3">Value</th>
                        <th className="py-1.5 pr-3">Units</th>
                        <th className="py-1.5">Provenance</th>
                      </tr>
                    </thead>
                    <tbody>
                      {derived.map((row: any) => (
                        <tr key={row.key} className="border-b border-slate-900 text-[11px]">
                          <td className="py-1.5 pr-3 font-medium text-slate-200">{row.name}</td>
                          <td className="py-1.5 pr-3 font-mono text-cyan-300">
                            {Array.isArray(row.value) ? `[${row.value.map((x: number) => Number(x).toFixed(3)).join(", ")}]` : String(row.value)}
                            {row.uncertainty != null ? ` +/- ${row.uncertainty}` : ""}
                          </td>
                          <td className="py-1.5 pr-3 font-mono text-slate-400">{row.units}</td>
                          <td className="py-1.5 text-slate-400">{row.status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {isOpen && t.id === 3 && (
                <div className="p-3.5 border-t border-slate-800 space-y-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="text-emerald-300 font-semibold">{complete.source}</span>
                    <span className="text-slate-400">{complete.applicability_note}</span>
                  </div>
                  {(complete.kinetic_energy_latex || complete.lagrangian_latex) && (
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                      {complete.kinetic_energy_latex && (
                        <div className="rounded border border-slate-800 p-2 bg-slate-950/60">
                          <div className="text-[10px] text-slate-400">Kinetic Energy T</div>
                          <MathBlock latex={`T = ${complete.kinetic_energy_latex}`} display />
                        </div>
                      )}
                      {complete.potential_energy_latex && (
                        <div className="rounded border border-slate-800 p-2 bg-slate-950/60">
                          <div className="text-[10px] text-slate-400">Potential Energy V</div>
                          <MathBlock latex={`V = ${complete.potential_energy_latex}`} display />
                        </div>
                      )}
                      {complete.lagrangian_latex && (
                        <div className="rounded border border-slate-800 p-2 bg-slate-950/60">
                          <div className="text-[10px] text-slate-400">Lagrangian L = T - V</div>
                          <MathBlock latex={`\\mathcal{L} = ${complete.lagrangian_latex}`} display />
                        </div>
                      )}
                    </div>
                  )}
                  {curStep && (
                    <div className="rounded border border-violet-500/30 bg-slate-950/70 p-3 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-violet-300">
                          Step {stepIdx + 1}/{steps.length}: {curStep.title}
                        </span>
                        <div className="flex gap-1.5">
                          <button
                            onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
                            disabled={stepIdx === 0}
                            className="sci-btn-secondary py-0.5 px-2 text-[11px] disabled:opacity-40"
                          >
                            <ChevronLeft className="h-3 w-3" /> Prev
                          </button>
                          <button
                            onClick={() => setStepIdx((i) => Math.min(steps.length - 1, i + 1))}
                            disabled={stepIdx >= steps.length - 1}
                            className="sci-btn-secondary py-0.5 px-2 text-[11px] disabled:opacity-40"
                          >
                            Next <ChevronRight className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                      {curStep.latex && <MathBlock latex={curStep.latex} display />}
                      <p className="text-[11px] text-slate-300">{curStep.explanation}</p>
                    </div>
                  )}
                </div>
              )}

              {isOpen && t.id === 4 && (
                <div className="p-3.5 border-t border-slate-800 space-y-2 text-xs">
                  <div className="text-[11px] text-emerald-300">{expForm.provenance}</div>
                  {expForm.equation_latex && <MathBlock latex={expForm.equation_latex} display />}
                  <div className="text-[11px] text-slate-400 font-mono">{expForm.equation_text}</div>
                  {expForm.holdout_val_rmse != null && (
                    <div className="text-[11px] text-slate-300">
                      Unseen 30% Holdout RMSE: <strong className="font-mono text-white">{Number(expForm.holdout_val_rmse).toFixed(4)} {expForm.units}</strong>
                    </div>
                  )}
                </div>
              )}

              {isOpen && t.id === 5 && (
                <div className="p-3.5 border-t border-slate-800 space-y-3 text-xs">
                  {(adv.pcamd_v2_equations || []).length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-[10px] font-semibold uppercase text-emerald-300">PCAMD 2.0 Sparse ODEs</div>
                      {adv.pcamd_v2_equations.map((eq: any, i: number) => (
                        <MathBlock key={i} latex={eq.latex || eq.equation} display />
                      ))}
                    </div>
                  )}
                  {(adv.sindy_equations || []).length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-[10px] font-semibold uppercase text-amber-300">PySINDy Baseline ODEs</div>
                      {adv.sindy_equations.map((eq: any, i: number) => (
                        <MathBlock key={i} latex={eq.latex || eq.equation} display />
                      ))}
                    </div>
                  )}
                  {(adv.pcamd_v2_equations || []).length === 0 && (adv.sindy_equations || []).length === 0 && (
                    <div className="text-[11px] text-slate-400">Run Stage 5 (Model Competition & AI Discovery) to populate sparse regression ODEs.</div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function DiscoveryCompetitionPanel({ physicsRes, analysis }: { physicsRes: any; analysis: any }) {
  const router = useRouter();
  if (!physicsRes) return null;

  const comp = physicsRes.model_competition || {};
  const cmp3 = physicsRes.theory_experiment_ai_comparison || {};
  const coll = analysis?.collision_analysis || {};
  const val = physicsRes.validation || {};

  const bridgeToLab = (route: string) => {
    saveVisionHandoff({
      video_id: physicsRes.video_id,
      system_id: physicsRes.system_id,
      dataset_id: physicsRes.dataset_id,
      is_calibrated: physicsRes.is_calibrated,
      parameters: physicsRes.estimated_parameters,
      initial_conditions: physicsRes.estimated_initial_conditions,
      motion_category: analysis?.motion_classification?.predicted_category,
      pcamd_v2: physicsRes.pcamd_v2,
      model_competition: physicsRes.model_competition,
      theory_experiment_ai_comparison: physicsRes.theory_experiment_ai_comparison,
      experiment_understanding: physicsRes.experiment_understanding,
      markdown_report: physicsRes.markdown_report,
    });
    const qp = new URLSearchParams();
    if (physicsRes.system_id) qp.set("system", physicsRes.system_id);
    if (physicsRes.dataset_id) qp.set("dataset", physicsRes.dataset_id);
    router.push(`${route}?${qp.toString()}`);
  };

  const downloadFile = (content: string, name: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
  };

  const overlay = cmp3.overlay || {};
  const overlayTraces: any[] = [];
  if (overlay.time && overlay.observed) {
    overlayTraces.push({ x: overlay.time, y: overlay.observed, name: "Observed Video Track", mode: "markers", marker: { color: "#e2e8f0", size: 4 } });
  }
  if (overlay.theoretical) {
    overlayTraces.push({ x: overlay.time, y: overlay.theoretical, name: "A. Theoretical Simulation", line: { color: "#22d3ee", width: 2.2 } });
  }
  if (overlay.experimental) {
    overlayTraces.push({ x: overlay.time, y: overlay.experimental, name: "B. Experimental Best Fit", line: { color: "#34d399", dash: "dash", width: 2.2 } });
  }
  if (overlay.pcamd_v2) {
    overlayTraces.push({ x: overlay.time, y: overlay.pcamd_v2, name: "C1. PCAMD 2.0", line: { color: "#a78bfa", width: 2.2 } });
  }
  if (overlay.sindy) {
    overlayTraces.push({ x: overlay.time, y: overlay.sindy, name: "C2. PySINDy", line: { color: "#fbbf24", dash: "dot", width: 1.8 } });
  }

  return (
    <div className="space-y-4">
      {/* Cross-Platform 14-Section Lab Integration */}
      <div className="sci-panel p-4 space-y-2.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
          <Sparkles className="h-4 w-4" />
          Send Video Dataset & Estimated Physics to Any DYNAMIQ Lab
        </div>
        <div className="flex flex-wrap gap-2">
          {[
            ["Math Derivation", "/derivation"],
            ["Physics Simulation", "/simulation"],
            ["Numerical Methods", "/numerical"],
            ["Physics Validation", "/validation"],
            ["AI Discovery", "/discovery"],
            ["PCAMD 2.0 Research", "/pcamd"],
            ["Deep Learning (LNN)", "/deep-learning"],
            ["Model Comparison", "/comparison"],
            ["Experiment Workflow", "/experiments"],
            ["History & Reports", "/history"],
          ].map(([label, path]) => (
            <button key={path} onClick={() => bridgeToLab(path)} className="sci-btn-secondary text-[11px] py-1 px-2.5">
              {label} <ArrowUpRight className="h-3 w-3 text-cyan-400" />
            </button>
          ))}
        </div>
      </div>

      {/* Candidate Model Competition */}
      {comp.models?.length > 0 && (
        <div className="sci-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Award className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-white">Intelligent Physics Model Competition (70/30 Chronological Holdout)</h3>
            </div>
            <span className="text-[11px] text-slate-400">{comp.split_protocol}</span>
          </div>
          <p className="text-xs text-slate-300">{comp.summary}</p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-[10px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 pr-3">Candidate Model</th>
                  <th className="py-1.5 pr-3">Params</th>
                  <th className="py-1.5 pr-3">Train RMSE</th>
                  <th className="py-1.5 pr-3">Holdout Val RMSE</th>
                  <th className="py-1.5 pr-3">Val NRMSE</th>
                  <th className="py-1.5 pr-3">AICc</th>
                  <th className="py-1.5 pr-3">Lag-1 Autocorr</th>
                  <th className="py-1.5 pr-3">Verdict</th>
                  <th className="py-1.5">Evidence / Rejection Reason</th>
                </tr>
              </thead>
              <tbody>
                {comp.models.map((m: any) => (
                  <tr key={m.model_id} className="border-b border-slate-900 text-[11px]">
                    <td className="py-2 pr-3 font-medium text-white">{m.label}</td>
                    <td className="py-2 pr-3 font-mono">{m.num_params}</td>
                    <td className="py-2 pr-3 font-mono">{Number(m.train_rmse).toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono text-cyan-300">{Number(m.val_rmse).toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono">{Number(m.val_nrmse).toFixed(3)}</td>
                    <td className="py-2 pr-3 font-mono">{Number(m.aicc).toFixed(1)}</td>
                    <td className="py-2 pr-3 font-mono">{Number(m.residual_autocorr).toFixed(2)}</td>
                    <td className="py-2 pr-3">
                      <span className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-mono ${
                        m.verdict === "accepted" ? "bg-emerald-950/60 text-emerald-300" : "bg-slate-800 text-slate-400"
                      }`}>
                        {m.verdict === "accepted" ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                        {m.verdict.toUpperCase()}
                      </span>
                    </td>
                    <td className="py-2 text-slate-300">{m.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Theory vs Experiment vs AI Alignment */}
      {cmp3.available && (
        <div className="sci-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">Theory vs Experiment vs AI Equation Discovery</h3>
            <span className="text-[11px] font-mono text-cyan-300">
              Coordinate: {cmp3.coord_compared} | Holdout start: t = {Number(cmp3.holdout_split_time_s || 0).toFixed(2)}s
            </span>
          </div>
          {overlayTraces.length > 1 && (
            <PlotlyChart
              height={290}
              xLabel="time (s)"
              yLabel={cmp3.coord_compared}
              cursorX={cmp3.holdout_split_time_s}
              traces={overlayTraces}
            />
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-[10px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1.5 pr-3">Scientific Pillar</th>
                  <th className="py-1.5 pr-3">Model</th>
                  <th className="py-1.5 pr-3">Complexity</th>
                  <th className="py-1.5 pr-3">Train RMSE</th>
                  <th className="py-1.5 pr-3">Holdout RMSE</th>
                  <th className="py-1.5">Notes</th>
                </tr>
              </thead>
              <tbody>
                {(cmp3.comparison_table || []).map((r: any, idx: number) => (
                  <tr key={idx} className="border-b border-slate-900 text-[11px]">
                    <td className="py-2 pr-3 font-semibold text-cyan-300">{r.pillar}</td>
                    <td className="py-2 pr-3 text-white">{r.model}</td>
                    <td className="py-2 pr-3 font-mono">{r.complexity ?? "—"}</td>
                    <td className="py-2 pr-3 font-mono">{r.train_rmse != null ? Number(r.train_rmse).toFixed(4) : "—"}</td>
                    <td className="py-2 pr-3 font-mono text-emerald-300">{r.holdout_val_rmse != null ? Number(r.holdout_val_rmse).toFixed(4) : "—"}</td>
                    <td className="py-2 text-slate-300">{r.notes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Collision Physics Details if detected */}
      {coll.detected && (
        <div className="sci-panel p-4 space-y-2">
          <div className="text-xs font-semibold text-amber-300">
            Collision & Restitution Physics ({coll.collision_type}, {coll.event_count} impact event(s))
          </div>
          <p className="text-[11px] text-slate-300">{coll.notes}</p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
            {(coll.events || []).map((ev: any, i: number) => (
              <div key={i} className="sci-subsurface p-2.5 text-[11px] space-y-0.5">
                <div className="font-mono text-cyan-300">Impact #{i + 1} @ t={Number(ev.impact_time_s).toFixed(2)}s (frame {ev.impact_frame})</div>
                {ev.coefficient_of_restitution != null && (
                  <div>Restitution e: <strong className="font-mono text-white">{Number(ev.coefficient_of_restitution).toFixed(3)}</strong></div>
                )}
                {ev.fractional_ke_retained != null && (
                  <div>KE retained (e^2): <strong className="font-mono text-emerald-300">{Math.round(ev.fractional_ke_retained * 100)}%</strong></div>
                )}
                <div className="text-[10px] text-slate-400">{ev.momentum_note}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Independent Validation + 20-Section Report Export */}
      <div className="sci-panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-white">
              Scientific Report & Exports {val?.overall_status ? `(Validation: ${String(val.overall_status).toUpperCase()})` : ""}
            </h3>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => downloadFile(physicsRes.markdown_report || "", `dynamiq_${physicsRes.video_id}_report.md`, "text/markdown")}
              className="sci-btn-secondary text-[11px] py-1 px-2.5"
            >
              <Download className="h-3 w-3" /> Markdown (.md)
            </button>
            <button
              onClick={() => downloadFile(JSON.stringify(physicsRes.experiment_config || {}, null, 2), `dynamiq_${physicsRes.video_id}_config.json`, "application/json")}
              className="sci-btn-secondary text-[11px] py-1 px-2.5"
            >
              <FileCode2 className="h-3 w-3" /> Config (.json)
            </button>
            <button onClick={() => window.print()} className="sci-btn-secondary text-[11px] py-1 px-2.5">
              <Printer className="h-3 w-3" /> Print / PDF
            </button>
          </div>
        </div>
        {physicsRes.markdown_report && (
          <div className="sci-subsurface p-4 max-h-[520px] overflow-y-auto">
            <MarkdownProse text={physicsRes.markdown_report} />
          </div>
        )}
      </div>
    </div>
  );
}
