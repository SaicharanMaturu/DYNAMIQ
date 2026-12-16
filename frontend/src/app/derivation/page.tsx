"use client";

import React, { useEffect, useState } from "react";
import { ArrowRight, ChevronLeft, ChevronRight, Pause, Play, Sigma } from "lucide-react";
import { apiRequest, getDefaultParams, peekVisionHandoff, SystemSpec, VisualDerivationStep } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PhysicsScene3D } from "@/components/PhysicsScene3D";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

function mapAnimationFocusToHighlight(focus: string): string | null {
  if (focus === "coordinate" || focus === "position") return "position";
  if (focus === "geometry") return "angle";
  if (focus === "kinetic") return "kinetic";
  if (focus === "potential") return "potential";
  if (focus === "equilibrium") return "equilibrium";
  if (focus === "damping" || focus === "ode" || focus === "euler") return "acceleration";
  return null;
}

export default function DerivationLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [params, setParams] = useState<Record<string, number>>({});
  const [deriv, setDeriv] = useState<any>(null);
  const [sim, setSim] = useState<any>(null);

  const [stepIdx, setStepIdx] = useState<number>(0);
  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(true);
  const [modeTab, setModeTab] = useState<"system" | "custom" | "calculus">("system");

  // Custom Lagrangian inputs
  const [customCoords, setCustomCoords] = useState("q");
  const [customT, setCustomT] = useState("1/2 * m * q_dot^2");
  const [customV, setCustomV] = useState("1/2 * k * q^2 + 1/4 * beta * q^4");
  const [customForces, setCustomForces] = useState("0");
  const [customRes, setCustomRes] = useState<any>(null);
  const [customStepIdx, setCustomStepIdx] = useState<number>(0);

  // Symbolic Calculus inputs
  const [calcExpr, setCalcExpr] = useState("1/2 * m * l^2 * theta_dot^2 - m * g * l * (1 - cos(theta))");
  const [calcOp, setCalcOp] = useState<"differentiate" | "integrate" | "simplify" | "expand">("differentiate");
  const [calcVar, setCalcVar] = useState("theta");
  const [calcRes, setCalcRes] = useState<any>(null);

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
          if (handoff && handoff.system_id === found.id && handoff.parameters) {
            for (const [k, v] of Object.entries(handoff.parameters)) {
              if (k in dp && typeof v === "number" && Number.isFinite(v)) dp[k] = v;
            }
          }
          setParams(dp);
          runSystemDerivation(found.id, dp);
        }
      })
      .catch((e) => setError(e.message));
  }, []);

  const runSystemDerivation = async (sid: string, p: Record<string, number>) => {
    setLoading(true);
    setError(null);
    try {
      const [dRes, sRes] = await Promise.all([
        apiRequest("/api/derivation/derive", {
          method: "POST",
          body: JSON.stringify({ system_id: sid, parameters: p }),
        }),
        apiRequest("/api/simulation/run", {
          method: "POST",
          body: JSON.stringify({ system_id: sid, parameters: p, integrator: sid === "double_pendulum" ? "dop853" : "rk4" }),
        }),
      ]);
      setDeriv(dRes);
      setSim(sRes);
      setStepIdx(0);
      setFrameIdx(0);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!playing || !sim?.time?.length) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % sim.time.length);
    }, 30);
    return () => window.clearInterval(id);
  }, [playing, sim]);

  const handleSystemChange = (newId: string) => {
    setSystemId(newId);
    const spec = systems.find((s) => s.id === newId);
    if (spec) {
      const dp = getDefaultParams(spec);
      setParams(dp);
      runSystemDerivation(newId, dp);
    }
  };

  const handleCustomDerive = async () => {
    setLoading(true);
    setError(null);
    try {
      const coords = customCoords.split(",").map((c) => c.trim()).filter(Boolean);
      const qncMap: Record<string, string> = {};
      if (coords[0] && customForces.trim()) qncMap[coords[0]] = customForces.trim();
      const res = await apiRequest("/api/derivation/custom", {
        method: "POST",
        body: JSON.stringify({
          coordinates: coords,
          kinetic_energy: customT,
          potential_energy: customV,
          generalized_forces: qncMap,
        }),
      });
      setCustomRes(res);
      setCustomStepIdx(0);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCalculus = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest("/api/derivation/calculus", {
        method: "POST",
        body: JSON.stringify({ expression: calcExpr, operation: calcOp, variable: calcVar }),
      });
      setCalcRes(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const visualSteps: VisualDerivationStep[] = deriv?.visual_steps || [];
  const activeStep: VisualDerivationStep | null = visualSteps[stepIdx] || null;
  const spec = systems.find((s) => s.id === systemId) || null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Sigma className="h-5 w-5 text-cyan-400" />
            Mathematical Derivation Visualizer (SymPy)
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Step through genuine computer-algebra Lagrangian & Euler-Lagrange derivations synchronized with mechanical motion highlights.
          </p>
        </div>
        {deriv && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Walk me through step-by-step how the Euler-Lagrange equation gives the governing ODE for ${deriv.system_name}.`}
            contextPayload={{ derivation: deriv }}
          />
        )}
      </div>

      {/* Mode tabs */}
      <div className="flex flex-wrap gap-2">
        {[
          { id: "system", label: "Visual System Derivation" },
          { id: "custom", label: "Custom Lagrangian Builder" },
          { id: "calculus", label: "SymPy Symbolic Calculus Workbench" },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => {
              setModeTab(t.id as any);
              setError(null);
            }}
            className={`px-3 py-1.5 rounded-md text-xs font-medium border transition-colors ${
              modeTab === t.id
                ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {modeTab === "system" && (
        <div className="space-y-5">
          {/* System & Numeric Parameters Selector */}
          <div className="sci-panel p-4 flex flex-wrap items-end gap-4">
            <div className="min-w-[230px] flex-1">
              <label className="block text-[11px] font-medium text-slate-400 mb-1">Mechanical System</label>
              <select
                value={systemId}
                onChange={(e) => handleSystemChange(e.target.value)}
                className="sci-input w-full text-xs"
              >
                {systems.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name} ({s.dof} DoF)
                  </option>
                ))}
              </select>
            </div>
            {spec?.parameters.map((p) => (
              <div key={p.name} className="w-28">
                <label className="block text-[11px] text-slate-400 mb-1">
                  {p.name} ({p.unit})
                </label>
                <input
                  type="number"
                  step="any"
                  value={params[p.name] ?? p.default}
                  onChange={(e) => setParams({ ...params, [p.name]: Number(e.target.value) })}
                  className="sci-input w-full text-xs font-mono"
                />
              </div>
            ))}
            <button onClick={() => runSystemDerivation(systemId, params)} disabled={loading} className="sci-btn-primary">
              {loading ? "Deriving..." : "Re-Derive Symbolically"}
            </button>
          </div>

          {visualSteps.length > 0 && activeStep && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* Step-by-Step Interactive Derivation Stage */}
              <div className="lg:col-span-7 sci-panel p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded bg-cyan-500/15 border border-cyan-500/40 px-2.5 py-0.5 text-xs font-mono text-cyan-300">
                    Step {activeStep.step} of {visualSteps.length}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
                      disabled={stepIdx === 0}
                      className="sci-btn-secondary py-1 px-2.5 disabled:opacity-40"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                      Previous
                    </button>
                    <button
                      onClick={() => setStepIdx((i) => Math.min(visualSteps.length - 1, i + 1))}
                      disabled={stepIdx === visualSteps.length - 1}
                      className="sci-btn-primary py-1 px-2.5 disabled:opacity-40"
                    >
                      Next
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Step Timeline Pills */}
                <div className="flex flex-wrap gap-1.5">
                  {visualSteps.map((vs, idx) => (
                    <button
                      key={vs.step}
                      onClick={() => setStepIdx(idx)}
                      className={`px-2 py-1 rounded text-[11px] font-medium border transition-colors ${
                        idx === stepIdx
                          ? "bg-emerald-500/20 border-emerald-400 text-emerald-200"
                          : idx < stepIdx
                            ? "bg-slate-800/70 border-slate-700 text-slate-300"
                            : "bg-slate-950 border-slate-800 text-slate-500 hover:text-slate-300"
                      }`}
                    >
                      {vs.step}. {vs.title}
                    </button>
                  ))}
                </div>

                <h2 className="text-base font-bold text-white">{activeStep.title}</h2>

                {/* Before -> Operation -> Result Visual Algebra */}
                <div className="space-y-2.5">
                  <div className="rounded-md border border-slate-800 bg-slate-950/70 p-3">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                      Previous Expression
                    </div>
                    <div className="overflow-x-auto text-slate-300">
                      <MathBlock latex={activeStep.previous_latex} display />
                    </div>
                  </div>

                  <div className="flex items-center gap-2 rounded-md border border-violet-500/30 bg-violet-500/10 px-3 py-2 text-xs text-violet-200">
                    <ArrowRight className="h-4 w-4 text-violet-400 shrink-0" />
                    <span>
                      <strong>SymPy Operation:</strong> {activeStep.operation}
                    </span>
                  </div>

                  <div className="rounded-md border border-emerald-500/40 bg-emerald-950/20 p-3">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-emerald-400 mb-1">
                      Resulting Expression
                    </div>
                    <div className="overflow-x-auto text-white">
                      <MathBlock latex={activeStep.result_latex} display />
                    </div>
                  </div>
                </div>

                {/* Plain English & Physical Interpretation */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
                  <div className="rounded-md bg-slate-900/70 border border-slate-800 p-3">
                    <div className="text-[11px] font-semibold text-cyan-300 mb-1">Explanation</div>
                    <p className="text-xs text-slate-200 leading-relaxed">{activeStep.plain_english}</p>
                  </div>
                  <div className="rounded-md bg-slate-900/70 border border-slate-800 p-3">
                    <div className="text-[11px] font-semibold text-amber-300 mb-1">Physical Interpretation</div>
                    <p className="text-xs text-slate-300 leading-relaxed">{activeStep.physical_interpretation}</p>
                  </div>
                </div>

                {/* Highlighted Variables */}
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <span className="text-[11px] text-slate-400">Active Variables:</span>
                  {activeStep.highlighted_variables.map((hv, idx) => (
                    <span
                      key={idx}
                      className="rounded border border-cyan-500/30 bg-slate-950 px-2 py-0.5 text-xs text-cyan-200"
                    >
                      <MathBlock latex={hv} display={false} />
                    </span>
                  ))}
                </div>
              </div>

              {/* Synchronized 3D Animation + Numeric Parameter Substitution */}
              <div className="lg:col-span-5 space-y-4">
                <div className="sci-panel p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      Synchronized Mechanical Scene
                    </span>
                    <button onClick={() => setPlaying((p) => !p)} className="sci-btn-secondary py-1 px-2 text-xs">
                      {playing ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                      {playing ? "Pause" : "Play"}
                    </button>
                  </div>
                  <PhysicsScene3D
                    systemId={systemId}
                    simulation={sim}
                    frameIndex={frameIdx}
                    height={300}
                    highlightConcept={mapAnimationFocusToHighlight(activeStep.animation_focus)}
                  />
                  <div className="text-[11px] text-slate-400">
                    Visual focus synchronized with step: <code className="text-cyan-300">{activeStep.animation_focus}</code>
                  </div>
                </div>

                {deriv?.numeric_equations?.length > 0 && (
                  <div className="sci-panel p-4 space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      Substituted Numerical Governing ODE(s)
                    </h3>
                    {deriv.numeric_equations.map((eq: any, i: number) => (
                      <div key={i} className="rounded bg-slate-950/80 border border-slate-800 p-2.5 overflow-x-auto">
                        <MathBlock latex={eq.latex} display />
                      </div>
                    ))}
                  </div>
                )}

                {deriv?.linearized_equations?.length > 0 && (
                  <div className="sci-panel p-4 space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      SymPy Small-Angle / Equilibrium Linearization
                    </h3>
                    {deriv.linearized_equations.map((eq: any, i: number) => (
                      <div key={i} className="rounded bg-slate-950/80 border border-slate-800 p-2.5 overflow-x-auto">
                        <MathBlock latex={eq.latex} display />
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {modeTab === "custom" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-5 sci-panel p-4 space-y-3">
            <h2 className="text-sm font-bold text-white">Custom Euler-Lagrange Builder</h2>
            <p className="text-xs text-slate-400">
              Supply symbolic kinetic energy <MathBlock latex="T" display={false} /> and potential energy <MathBlock latex="V" display={false} /> in SymPy syntax (use <code className="text-cyan-300">q_dot</code> for time derivatives).
            </p>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Generalized Coordinates (comma-separated)</label>
              <input value={customCoords} onChange={(e) => setCustomCoords(e.target.value)} className="sci-input w-full text-xs font-mono" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Kinetic Energy T</label>
              <input value={customT} onChange={(e) => setCustomT(e.target.value)} className="sci-input w-full text-xs font-mono" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Potential Energy V</label>
              <input value={customV} onChange={(e) => setCustomV(e.target.value)} className="sci-input w-full text-xs font-mono" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Generalized Non-Conservative Force Q_nc (first DoF)</label>
              <input value={customForces} onChange={(e) => setCustomForces(e.target.value)} className="sci-input w-full text-xs font-mono" />
            </div>
            <button onClick={handleCustomDerive} disabled={loading} className="sci-btn-primary w-full justify-center">
              {loading ? "Deriving..." : "Derive Custom Equations"}
            </button>
          </div>

          <div className="lg:col-span-7 sci-panel p-4 space-y-4">
            {!customRes ? (
              <p className="text-xs text-slate-400 py-8 text-center">
                Enter custom expressions (e.g., Duffing oscillator <code className="text-cyan-300">1/2*k*q^2 + 1/4*beta*q^4</code>) and click Derive.
              </p>
            ) : (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {(customRes.visual_steps || []).map((vs: VisualDerivationStep, idx: number) => (
                    <button
                      key={vs.step}
                      onClick={() => setCustomStepIdx(idx)}
                      className={`px-2.5 py-1 rounded text-xs border ${
                        idx === customStepIdx
                          ? "bg-emerald-500/20 border-emerald-400 text-emerald-200"
                          : "bg-slate-900 border-slate-800 text-slate-400"
                      }`}
                    >
                      Step {vs.step}: {vs.title}
                    </button>
                  ))}
                </div>
                {customRes.visual_steps?.[customStepIdx] && (
                  <div className="space-y-3">
                    <div className="rounded bg-slate-950 border border-slate-800 p-3 overflow-x-auto">
                      <MathBlock latex={customRes.visual_steps[customStepIdx].result_latex} display />
                    </div>
                    <p className="text-xs text-slate-300">{customRes.visual_steps[customStepIdx].plain_english}</p>
                  </div>
                )}
                {customRes.governing_equations?.map((g: any, i: number) => (
                  <div key={i} className="rounded bg-emerald-950/20 border border-emerald-500/40 p-3 overflow-x-auto">
                    <MathBlock latex={g.explicit_latex} display />
                  </div>
                ))}
              </>
            )}
          </div>
        </div>
      )}

      {modeTab === "calculus" && (
        <div className="sci-panel p-4 space-y-4 max-w-3xl">
          <h2 className="text-sm font-bold text-white">SymPy Symbolic Calculus Operations</h2>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <div className="md:col-span-2">
              <label className="block text-[11px] text-slate-400 mb-1">Expression</label>
              <input value={calcExpr} onChange={(e) => setCalcExpr(e.target.value)} className="sci-input w-full text-xs font-mono" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Operation</label>
              <select value={calcOp} onChange={(e) => setCalcOp(e.target.value as any)} className="sci-input w-full text-xs">
                <option value="differentiate">Differentiate</option>
                <option value="integrate">Integrate</option>
                <option value="simplify">Simplify</option>
                <option value="expand">Expand</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Variable</label>
              <input value={calcVar} onChange={(e) => setCalcVar(e.target.value)} className="sci-input w-full text-xs font-mono" />
            </div>
          </div>
          <button onClick={handleCalculus} disabled={loading} className="sci-btn-primary">
            Execute Symbolic Operation
          </button>
          {calcRes && (
            <div className="sci-answer-surface p-4 space-y-2.5">
              <div className="sci-eyebrow">SymPy Result ({calcRes.operation})</div>
              <div className="sci-subsurface p-3 overflow-x-auto">
                <MathBlock latex={calcRes.equation_latex || calcRes.result_latex || String(calcRes.result_expr || "")} display />
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
                <span style={{ color: "var(--text-muted)" }}>SymPy Expression:</span>
                <code className="text-cyan-400">{calcRes.result_expr}</code>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
