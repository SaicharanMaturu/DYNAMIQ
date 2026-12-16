"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, Play, ShieldAlert, XCircle } from "lucide-react";
import { apiRequest, getDefaultICs, getDefaultParams, peekVisionHandoff, SystemSpec } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

const CHECK_METADATA: Record<string, { why: string; threshold: string }> = {
  "Energy Conservation": {
    why: "Conservative autonomous Lagrangians satisfy dE/dt = 0 by Noether's theorem.",
    threshold: "Max rel. drift < 1e-3 (PASS), < 2e-2 (WARN)",
  },
  "Energy Conservation & Work-Energy Balance": {
    why: "When damping or external forcing is present, E is NOT conserved; Delta E must equal non-conservative work W_nc.",
    threshold: "Work-energy rel. residual < 2e-2 (PASS), < 1e-1 (WARN)",
  },
  "Linear Momentum Conservation": {
    why: "Tests translational symmetry along force-free axes and gravitational impulse balance.",
    threshold: "px drift < 1e-6 kg*m/s, py impulse residual < 1e-5",
  },
  "Linear Momentum & Impulse Balance": {
    why: "External anchored spring reaction forces break momentum conservation; checks impulse theorem.",
    threshold: "Impulse residual < 5e-2 N*s",
  },
  "Angular Momentum Conservation": {
    why: "Tests rotational symmetry when net external torque vanishes.",
    threshold: "Rel. drift < 1e-3 (PASS)",
  },
  "Angular Momentum Conservation (L_z)": {
    why: "Torque-free rigid body keeps angular momentum L_z invariant.",
    threshold: "Rel. drift < 1e-3",
  },
  "Angular Momentum Conservation (||L||)": {
    why: "In 3D torque-free Euler dynamics, vector components oscillate in body frame while ||L|| stays conserved.",
    threshold: "Rel. ||L|| drift < 1e-3",
  },
  "Angular Momentum & Torque Impulse": {
    why: "Verifies Change in Angular Momentum equals integrated external/damping torque.",
    threshold: "Rotational impulse residual < 5e-2 N*m*s",
  },
  "Differential Equation Residual": {
    why: "Verifies exact right-hand-side satisfaction ||q_ddot - f(q, q_dot, t)|| and discrete derivative consistency.",
    threshold: "ODE residual < 1e-10 & FD RMSE < 0.25",
  },
  "Dimensional Consistency": {
    why: "All additive terms in Newton/Euler-Lagrange equations must match physical SI units.",
    threshold: "0 heterogeneous dimensional mismatches",
  },
  "Numerical Integration Error & Stability": {
    why: "Benchmarks selected integrator against 8th-order DOP853 reference and analytical closed form.",
    threshold: "Dimensionless omega*dt stability criterion & DOP853 comparison",
  },
};

export default function PhysicsValidationLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [systemId, setSystemId] = useState<string>("damped_spring_mass");
  const [params, setParams] = useState<Record<string, number>>({});
  const [ics, setIcs] = useState<Record<string, number>>({});
  const [integrator, setIntegrator] = useState("rk4");

  const [sim, setSim] = useState<any>(null);
  const [val, setVal] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runValidation = async (sid: string, p: Record<string, number>, ic: Record<string, number>, integ: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiRequest("/api/validation/validate", {
        method: "POST",
        body: JSON.stringify({ system_id: sid, parameters: p, initial_conditions: ic, integrator: integ }),
      });
      setSim(res.simulation);
      setVal(res.validation);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const qSys = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("system") : null;
    const handoff = peekVisionHandoff();
    apiRequest("/api/library/systems")
      .then((res) => {
        setSystems(res.systems);
        const found = res.systems.find((s: SystemSpec) => s.id === qSys) || res.systems.find((s: SystemSpec) => s.id === "damped_spring_mass") || res.systems[0];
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
          runValidation(found.id, dp, dic, found.id === "double_pendulum" ? "dop853" : "rk4");
        }
      })
      .catch((e) => setError(e.message));
  }, []);

  const spec = systems.find((s) => s.id === systemId) || null;
  const handleSelectSys = (sid: string) => {
    setSystemId(sid);
    const s = systems.find((item) => item.id === sid);
    if (s) {
      const dp = getDefaultParams(s);
      const dic = getDefaultICs(s);
      setParams(dp);
      setIcs(dic);
      const bestInt = sid === "double_pendulum" ? "dop853" : "rk4";
      setIntegrator(bestInt);
      runValidation(sid, dp, dic, bestInt);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <CheckCircle2 className="h-5 w-5 text-emerald-400" />
            Independent Physics Validation Lab
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Audits conservation laws (only where assumptions hold), Work-Energy balance, dimensional consistency, ODE residuals, and solver errors.
          </p>
        </div>
        {val && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Explain each physical validation check verdict for ${val.system_name} and why certain laws are marked Not Applicable under its assumptions.`}
            contextPayload={{ simulation: sim, validation: val }}
          />
        )}
      </div>

      {/* Controls */}
      <div className="sci-panel p-4 flex flex-wrap items-end gap-3">
        <div className="min-w-[210px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">System</label>
          <select value={systemId} onChange={(e) => handleSelectSys(e.target.value)} className="sci-input w-full text-xs">
            {systems.map((s) => (
              <option key={s.id} value={s.id}>{s.name}</option>
            ))}
          </select>
        </div>
        <div className="w-28">
          <label className="block text-[11px] text-slate-400 mb-1">Integrator</label>
          <select value={integrator} onChange={(e) => setIntegrator(e.target.value)} className="sci-input w-full text-xs">
            <option value="rk4">RK4</option>
            <option value="verlet">Verlet</option>
            <option value="rk45">RK45</option>
            <option value="dop853">DOP853</option>
            <option value="radau">Radau</option>
          </select>
        </div>
        {spec?.parameters.map((p) => (
          <div key={p.name} className="w-24">
            <label className="block text-[10px] text-slate-400 mb-1">{p.name} ({p.unit})</label>
            <input
              type="number"
              step="any"
              value={params[p.name] ?? p.default}
              onChange={(e) => setParams({ ...params, [p.name]: Number(e.target.value) })}
              className="sci-input w-full text-xs font-mono"
            />
          </div>
        ))}
        <button onClick={() => runValidation(systemId, params, ics, integrator)} disabled={loading} className="sci-btn-primary">
          <Play className="h-3.5 w-3.5" />
          {loading ? "Validating..." : "Run Independent Audit"}
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {val && (
        <div className="space-y-4">
          {/* Overall Status Bar */}
          <div className="sci-panel p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              {val.overall_status === "pass" ? (
                <CheckCircle2 className="h-6 w-6 text-emerald-400" />
              ) : val.overall_status === "warning" ? (
                <ShieldAlert className="h-6 w-6 text-amber-400" />
              ) : (
                <XCircle className="h-6 w-6 text-rose-400" />
              )}
              <div>
                <div className="text-sm font-bold text-white">
                  Validation Verdict: {String(val.overall_status).toUpperCase()} ({val.system_name})
                </div>
                <div className="text-xs text-slate-400">
                  Passed: {val.summary.passed} | Warnings: {val.summary.warnings} | Failed: {val.summary.failed} | Not Applicable (assumptions violated): {val.summary.not_applicable}
                </div>
              </div>
            </div>
          </div>

          {/* Explicit 5-Column Scientific Check Matrix */}
          <div className="sci-panel p-4 overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">What Was Tested</th>
                  <th className="py-2 pr-3">Why & Physical Assumptions</th>
                  <th className="py-2 pr-3">Measured Result</th>
                  <th className="py-2 pr-3">Applicable Threshold</th>
                  <th className="py-2">Verdict</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {val.checks.map((c: any) => {
                  const meta = CHECK_METADATA[c.name] || { why: c.summary, threshold: "Problem-specific tolerance" };
                  const statusClass =
                    c.status === "pass"
                      ? "sci-pill-pass"
                      : c.status === "warning"
                        ? "sci-pill-warn"
                        : c.status === "fail"
                          ? "sci-pill-fail"
                          : "border-[var(--border-subtle)] bg-[var(--bg-surface-2)] text-[var(--text-muted)]";

                  const metricStr = Object.entries(c.metrics || {})
                    .slice(0, 3)
                    .map(([k, v]) => `${k}: ${typeof v === "number" ? (Math.abs(v) < 1e-2 && v !== 0 ? v.toExponential(2) : v.toFixed(4)) : String(v)}`)
                    .join(" | ");

                  return (
                    <tr key={c.name} className="align-top hover:bg-slate-900/40">
                      <td className="py-3 pr-3 font-semibold text-white min-w-[160px]">{c.name}</td>
                      <td className="py-3 pr-3 text-slate-300 max-w-xs">
                        <div>{meta.why}</div>
                        <div className="text-[11px] text-slate-500 mt-1">{c.summary}</div>
                      </td>
                      <td className="py-3 pr-3 font-mono text-[11px] text-cyan-200 max-w-xs">
                        <div>{metricStr || "—"}</div>
                        <div className="text-slate-400 font-sans mt-1">{c.explanation}</div>
                      </td>
                      <td className="py-3 pr-3 text-[11px] font-mono text-slate-400 min-w-[140px]">{meta.threshold}</td>
                      <td className="py-3">
                        <span className={`inline-block rounded border px-2 py-0.5 text-[10px] font-mono uppercase ${statusClass}`}>
                          {c.status.replace("_", " ")}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {sim && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="sci-panel p-3">
                <PlotlyChart
                  title="Energy & Non-Conservative Work Balance"
                  xLabel="Time (s)"
                  yLabel="Energy / Work (J)"
                  height={260}
                  traces={[
                    { x: sim.time, y: sim.energy.total, name: "Total E(t)", line: { color: "#22d3ee", width: 2 } },
                    { x: sim.time, y: sim.energy.non_conservative_work.map((w: number) => sim.energy.initial_energy + w), name: "E(0) + W_nc(t)", line: { color: "#10b981", width: 2, dash: "dash" } },
                  ]}
                />
              </div>
              <div className="sci-panel p-3">
                <PlotlyChart
                  title="Kinetic vs Potential Energy Exchange"
                  xLabel="Time (s)"
                  yLabel="Energy (J)"
                  height={260}
                  traces={[
                    { x: sim.time, y: sim.energy.kinetic, name: "Kinetic T", line: { color: "#10b981", width: 1.8 } },
                    { x: sim.time, y: sim.energy.potential, name: "Potential V", line: { color: "#a78bfa", width: 1.8 } },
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
