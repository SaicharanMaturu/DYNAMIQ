"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { apiRequest, getDefaultICs, getDefaultParams, peekVisionHandoff, SystemSpec } from "@/lib/api";
import { PhysicsScene3D } from "@/components/PhysicsScene3D";
import { PlotlyChart } from "@/components/PlotlyChart";
import { LearningModePanel } from "@/components/LearningModePanel";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

export default function PhysicsSimulationLabPage() {
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [systemId, setSystemId] = useState<string>("simple_pendulum");
  const [params, setParams] = useState<Record<string, number>>({});
  const [ics, setIcs] = useState<Record<string, number>>({});
  const [integrator, setIntegrator] = useState<string>("rk4");
  const [tEnd, setTEnd] = useState<number>(8);
  const [dt, setDt] = useState<number>(0.02);

  const [enableComparison, setEnableComparison] = useState<boolean>(true);
  const [sim, setSim] = useState<any>(null);
  const [compSim, setCompSim] = useState<any>(null);

  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(true);
  const [speed, setSpeed] = useState<number>(1);
  const [chartTab, setChartTab] = useState<"kinematics" | "phase" | "energy" | "analytical">("kinematics");
  const [selectedConcept, setSelectedConcept] = useState<string | null>(null);
  const [highlightConcept, setHighlightConcept] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const runSim = useCallback(
    async (
      sid: string,
      p: Record<string, number>,
      ic: Record<string, number>,
      integ: string,
      dur: number,
      step: number,
      withOverlay: boolean
    ) => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiRequest("/api/simulation/run", {
          method: "POST",
          body: JSON.stringify({
            system_id: sid,
            parameters: p,
            initial_conditions: ic,
            t_end: dur,
            dt: step,
            integrator: integ,
          }),
        });
        setSim(res);
        setFrameIdx(0);

        if (withOverlay && (sid === "double_pendulum" || sid === "damped_spring_mass" || sid === "projectile")) {
          const pComp = { ...p };
          const icComp = { ...ic };
          if (sid === "double_pendulum") icComp.theta1 = (icComp.theta1 ?? 1.2) + 0.02;
          if (sid === "damped_spring_mass") pComp.c = 0.0;
          if (sid === "projectile") pComp.c_drag = 0.0;
          const cres = await apiRequest("/api/simulation/run", {
            method: "POST",
            body: JSON.stringify({
              system_id: sid,
              parameters: pComp,
              initial_conditions: icComp,
              t_end: dur,
              dt: step,
              integrator: integ,
            }),
          });
          setCompSim(cres);
        } else {
          setCompSim(null);
        }
      } catch (e: any) {
        setError(e.message);
      } finally {
        setLoading(false);
      }
    },
    []
  );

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
          setTEnd(found.default_duration);
          setDt(found.default_dt);
          runSim(found.id, dp, dic, "rk4", found.default_duration, found.default_dt, true);
        }
      })
      .catch((e) => setError(e.message));
  }, [runSim]);

  useEffect(() => {
    if (!playing || !sim?.time?.length) return;
    const ms = Math.max(12, Math.round(((sim.dt || 0.02) * 1000) / speed));
    const timer = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % sim.time.length);
    }, ms);
    return () => window.clearInterval(timer);
  }, [playing, sim, speed]);

  const spec = systems.find((s) => s.id === systemId) || null;

  const handleSelectSystem = (sid: string) => {
    setSystemId(sid);
    const s = systems.find((item) => item.id === sid);
    if (s) {
      const dp = getDefaultParams(s);
      const dic = getDefaultICs(s);
      setParams(dp);
      setIcs(dic);
      setTEnd(s.default_duration);
      setDt(s.default_dt);
      const bestInt = sid === "double_pendulum" ? "dop853" : "rk4";
      setIntegrator(bestInt);
      runSim(sid, dp, dic, bestInt, s.default_duration, s.default_dt, enableComparison);
    }
  };

  // Physics-specific live metrics cleanly computed from backend simulation outputs
  const summaryStats: { label: string; value: string }[] = [];
  if (sim?.states) {
    if (systemId === "projectile") {
      const xs: number[] = sim.states.x || [];
      const ys: number[] = sim.states.y || [];
      const maxH = Math.max(...ys);
      const rng = (xs[xs.length - 1] ?? 0) - (xs[0] ?? 0);
      summaryStats.push(
        { label: "Peak Height", value: `${maxH.toFixed(3)} m` },
        { label: "Horizontal Span", value: `${rng.toFixed(3)} m` },
        { label: "Duration", value: `${sim.duration.toFixed(2)} s` }
      );
    } else if (systemId === "damped_spring_mass") {
      const zeta = (params.c || 0) / (2 * Math.sqrt(Math.max(1e-6, (params.m || 1) * (params.k || 1))));
      const regime = Math.abs(zeta - 1) < 0.04 ? "Critically Damped" : zeta < 1 ? "Underdamped" : "Overdamped";
      summaryStats.push(
        { label: "Damping Regime", value: `${regime} (ζ=${zeta.toFixed(3)})` },
        { label: "Energy Diss.", value: `${(sim.energy.initial_energy - sim.energy.final_energy).toFixed(3)} J` }
      );
    } else if (systemId === "simple_pendulum" || systemId === "spring_mass") {
      const omega0 =
        systemId === "simple_pendulum"
          ? Math.sqrt((params.g || 9.81) / Math.max(0.05, params.l || 1))
          : Math.sqrt((params.k || 1) / Math.max(0.05, params.m || 1));
      summaryStats.push(
        { label: "Natural Freq ω₀", value: `${omega0.toFixed(3)} rad/s` },
        { label: "Max Rel E-Drift", value: Number(sim.energy.max_rel_drift).toExponential(2) }
      );
    } else if (systemId === "double_pendulum") {
      summaryStats.push(
        { label: "Integrator", value: sim.integrator.toUpperCase() },
        { label: "Max Rel E-Drift", value: Number(sim.energy.max_rel_drift).toExponential(2) }
      );
    }
  }

  const stateKeys = sim?.states ? Object.keys(sim.states) : [];
  const primaryPosKey = spec?.coordinates?.[0]?.name || stateKeys[0] || "x";
  const primaryVelKey = spec?.coordinates?.[0]?.vel_name || stateKeys[1] || "vx";
  const primaryAccKey = sim?.accelerations ? Object.keys(sim.accelerations)[0] : "";

  const overlayLabel =
    systemId === "double_pendulum"
      ? "Compare Perturbed IC (theta1 + 0.02 rad Chaos)"
      : systemId === "damped_spring_mass"
        ? "Overlay Undamped Reference (c = 0)"
        : systemId === "projectile"
          ? "Overlay Zero-Drag Vacuum Reference"
          : "";

  const curIdx = sim?.time?.length ? Math.min(frameIdx, sim.time.length - 1) : 0;
  const liveReadout: Record<string, string> = {};
  if (sim?.time?.length) {
    liveReadout["t"] = `${Number(sim.time[curIdx]).toFixed(2)} s`;
    liveReadout[primaryPosKey] = Number(sim.states[primaryPosKey]?.[curIdx] ?? 0).toFixed(3);
    liveReadout[primaryVelKey] = Number(sim.states[primaryVelKey]?.[curIdx] ?? 0).toFixed(3);
    liveReadout["E"] = `${Number(sim.energy.total[curIdx] ?? 0).toFixed(3)} J`;
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Play className="h-5 w-5 text-emerald-400" />
            Interactive Physics Simulation Lab
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time Three.js mechanical rendering synchronized frame-for-frame with SciPy ODE integration and analytical benchmarks.
          </p>
        </div>
        {sim && spec && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Analyze the simulated trajectory, energy balance, and analytical comparison for ${spec.name}.`}
            contextPayload={{ simulation: sim }}
          />
        )}
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left Sidebar: Interactive Parameters & Initial Conditions */}
        <div className="lg:col-span-4 sci-panel p-4 space-y-4">
          <div>
            <label className="block text-[11px] font-medium text-slate-400 mb-1">Mechanical System</label>
            <select value={systemId} onChange={(e) => handleSelectSystem(e.target.value)} className="sci-input w-full text-xs">
              {systems.map((s) => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">Integrator</label>
              <select value={integrator} onChange={(e) => setIntegrator(e.target.value)} className="sci-input w-full text-xs">
                <option value="rk4">RK4</option>
                <option value="verlet">Verlet</option>
                <option value="rk45">RK45</option>
                <option value="dop853">DOP853</option>
                <option value="radau">Radau</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">Duration (s)</label>
              <input type="number" step="0.5" min={0.5} max={40} value={tEnd} onChange={(e) => setTEnd(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
            </div>
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">dt (s)</label>
              <input type="number" step="0.005" min={0.001} max={0.2} value={dt} onChange={(e) => setDt(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
            </div>
          </div>

          {spec && (
            <>
              <div className="space-y-2.5 border-t border-slate-800 pt-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Parameters</div>
                {spec.parameters.map((p) => (
                  <div key={p.name}>
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{p.label} ({p.unit})</span>
                      <span className="font-mono text-cyan-300">{Number(params[p.name] ?? p.default).toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={p.min}
                      max={p.max}
                      step={(p.max - p.min) / 100}
                      value={params[p.name] ?? p.default}
                      onChange={(e) => {
                        const np = { ...params, [p.name]: Number(e.target.value) };
                        setParams(np);
                      }}
                      className="w-full accent-cyan-400"
                    />
                  </div>
                ))}
              </div>

              <div className="space-y-2 border-t border-slate-800 pt-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Initial Conditions</div>
                <div className="grid grid-cols-2 gap-2">
                  {Object.entries(ics).map(([k, v]) => (
                    <div key={k}>
                      <label className="block text-[10px] text-slate-400 mb-0.5 font-mono">{k}(0)</label>
                      <input
                        type="number"
                        step="0.1"
                        value={v}
                        onChange={(e) => setIcs({ ...ics, [k]: Number(e.target.value) })}
                        className="sci-input w-full text-xs font-mono"
                      />
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}

          {overlayLabel && (
            <label className="flex items-center gap-2 text-xs text-slate-300 border-t border-slate-800 pt-3 cursor-pointer">
              <input
                type="checkbox"
                checked={enableComparison}
                onChange={(e) => {
                  const next = e.target.checked;
                  setEnableComparison(next);
                  runSim(systemId, params, ics, integrator, tEnd, dt, next);
                }}
                className="accent-pink-400"
              />
              {overlayLabel}
            </label>
          )}

          <button
            onClick={() => runSim(systemId, params, ics, integrator, tEnd, dt, enableComparison)}
            disabled={loading}
            className="sci-btn-primary w-full justify-center"
          >
            {loading ? "Integrating ODE..." : "Simulate Mechanics"}
          </button>
        </div>

        {/* Right Workspace: 3D Scene, Metrics, Plots, Learning Mode */}
        <div className="lg:col-span-8 space-y-4">
          <div className="sci-panel p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-2">
                {summaryStats.map((st) => (
                  <div key={st.label} className="rounded bg-slate-950 border border-slate-800 px-2.5 py-1 text-xs">
                    <span className="text-slate-400">{st.label}: </span>
                    <strong className="font-mono text-emerald-300">{st.value}</strong>
                  </div>
                ))}
              </div>
              {sim?.stability && (
                <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-mono text-cyan-300">
                  RMSE vs DOP853: {Number(sim.stability.rmse_vs_dop853_ref).toExponential(2)}
                </span>
              )}
            </div>

            <PhysicsScene3D
              systemId={systemId}
              simulation={sim}
              frameIndex={frameIdx}
              height={340}
              highlightConcept={highlightConcept}
              comparisonSim={enableComparison ? compSim : null}
            />

            {/* Playback & Timeline Scrubber */}
            <div className="flex flex-wrap items-center gap-3">
              <button onClick={() => setPlaying((p) => !p)} className="sci-btn-primary">
                {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {playing ? "Pause" : "Play"}
              </button>
              <button
                onClick={() => {
                  setPlaying(false);
                  setFrameIdx(0);
                }}
                className="sci-btn-secondary"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} className="sci-input w-20 text-xs">
                <option value={0.25}>0.25x</option>
                <option value={0.5}>0.5x</option>
                <option value={1}>1x</option>
                <option value={2}>2x</option>
              </select>
              <input
                type="range"
                min={0}
                max={Math.max(0, (sim?.time?.length || 1) - 1)}
                value={curIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setFrameIdx(Number(e.target.value));
                }}
                className="flex-1 accent-emerald-400"
              />
              <span className="text-xs font-mono text-cyan-300">t = {Number(sim?.time?.[curIdx] || 0).toFixed(2)}s</span>
            </div>
          </div>

          {/* Interactive Scientific Plot Tabs */}
          {sim && (
            <div className="sci-panel p-4 space-y-3">
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: "kinematics", label: "Position, Velocity & Acceleration" },
                  { id: "phase", label: "Phase Portrait" },
                  { id: "energy", label: "Energy & Work-Energy" },
                  { id: "analytical", label: "Analytical Comparison" },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setChartTab(tab.id as any)}
                    className={`px-2.5 py-1 rounded text-xs border ${
                      chartTab === tab.id
                        ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                        : "bg-slate-900 border-slate-800 text-slate-400"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {chartTab === "kinematics" && (
                <PlotlyChart
                  title="Position, Velocity, and Acceleration"
                  xLabel="Time (s)"
                  yLabel="Amplitude"
                  height={280}
                  traces={[
                    { x: sim.time, y: sim.states[primaryPosKey] || [], name: `pos (${primaryPosKey})`, line: { color: "#22d3ee", width: 2 } },
                    { x: sim.time, y: sim.states[primaryVelKey] || [], name: `vel (${primaryVelKey})`, line: { color: "#10b981", width: 1.8 } },
                    ...(primaryAccKey
                      ? [{ x: sim.time, y: sim.accelerations[primaryAccKey] || [], name: `acc (${primaryAccKey})`, line: { color: "#a78bfa", width: 1.5, dash: "dot" as const } }]
                      : []),
                    ...(compSim?.states?.[primaryPosKey]
                      ? [{ x: compSim.time, y: compSim.states[primaryPosKey], name: "Comparison Reference", line: { color: "#f472b6", width: 1.5, dash: "dash" as const } }]
                      : []),
                  ]}
                />
              )}

              {chartTab === "phase" && (
                <PlotlyChart
                  title={`Phase-Space Trajectory (${primaryPosKey} vs ${primaryVelKey})`}
                  xLabel={primaryPosKey}
                  yLabel={primaryVelKey}
                  height={280}
                  traces={[
                    { x: sim.states[primaryPosKey] || [], y: sim.states[primaryVelKey] || [], name: "Simulated Phase Orbit", line: { color: "#22d3ee", width: 2 } },
                    ...(compSim?.states?.[primaryPosKey]
                      ? [{ x: compSim.states[primaryPosKey], y: compSim.states[primaryVelKey], name: "Reference Orbit", line: { color: "#f472b6", width: 1.5, dash: "dash" as const } }]
                      : []),
                  ]}
                />
              )}

              {chartTab === "energy" && (
                <PlotlyChart
                  title="Kinetic, Potential & Total Mechanical Energy"
                  xLabel="Time (s)"
                  yLabel="Energy (J)"
                  height={280}
                  traces={[
                    { x: sim.time, y: sim.energy.kinetic, name: "Kinetic Energy T", line: { color: "#10b981", width: 1.8 } },
                    { x: sim.time, y: sim.energy.potential, name: "Potential Energy V", line: { color: "#a78bfa", width: 1.8 } },
                    { x: sim.time, y: sim.energy.total, name: "Total Energy E", line: { color: "#38bdf8", width: 2.2 } },
                  ]}
                />
              )}

              {chartTab === "analytical" && (
                sim.analytical_comparison?.available ? (
                  <div className="space-y-2">
                    <div className="text-xs text-slate-300">
                      {sim.analytical_comparison.is_linear_approximation
                        ? "Linear small-angle harmonic approximation shown (accurate near small oscillations)."
                        : "Closed-form exact analytical solution vs numerical ODE:"}
                      {" "}
                      {Object.entries(sim.analytical_comparison.errors || {}).map(([k, e]: any) => (
                        <span key={k} className="font-mono text-emerald-300 mr-3">
                          {k} RMSE={Number(e.rmse).toExponential(2)}
                        </span>
                      ))}
                    </div>
                    <PlotlyChart
                      title="Numerical vs Analytical Solution"
                      xLabel="Time (s)"
                      yLabel={primaryPosKey}
                      height={260}
                      traces={[
                        { x: sim.time, y: sim.states[primaryPosKey] || [], name: `Numerical (${integrator.toUpperCase()})`, line: { color: "#22d3ee", width: 2 } },
                        {
                          x: sim.time,
                          y: sim.analytical_comparison.series[primaryPosKey] || Object.values(sim.analytical_comparison.series)[0] || [],
                          name: "Analytical",
                          line: { color: "#f59e0b", width: 2, dash: "dash" },
                        },
                      ]}
                    />
                  </div>
                ) : (
                  <p className="text-xs text-slate-400 py-6 text-center">
                    No closed-form analytical solution exists for nonlinear {spec?.name}; high-order DOP853 serves as reference.
                  </p>
                )
              )}
            </div>
          )}

          <LearningModePanel
            systemId={systemId}
            selectedConcept={selectedConcept}
            onSelectConcept={(cid, tag) => {
              setSelectedConcept(cid);
              setHighlightConcept(tag);
            }}
            liveReadout={liveReadout}
          />
        </div>
      </div>
    </div>
  );
}
