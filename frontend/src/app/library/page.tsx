"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { BookOpen, Pause, Play, RotateCcw, Sigma, Sparkles, CheckCircle2, Calculator } from "lucide-react";
import {
  apiRequest,
  getDefaultICs,
  getDefaultParams,
  PhysicsDomain,
  SystemSpec,
} from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PlotlyChart } from "@/components/PlotlyChart";
import { PhysicsScene3D } from "@/components/PhysicsScene3D";
import { LearningModePanel } from "@/components/LearningModePanel";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

export default function MechanicsLibraryPage() {
  const [domains, setDomains] = useState<PhysicsDomain[]>([]);
  const [systems, setSystems] = useState<SystemSpec[]>([]);
  const [selectedDomain, setSelectedDomain] = useState<string>("all");
  const [selectedId, setSelectedId] = useState<string>("simple_pendulum");

  const [params, setParams] = useState<Record<string, number>>({});
  const [ics, setIcs] = useState<Record<string, number>>({});
  const [deriv, setDeriv] = useState<any>(null);
  const [sim, setSim] = useState<any>(null);

  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [highlightConcept, setHighlightConcept] = useState<string | null>(null);
  const [selectedConcept, setSelectedConcept] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const qSys = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("system") : null;
    Promise.all([apiRequest("/api/library/domains"), apiRequest("/api/library/systems")])
      .then(([dRes, sRes]) => {
        setDomains(dRes.domains);
        setSystems(sRes.systems);
        const target = sRes.systems.find((s: SystemSpec) => s.id === qSys) || sRes.systems[3] || sRes.systems[0];
        if (target) {
          setSelectedId(target.id);
          setParams(getDefaultParams(target));
          setIcs(getDefaultICs(target));
        }
      })
      .catch((e) => setError(e.message));
  }, []);

  const currentSystem = systems.find((s) => s.id === selectedId) || null;

  const refreshSystemPreview = useCallback(
    async (sysId: string, p: Record<string, number>, ic: Record<string, number>) => {
      setLoading(true);
      setError(null);
      try {
        const [dRes, sRes] = await Promise.all([
          apiRequest("/api/derivation/derive", {
            method: "POST",
            body: JSON.stringify({ system_id: sysId, parameters: p }),
          }),
          apiRequest("/api/simulation/run", {
            method: "POST",
            body: JSON.stringify({
              system_id: sysId,
              parameters: p,
              initial_conditions: ic,
              integrator: sysId === "double_pendulum" ? "dop853" : "rk4",
            }),
          }),
        ]);
        setDeriv(dRes);
        setSim(sRes);
        setFrameIdx(0);
      } catch (e: any) {
        setError(e.message);
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (currentSystem && Object.keys(params).length > 0) {
      refreshSystemPreview(currentSystem.id, params, ics);
    }
  }, [currentSystem?.id]);

  // Animation loop synced strictly with simulated frames
  useEffect(() => {
    if (!playing || !sim?.time?.length) return;
    const stepMs = Math.max(12, Math.round(((sim.dt || 0.02) * 1000) / speed));
    const timer = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % sim.time.length);
    }, stepMs);
    return () => window.clearInterval(timer);
  }, [playing, sim, speed]);

  const handleSelectSystem = (spec: SystemSpec) => {
    setSelectedId(spec.id);
    const np = getDefaultParams(spec);
    const nic = getDefaultICs(spec);
    setParams(np);
    setIcs(nic);
    refreshSystemPreview(spec.id, np, nic);
  };

  const filteredSystems =
    selectedDomain === "all"
      ? systems
      : systems.filter((s) => s.domains.includes(selectedDomain));

  const primaryKey = currentSystem?.coordinates?.[0]?.name || (currentSystem?.id === "euler_rigid_body" ? "wx" : "x");
  const secondaryKey = currentSystem?.coordinates?.[0]?.vel_name || (currentSystem?.id === "euler_rigid_body" ? "wy" : "vx");

  const liveReadout: Record<string, string> = {};
  if (sim?.time?.length) {
    const idx = Math.min(frameIdx, sim.time.length - 1);
    liveReadout["t"] = `${Number(sim.time[idx]).toFixed(2)} s`;
    if (sim.states?.[primaryKey]) liveReadout[primaryKey] = Number(sim.states[primaryKey][idx]).toFixed(3);
    if (sim.states?.[secondaryKey]) liveReadout[secondaryKey] = Number(sim.states[secondaryKey][idx]).toFixed(3);
    if (sim.energy?.total) liveReadout["E"] = `${Number(sim.energy.total[idx]).toFixed(3)} J`;
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-cyan-400" />
            Interactive Mechanics Library
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Explore all {systems.length} classical and rotational mechanical systems across {domains.length} physics domains with live SymPy formulations and 3D numerical motion.
          </p>
        </div>
        {currentSystem && (
          <ExplainWithAssistantButton
            systemId={currentSystem.id}
            question={`Explain the physical formulation, generalized coordinates, energy, and dynamical behavior of ${currentSystem.name}.`}
            contextPayload={{ derivation: deriv, simulation: sim }}
          />
        )}
      </div>

      {/* Domain filter ribbon */}
      <div className="flex flex-wrap gap-1.5">
        <button
          onClick={() => setSelectedDomain("all")}
          className={`rounded-md px-2.5 py-1 text-xs font-medium border ${
            selectedDomain === "all"
              ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
              : "bg-slate-900/70 border-slate-800 text-slate-400 hover:text-slate-200"
          }`}
        >
          All Domains ({systems.length})
        </button>
        {domains.map((d) => (
          <button
            key={d.id}
            onClick={() => setSelectedDomain(d.id)}
            className={`rounded-md px-2.5 py-1 text-xs font-medium border ${
              selectedDomain === d.id
                ? "bg-emerald-500/20 border-emerald-400 text-emerald-200"
                : "bg-slate-900/70 border-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            {d.name}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* System catalog selector */}
        <div className="lg:col-span-4 space-y-2.5">
          {filteredSystems.map((sys) => {
            const active = sys.id === selectedId;
            return (
              <button
                key={sys.id}
                onClick={() => handleSelectSystem(sys)}
                className={`w-full text-left sci-panel p-3.5 transition-all ${
                  active ? "border-cyan-400/70 bg-cyan-950/20" : "hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-sm text-slate-100">{sys.name}</span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-mono text-cyan-300">
                    {sys.dof} DoF
                  </span>
                </div>
                <p className="text-xs text-slate-400 mt-1 line-clamp-2">{sys.description}</p>
                <div className="mt-2 flex flex-wrap gap-1">
                  {sys.domains.slice(0, 3).map((dom) => (
                    <span
                      key={dom}
                      className="rounded border border-slate-800 bg-slate-950/70 px-1.5 py-0.5 text-[10px] text-slate-400"
                    >
                      {dom}
                    </span>
                  ))}
                </div>
              </button>
            );
          })}
        </div>

        {/* Live System Lab View */}
        {currentSystem && (
          <div className="lg:col-span-8 space-y-4">
            <div className="sci-panel p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold text-white">{currentSystem.name}</h2>
                  <p className="text-xs text-slate-400">{currentSystem.analytical_note}</p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <Link href={`/derivation?system=${currentSystem.id}`} className="sci-btn-secondary">
                    <Sigma className="h-3.5 w-3.5 text-cyan-400" />
                    Step Derivation
                  </Link>
                  <Link href={`/simulation?system=${currentSystem.id}`} className="sci-btn-secondary">
                    <Play className="h-3.5 w-3.5 text-emerald-400" />
                    Simulation Lab
                  </Link>
                  <Link href={`/numerical?system=${currentSystem.id}`} className="sci-btn-secondary">
                    <Calculator className="h-3.5 w-3.5 text-violet-400" />
                    RK4 & Solvers
                  </Link>
                  <Link href={`/discovery?system=${currentSystem.id}`} className="sci-btn-secondary">
                    <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                    Discover
                  </Link>
                  <Link href={`/validation?system=${currentSystem.id}`} className="sci-btn-secondary">
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    Validate
                  </Link>
                </div>
              </div>

              <PhysicsScene3D
                systemId={currentSystem.id}
                simulation={sim}
                frameIndex={frameIdx}
                height={310}
                highlightConcept={highlightConcept}
              />

              {/* Playback bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <div className="flex items-center gap-2">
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
                  <select
                    aria-label="Playback Speed"
                    value={speed}
                    onChange={(e) => setSpeed(Number(e.target.value))}
                    className="sci-input w-24 text-xs"
                  >
                    <option value={0.25}>0.25x</option>
                    <option value={0.5}>0.5x</option>
                    <option value={1}>1.0x</option>
                    <option value={2}>2.0x</option>
                  </select>
                </div>
                <div className="flex flex-wrap gap-3 text-xs font-mono text-cyan-300">
                  {Object.entries(liveReadout).map(([k, v]) => (
                    <span key={k}>
                      {k}: <strong className="text-white">{v}</strong>
                    </span>
                  ))}
                </div>
              </div>
            </div>

            {/* Interactive Parameters & Initial Conditions + Live Update */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="sci-panel p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Physical Parameters
                  </h3>
                  <button
                    onClick={() => refreshSystemPreview(currentSystem.id, params, ics)}
                    disabled={loading}
                    className="sci-btn-primary text-xs py-1 px-2.5"
                  >
                    {loading ? "Solving..." : "Apply & Solve"}
                  </button>
                </div>
                {currentSystem.parameters.map((p) => (
                  <div key={p.name} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">
                        {p.label} (<code className="text-cyan-300">{p.name}</code>, {p.unit})
                      </span>
                      <span className="font-mono text-cyan-200">{Number(params[p.name] ?? p.default).toFixed(2)}</span>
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

              <div className="sci-panel p-4 space-y-2.5 min-w-0">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Physical Variables & Governing Equations
                </h3>
                {deriv?.governing_equations?.map((g: any, i: number) => (
                  <div key={i} className="rounded bg-slate-950/90 border border-slate-800 px-3 py-2 min-w-0">
                    <MathBlock latex={g.explicit_latex || g.latex || g.explicit_expr} display />
                  </div>
                ))}
                <div className="space-y-1 pt-1">
                  {currentSystem.parameters.map((p) => (
                    <div key={p.name} className="text-[11px] text-slate-400">
                      <code className="text-cyan-300">{p.name}</code> ({p.unit}): {p.description}
                    </div>
                  ))}
                  {currentSystem.assumptions.map((a, i) => (
                    <div key={i} className="text-[11px] text-slate-500">
                      • {a}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Interactive Scientific Graphs */}
            {sim && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="sci-panel p-3">
                  <PlotlyChart
                    title="Position & Velocity Time Evolution"
                    xLabel="Time (s)"
                    yLabel="State"
                    height={250}
                    traces={[
                      {
                        x: sim.time,
                        y: sim.states[primaryKey] || [],
                        name: primaryKey,
                        line: { color: "#22d3ee", width: 2 },
                      },
                      {
                        x: sim.time,
                        y: sim.states[secondaryKey] || [],
                        name: secondaryKey,
                        line: { color: "#34d399", width: 1.8, dash: "dash" },
                      },
                    ]}
                  />
                </div>
                <div className="sci-panel p-3">
                  <PlotlyChart
                    title="Mechanical Energy Breakdown (T, V, Total E)"
                    xLabel="Time (s)"
                    yLabel="Energy (J)"
                    height={250}
                    traces={[
                      { x: sim.time, y: sim.energy?.kinetic || [], name: "Kinetic T", line: { color: "#10b981", width: 1.8 } },
                      { x: sim.time, y: sim.energy?.potential || [], name: "Potential V", line: { color: "#a78bfa", width: 1.8 } },
                      { x: sim.time, y: sim.energy?.total || [], name: "Total E", line: { color: "#38bdf8", width: 2 } },
                    ]}
                  />
                </div>
              </div>
            )}

            <LearningModePanel
              systemId={currentSystem.id}
              selectedConcept={selectedConcept}
              onSelectConcept={(cid, tag) => {
                setSelectedConcept(cid);
                setHighlightConcept(tag);
              }}
              liveReadout={liveReadout}
            />
          </div>
        )}
      </div>
    </div>
  );
}
