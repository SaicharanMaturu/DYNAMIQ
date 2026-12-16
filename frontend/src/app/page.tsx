"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  BookOpen,
  Bot,
  Brain,
  Calculator,
  CheckCircle2,
  FlaskConical,
  GitCompare,
  History,
  Play,
  Sigma,
  Sparkles,
  Video,
} from "lucide-react";
import { apiRequest, mergeLocalDatasets } from "@/lib/api";
import { HeroPhysicsStage } from "@/components/HeroPhysicsStage";
import { MathBlock } from "@/components/MathBlock";

const ENGINE_FORMULAS = [
  {
    id: "sympy",
    name: "Symbolic Mechanics",
    engine: "SymPy Euler-Lagrange",
    latex: String.raw`\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{q}_i}\right) - \frac{\partial \mathcal{L}}{\partial q_i} = Q_i^{nc}`,
    note: "Exact symbolic differentiation & closed-form equation derivation.",
    href: "/derivation?system=simple_pendulum",
    cta: "Open Derivation Lab",
  },
  {
    id: "rk4",
    name: "Numerical Integrators",
    engine: "RK4 / Verlet / DOP853",
    latex: String.raw`y_{n+1} = y_n + \frac{h}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right)`,
    note: "Inspect all 4 intermediate RK4 slope stages and step-by-step error drift.",
    href: "/numerical",
    cta: "Open Numerical Lab",
  },
  {
    id: "pcamd",
    name: "PCAMD 2.0 Discovery",
    engine: "Normalized Sparse Discovery",
    latex: String.raw`\tilde{\Theta}_j = \frac{\Theta_j}{\|\Theta_j\|_2}, \quad |\tilde{w}_j| \ge \lambda, \quad \mathcal{J} = \text{RMSE}_{\text{val}} + \alpha k + \beta (1 - S_{\text{phys}})`,
    note: "Column-normalized STLSQ + OMP + causal physics validation without ground-truth leakage.",
    href: "/pcamd",
    cta: "Open PCAMD 2.0 Lab",
  },
  {
    id: "lnn",
    name: "Lagrangian Neural Net",
    engine: "PyTorch Autograd",
    latex: String.raw`\ddot{q} = \left(\nabla_{\dot{q}\dot{q}}^2 \mathcal{L}_\theta\right)^{-1}\left(\nabla_q \mathcal{L}_\theta - \nabla_{q\dot{q}}^2 \mathcal{L}_\theta \dot{q}\right)`,
    note: "Learns scalar L(q, q̇) and derives conservative accelerations via exact Hessian inversion.",
    href: "/deep-learning",
    cta: "Open Deep Learning Lab",
  },
];

const WORKFLOW_STAGES = [
  {
    num: "01",
    title: "Derive Symbolically",
    desc: "SymPy computes kinetic energy T, potential V, and Euler-Lagrange steps live.",
    href: "/derivation?system=simple_pendulum",
  },
  {
    num: "02",
    title: "Integrate & Simulate",
    desc: "RK4 single-step slopes, Velocity Verlet, DOP853 & interactive 3D WebGL kinematics.",
    href: "/simulation",
  },
  {
    num: "03",
    title: "Discover Physical Laws",
    desc: "Recover sparse ODEs via PySINDy, PCAMD 2.0 normalization & Lagrangian Neural Nets.",
    href: "/pcamd",
  },
  {
    num: "04",
    title: "Extract from Video",
    desc: "OpenCV motion tracking, 2-point metric calibration, uncertainty & full validation.",
    href: "/vision",
  },
];

const LAB_TIERS = [
  {
    tier: "Formulation & Numerical Physics",
    subtitle: "Symbolic SymPy derivations, Three.js 3D mechanics playback, and solver accuracy benchmarks.",
    cards: [
      { href: "/library", title: "Mechanics Library", desc: "7 dynamical systems across 11 classical domains with interactive Concept Mode.", icon: BookOpen, tag: "Interactive" },
      { href: "/derivation", title: "Math Derivation Lab", desc: "Step-by-step SymPy Lagrangian & Euler-Lagrange derivations synced to 3D visuals.", icon: Sigma, tag: "Symbolic" },
      { href: "/simulation", title: "Physics Simulation Lab", desc: "Real-time 3D WebGL motion, phase portraits, energy tracking & chaos comparisons.", icon: Play, tag: "3D Sim" },
      { href: "/numerical", title: "Numerical Methods Lab", desc: "First-order state reduction, RK4 k1–k4 single-step inspector & 5-solver audit.", icon: Calculator, tag: "Solvers" },
    ],
  },
  {
    tier: "AI Discovery & Neural Mechanics",
    subtitle: "Discover sparse governing ODEs directly from noisy trajectories and inspect learned Lagrangians.",
    cards: [
      { href: "/discovery", title: "AI Equation Discovery", desc: "Candidate library Theta(X) + side-by-side PySINDy STLSQ, SR3 & PCAMD 2.0.", icon: Sparkles, tag: "Sparse ML" },
      { href: "/pcamd", title: "PCAMD 2.0 Research Lab", desc: "10-stage pipeline explorer with causal validation rollouts & 5-seed benchmarks.", icon: FlaskConical, tag: "Research" },
      { href: "/deep-learning", title: "Deep Learning Lab (LNN)", desc: "PyTorch Lagrangian Neural Network with Hessian autograd & energy residuals.", icon: Brain, tag: "PyTorch" },
      { href: "/comparison", title: "Experiment Comparison", desc: "Overlay analytical solutions against numerical solvers, SINDy, PCAMD 2.0 & LNN.", icon: GitCompare, tag: "Benchmark" },
    ],
  },
  {
    tier: "Video-to-Physics, Validation & Insights",
    subtitle: "Extract kinematics from uploaded MP4/AVI/MOV videos, audit physical conservation & persist runs.",
    cards: [
      { href: "/vision", title: "Video-to-Physics Lab", desc: "OpenCV tracking, 2-point metric calibration, uncertainty bounds & PCAMD 2.0.", icon: Video, tag: "OpenCV" },
      { href: "/validation", title: "Physics Validation Lab", desc: "Regime-aware Energy, Work-Energy, Momentum, Residual & Dimensional verification.", icon: CheckCircle2, tag: "Verify" },
      { href: "/experiments", title: "Experiment Workflow", desc: "End-to-end 12-stage orchestration starting from a System or saved Vision Dataset.", icon: Activity, tag: "Pipeline" },
      { href: "/assistant", title: "Scientific Assistant", desc: "Gemini explanations strictly grounded in verified DYNAMIQ engine calculations.", icon: Bot, tag: "Gemini" },
      { href: "/history", title: "History & Reports", desc: "Inspect persisted SQLite datasets, run metadata & downloadable Markdown reports.", icon: History, tag: "Archive" },
    ],
  },
];

function handleSpotlightMove(e: React.MouseEvent<HTMLElement>) {
  const rect = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
  e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
}

export default function HomeDashboardPage() {
  const [health, setHealth] = useState<any>(null);
  const [counts, setCounts] = useState<{ systems: number; experiments: number; datasets: number; runs: number } | null>(null);
  const [recentVision, setRecentVision] = useState<any[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [formulaIdx, setFormulaIdx] = useState<number>(0);

  useEffect(() => {
    Promise.all([
      apiRequest("/api/health"),
      apiRequest("/api/library/systems"),
      apiRequest("/api/experiments"),
      apiRequest("/api/datasets"),
      apiRequest("/api/runs"),
    ])
      .then(([h, s, e, d, r]) => {
        setHealth(h);
        const allDs = mergeLocalDatasets(d.datasets || []);
        setRecentVision(allDs.filter((item: any) => item.source_type === "vision").slice(0, 3));
        setCounts({
          systems: s.count ?? s.systems?.length ?? 7,
          experiments: e.experiments?.length ?? 0,
          datasets: allDs.length,
          runs: r.runs?.length ?? 0,
        });
      })
      .catch((error) => setErr(error.message));
  }, []);

  const activeFormula = ENGINE_FORMULAS[formulaIdx];

  return (
    <div className="space-y-12 pb-10">
      {/* Iconic Architectural Split Hero */}
      <section className="sci-panel hud-frame p-6 sm:p-9 lg:p-11 relative overflow-hidden">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          {/* Editorial Value Proposition */}
          <div className="lg:col-span-7 space-y-6">
            <div
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-surface-2)",
                color: "var(--text-secondary)",
              }}
              className="inline-flex items-center gap-2.5 rounded-full border px-3.5 py-1 text-[10px] font-mono uppercase tracking-[0.16em]"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
              DYNAMIQ • Computational Physics &amp; Law Discovery
            </div>

            <h1 className="hero-headline-gradient font-display text-3xl sm:text-4xl lg:text-[3rem] font-semibold tracking-tight leading-[1.16] pb-1.5">
              From Mathematical Formulation to Intelligent Physical Discovery.
            </h1>

            <p
              style={{ color: "var(--text-muted)" }}
              className="text-sm sm:text-[15px] leading-relaxed max-w-2xl"
            >
              Derive exact Euler-Lagrange equations with SymPy, watch chaos bifurcate in real-time RK4 simulations, recover governing ODEs with PCAMD 2.0 &amp; PyTorch LNNs, and extract calibrated kinematics directly from real experiment videos.
            </p>

            <div className="pt-1 flex flex-wrap items-center gap-3">
              <Link href="/experiments" className="sci-btn-primary px-6 py-2.5">
                <Activity className="h-4 w-4" />
                Start Guided Workflow
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link href="/vision" className="sci-btn-secondary px-5 py-2.5">
                <Video className="h-4 w-4" />
                Video-to-Physics Lab
              </Link>
              <Link href="/derivation?system=simple_pendulum" className="sci-btn-secondary px-5 py-2.5">
                <Sigma className="h-4 w-4" />
                SymPy Derivation
              </Link>
            </div>
          </div>

          {/* Interactive Twin-Trajectory Chaos Divergence Showcase */}
          <div className="lg:col-span-5 min-w-0">
            <HeroPhysicsStage />
          </div>
        </div>

        {/* High-Contrast Live Telemetry Bar */}
        <div
          style={{ borderColor: "var(--border-subtle)" }}
          className="mt-9 pt-6 border-t grid grid-cols-2 sm:grid-cols-4 gap-6 text-xs"
        >
          <div>
            <div style={{ color: "var(--text-muted)" }} className="mb-1 text-[10px] font-mono uppercase tracking-wider">
              Scientific Backend
            </div>
            <div
              className={`font-mono font-semibold ${
                health?.status === "ok" ? "text-emerald-400" : err ? "text-rose-400" : ""
              }`}
            >
              {health?.status === "ok"
                ? `ONLINE • ${health.engines?.length || 7} Engines`
                : err
                  ? "OFFLINE"
                  : "Connecting..."}
            </div>
          </div>
          <div>
            <div style={{ color: "var(--text-muted)" }} className="mb-1 text-[10px] font-mono uppercase tracking-wider">
              Mechanics Catalog
            </div>
            <div style={{ color: "var(--text-primary)" }} className="font-mono font-semibold">
              {counts ? `${counts.systems} Systems • 11 Domains` : "7 Systems • 11 Domains"}
            </div>
          </div>
          <div>
            <div style={{ color: "var(--text-muted)" }} className="mb-1 text-[10px] font-mono uppercase tracking-wider">
              Workspace Archive
            </div>
            <div style={{ color: "var(--text-primary)" }} className="font-mono font-semibold">
              {counts ? `${counts.experiments} Experiments • ${counts.datasets} Datasets` : "—"}
            </div>
          </div>
          <div>
            <div style={{ color: "var(--text-muted)" }} className="mb-1 text-[10px] font-mono uppercase tracking-wider">
              AI Assistant
            </div>
            <div style={{ color: "var(--text-primary)" }} className="font-mono font-semibold">
              {health ? (health.gemini_configured ? `Gemini (${health.gemini_model})` : "Verified Fallback") : "—"}
            </div>
          </div>
        </div>
        {recentVision.length > 0 && (
          <div style={{ borderColor: "var(--border-subtle)" }} className="mt-5 pt-4 border-t flex flex-wrap items-center justify-between gap-2 text-xs">
            <span style={{ color: "var(--text-muted)" }} className="text-[11px] font-mono uppercase tracking-wider">
              Recent Video-to-Physics Tracks:
            </span>
            <div className="flex flex-wrap gap-2">
              {recentVision.map((vd: any) => (
                <Link
                  key={vd.id}
                  href={`/discovery?dataset=${vd.id}`}
                  className="sci-btn-secondary py-1 px-2.5 text-[11px]"
                >
                  <Video className="h-3 w-3 text-cyan-400" />
                  {vd.name}
                </Link>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Live Mathematical Foundations Switcher */}
      <section className="sci-panel p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div
              style={{ color: "var(--text-muted)" }}
              className="text-[10px] font-mono uppercase tracking-[0.16em]"
            >
              Mathematical Foundations
            </div>
            <h2
              style={{ color: "var(--text-primary)" }}
              className="font-display text-base font-semibold mt-0.5"
            >
              Core Equations Powering the Platform
            </h2>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {ENGINE_FORMULAS.map((ef, i) => (
              <button
                key={ef.id}
                type="button"
                onClick={() => setFormulaIdx(i)}
                className="rounded-full px-3.5 py-1 text-xs font-medium border transition-all"
                style={
                  formulaIdx === i
                    ? {
                        backgroundColor: "var(--btn-primary-bg)",
                        color: "var(--btn-primary-fg)",
                        borderColor: "var(--btn-primary-bg)",
                      }
                    : {
                        backgroundColor: "var(--bg-surface-2)",
                        color: "var(--text-muted)",
                        borderColor: "var(--border-subtle)",
                      }
                }
              >
                {ef.name}
              </button>
            ))}
          </div>
        </div>

        <div
          style={{
            borderColor: "var(--border-subtle)",
            backgroundColor: "var(--bg-canvas)",
          }}
          className="rounded-xl border px-4 py-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4 min-w-0"
        >
          <div className="flex-1 min-w-0">
            <div
              style={{ color: "var(--text-muted)" }}
              className="text-[10px] font-mono uppercase tracking-widest mb-1"
            >
              {activeFormula.engine}
            </div>
            <MathBlock latex={activeFormula.latex} display />
          </div>
          <div className="lg:max-w-xs space-y-2.5 shrink-0">
            <p style={{ color: "var(--text-muted)" }} className="text-xs leading-relaxed">
              {activeFormula.note}
            </p>
            <Link href={activeFormula.href} className="sci-btn-secondary py-1.5 px-3.5 text-xs">
              {activeFormula.cta}
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </section>

      {/* Connected 4-Stage Pipeline Ribbon */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {WORKFLOW_STAGES.map((st) => (
          <Link
            key={st.num}
            href={st.href}
            onMouseMove={handleSpotlightMove}
            className="sci-panel sci-panel-hover spotlight-card p-5 flex flex-col justify-between gap-3 group"
          >
            <div className="flex items-center justify-between">
              <span
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
                className="font-mono text-xs font-semibold rounded-full border px-2.5 py-0.5"
              >
                {st.num}
              </span>
              <ArrowRight
                style={{ color: "var(--text-muted)" }}
                className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-1"
              />
            </div>
            <div>
              <h2
                style={{ color: "var(--text-primary)" }}
                className="font-display text-sm font-semibold"
              >
                {st.title}
              </h2>
              <p style={{ color: "var(--text-muted)" }} className="text-xs mt-1 leading-relaxed">
                {st.desc}
              </p>
            </div>
          </Link>
        ))}
      </section>

      {/* Spotlight Bento Laboratory Matrix */}
      {LAB_TIERS.map((group) => (
        <section key={group.tier} className="space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-1">
            <div>
              <h2
                style={{ color: "var(--text-primary)" }}
                className="font-display text-lg font-semibold"
              >
                {group.tier}
              </h2>
              <p style={{ color: "var(--text-muted)" }} className="text-xs mt-0.5">
                {group.subtitle}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {group.cards.map((lab) => {
              const Icon = lab.icon;
              return (
                <Link
                  key={lab.href}
                  href={lab.href}
                  onMouseMove={handleSpotlightMove}
                  className="sci-panel sci-panel-hover spotlight-card p-5 flex flex-col justify-between gap-4 group"
                >
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <div
                        style={{
                          backgroundColor: "var(--bg-surface-2)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                        className="h-9 w-9 rounded-xl border flex items-center justify-center transition-transform duration-200 group-hover:scale-105"
                      >
                        <Icon className="h-4 w-4" />
                      </div>
                      <span
                        style={{
                          backgroundColor: "var(--bg-surface-2)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-muted)",
                        }}
                        className="rounded-full border px-2.5 py-0.5 text-[10px] font-mono uppercase tracking-wider"
                      >
                        {lab.tag}
                      </span>
                    </div>
                    <div>
                      <h3
                        style={{ color: "var(--text-primary)" }}
                        className="font-display text-sm font-semibold"
                      >
                        {lab.title}
                      </h3>
                      <p style={{ color: "var(--text-muted)" }} className="text-xs mt-1.5 leading-relaxed">
                        {lab.desc}
                      </p>
                    </div>
                  </div>
                  <div
                    style={{ color: "var(--text-primary)" }}
                    className="flex items-center gap-1.5 text-[11px] font-semibold opacity-80 group-hover:opacity-100 transition-opacity"
                  >
                    Open Laboratory
                    <ArrowRight className="h-3.5 w-3.5 transition-transform duration-200 group-hover:translate-x-1" />
                  </div>
                </Link>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
