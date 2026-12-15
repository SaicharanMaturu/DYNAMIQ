"use client";

import React from "react";
import { GraduationCap } from "lucide-react";
import { MathBlock } from "./MathBlock";

export interface LearningConceptSpec {
  id: string;
  label: string;
  focusTag: string;
  plainEnglish: string;
  physicalMeaning: string;
  latexForSystem: (sysId: string, params?: Record<string, number>) => string;
}

const CONCEPTS: LearningConceptSpec[] = [
  {
    id: "position",
    label: "Position q(t)",
    focusTag: "position",
    plainEnglish: "Generalized position describes where the mechanical body sits at time t relative to the reference origin.",
    physicalMeaning: "Tracks instantaneous configuration in coordinate space (meters or radians).",
    latexForSystem: (id) =>
      id.includes("pendulum") || id === "rotating_rigid_body"
        ? id === "double_pendulum"
          ? String.raw`\mathbf{q}(t) = (\theta_1(t),\, \theta_2(t))`
          : String.raw`q(t) = \theta(t)\;\text{(rad)}`
        : id === "projectile"
          ? String.raw`\mathbf{r}(t) = (x(t),\, y(t))`
          : String.raw`x(t) = q(t) - q_{\text{eq}}`,
  },
  {
    id: "velocity",
    label: "Velocity / Rate dq/dt",
    focusTag: "velocity",
    plainEnglish: "Velocity is the instantaneous rate of change of position, pointing tangent to the motion path.",
    physicalMeaning: "Carries momentum and kinetic energy; zero at pendulum or oscillator turning points.",
    latexForSystem: (id) =>
      id.includes("pendulum") || id === "rotating_rigid_body"
        ? String.raw`\omega(t) = \dot{\theta}(t) = \frac{d\theta}{dt}`
        : id === "projectile"
          ? String.raw`\mathbf{v}(t) = (\dot{x},\, \dot{y})`
          : String.raw`v(t) = \dot{x}(t) = \frac{dx}{dt}`,
  },
  {
    id: "acceleration",
    label: "Acceleration d²q/dt²",
    focusTag: "acceleration",
    plainEnglish: "Acceleration measures how quickly velocity changes due to restoring, gravitational, or damping forces.",
    physicalMeaning: "Points opposite displacement in harmonic/pendulum restoring motion and downward under gravity.",
    latexForSystem: (id) =>
      id.includes("pendulum")
        ? String.raw`\alpha = \ddot{\theta} = -\frac{g}{l}\sin\theta`
        : id === "projectile"
          ? String.raw`\mathbf{a} = (0,\, -g)`
          : String.raw`a = \ddot{x} = \frac{F_{\text{net}}}{m}`,
  },
  {
    id: "angular_displacement",
    label: "Angular Coordinate θ",
    focusTag: "angle",
    plainEnglish: "For suspended or rotating bodies, θ measures rotation angle away from the equilibrium reference axis.",
    physicalMeaning: "Restoring torque scales with sin(θ), causing nonlinear period lengthening at large swings.",
    latexForSystem: () => String.raw`x = l\sin\theta,\quad y = -l\cos\theta`,
  },
  {
    id: "kinetic_energy",
    label: "Kinetic Energy T",
    focusTag: "kinetic",
    plainEnglish: "Kinetic energy quantifies motion energy proportional to mass (or rotational inertia) and speed squared.",
    physicalMeaning: "Peaks when the mass/bob sweeps fastest through equilibrium.",
    latexForSystem: (id) =>
      id === "simple_pendulum"
        ? String.raw`T = \frac{1}{2} m l^2 \dot{\theta}^2`
        : id === "rotating_rigid_body"
          ? String.raw`T = \frac{1}{2} I \omega^2`
          : id === "projectile"
            ? String.raw`T = \frac{1}{2} m (\dot{x}^2 + \dot{y}^2)`
            : String.raw`T = \frac{1}{2} m \dot{x}^2`,
  },
  {
    id: "potential_energy",
    label: "Potential Energy V",
    focusTag: "potential",
    plainEnglish: "Stored configuration energy arising from gravity height or elastic spring compression/extension.",
    physicalMeaning: "Peaks at maximum swing/extension height and converts reversibly into kinetic energy.",
    latexForSystem: (id) =>
      id === "simple_pendulum"
        ? String.raw`V = m g l (1 - \cos\theta)`
        : id.includes("spring")
          ? String.raw`V = \frac{1}{2} k x^2`
          : id === "projectile"
            ? String.raw`V = m g y`
            : String.raw`V = V(\mathbf{q})`,
  },
  {
    id: "lagrangian",
    label: "Lagrangian L = T - V",
    focusTag: "equilibrium",
    plainEnglish: "The scalar difference between kinetic and potential energy that encodes the entire conservative dynamics.",
    physicalMeaning: "Physical paths extremize the time integral (Action) of L via Hamilton's Principle.",
    latexForSystem: (id) =>
      id === "simple_pendulum"
        ? String.raw`L = T - V = \frac{1}{2} m l^2 \dot{\theta}^2 - m g l (1 - \cos\theta)`
        : id.includes("spring")
          ? String.raw`L = \frac{1}{2} m \dot{x}^2 - \frac{1}{2} k x^2`
          : String.raw`L(\mathbf{q}, \dot{\mathbf{q}}) = T - V`,
  },
  {
    id: "euler_lagrange",
    label: "Euler-Lagrange Eq.",
    focusTag: "acceleration",
    plainEnglish: "Differentiating L with respect to generalized velocity and position produces equations of motion automatically.",
    physicalMeaning: "Relates rate-of-change of generalized momentum to generalized force and dissipation Q_nc.",
    latexForSystem: () =>
      String.raw`\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}_i}\right) - \frac{\partial L}{\partial q_i} = Q_i^{\text{nc}}`,
  },
  {
    id: "governing_equation",
    label: "Governing ODE",
    focusTag: "acceleration",
    plainEnglish: "The resulting second-order differential equation solved numerically by RK4/Verlet and discovered by PCAMD.",
    physicalMeaning: "Determines future trajectory uniquely given initial position and velocity.",
    latexForSystem: (id) =>
      id === "simple_pendulum"
        ? String.raw`\ddot{\theta} + \frac{g}{l}\sin\theta = 0`
        : id === "spring_mass"
          ? String.raw`m\ddot{x} + kx = 0`
          : id === "damped_spring_mass"
            ? String.raw`m\ddot{x} + c\dot{x} + kx = F_0\cos(\omega_d t)`
            : id === "projectile"
              ? String.raw`\ddot{x} = 0,\quad \ddot{y} = -g`
              : String.raw`\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} + \dots = \mathbf{Q}`,
  },
];

interface LearningModePanelProps {
  systemId: string;
  selectedConcept: string | null;
  onSelectConcept: (conceptId: string | null, highlightTag: string | null) => void;
  liveReadout?: Record<string, string | number>;
}

export function LearningModePanel({
  systemId,
  selectedConcept,
  onSelectConcept,
  liveReadout,
}: LearningModePanelProps) {
  const active = CONCEPTS.find((c) => c.id === selectedConcept) || null;

  return (
    <div className="sci-panel p-4 border-cyan-500/20">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <GraduationCap className="h-4 w-4 text-cyan-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
            Interactive Scientific Learning Mode
          </h3>
        </div>
        {active && (
          <button
            onClick={() => onSelectConcept(null, null)}
            className="text-[11px] text-slate-400 hover:text-slate-200 underline"
          >
            Clear Highlight
          </button>
        )}
      </div>

      <p className="text-xs text-slate-400 mb-3">
        Click any concept below to highlight the corresponding physical quantity in the 3D scene and inspect its formula:
      </p>

      <div className="flex flex-wrap gap-1.5 mb-3">
        {CONCEPTS.map((c) => {
          const isSel = c.id === selectedConcept;
          return (
            <button
              key={c.id}
              onClick={() => onSelectConcept(isSel ? null : c.id, isSel ? null : c.focusTag)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium border transition-colors ${
                isSel
                  ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                  : "bg-slate-900/70 border-slate-800 text-slate-300 hover:border-slate-700 hover:text-white"
              }`}
            >
              {c.label}
            </button>
          );
        })}
      </div>

      {active && (
        <div className="rounded-md bg-slate-950/90 border border-slate-800 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold text-emerald-300">{active.label}</span>
            <span className="inline-flex items-center rounded px-2 py-0.5 text-[11px] font-mono border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
              3D Highlight: {active.focusTag}
            </span>
          </div>
          <div className="overflow-x-auto py-1 px-2 rounded bg-slate-900/70 border border-slate-800/80 text-slate-100">
            <MathBlock latex={active.latexForSystem(systemId)} display />
          </div>
          <p className="text-xs text-slate-200 leading-relaxed">{active.plainEnglish}</p>
          <p className="text-[11px] text-slate-400">
            <strong className="text-slate-300">Physical Interpretation:</strong> {active.physicalMeaning}
          </p>
          {liveReadout && Object.keys(liveReadout).length > 0 && (
            <div className="pt-1 flex flex-wrap gap-3 border-t border-slate-800/80 text-[11px] font-mono text-cyan-300">
              {Object.entries(liveReadout).map(([k, v]) => (
                <span key={k}>
                  {k}: <strong className="text-slate-100">{v}</strong>
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
