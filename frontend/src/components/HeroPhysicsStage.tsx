"use client";

import React, { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";

type DemoMode = "double_pendulum" | "oscillator" | "phase_field";

const MODES: { id: DemoMode; label: string; shortLabel: string; eq: string }[] = [
  {
    id: "double_pendulum",
    label: "Chaos Bifurcation",
    shortLabel: "Chaos",
    eq: "Δθ₀ = 0.004 rad • Twin RK4",
  },
  {
    id: "oscillator",
    label: "Phase Oscillator",
    shortLabel: "Oscillator",
    eq: "ẍ + 0.10ẋ + 5.5x = 0",
  },
  {
    id: "phase_field",
    label: "Vector Portrait",
    shortLabel: "Flow",
    eq: "θ̈ = -(g/l)sin(θ) - 0.16θ̇",
  },
];

function dpDerivs(s: [number, number, number, number]): [number, number, number, number] {
  const [t1, w1, t2, w2] = s;
  const g = 9.81;
  const l1 = 1.0;
  const l2 = 1.0;
  const m1 = 1.0;
  const m2 = 1.0;
  const d = t1 - t2;

  const den1 = (2 * m1 + m2 - m2 * Math.cos(2 * d)) * l1;
  const num1 =
    -g * (2 * m1 + m2) * Math.sin(t1) -
    m2 * g * Math.sin(t1 - 2 * t2) -
    2 * Math.sin(d) * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * Math.cos(d));
  const a1 = num1 / (den1 || 1e-6);

  const den2 = (2 * m1 + m2 - m2 * Math.cos(2 * d)) * l2;
  const num2 =
    2 *
    Math.sin(d) *
    (w1 * w1 * l1 * (m1 + m2) + g * (m1 + m2) * Math.cos(t1) + w2 * w2 * l2 * m2 * Math.cos(d));
  const a2 = num2 / (den2 || 1e-6);
  return [w1, a1, w2, a2];
}

function rk4DoublePendulum(s: [number, number, number, number], h: number): [number, number, number, number] {
  const k1 = dpDerivs(s);
  const k2 = dpDerivs([
    s[0] + 0.5 * h * k1[0],
    s[1] + 0.5 * h * k1[1],
    s[2] + 0.5 * h * k1[2],
    s[3] + 0.5 * h * k1[3],
  ]);
  const k3 = dpDerivs([
    s[0] + 0.5 * h * k2[0],
    s[1] + 0.5 * h * k2[1],
    s[2] + 0.5 * h * k2[2],
    s[3] + 0.5 * h * k2[3],
  ]);
  const k4 = dpDerivs([
    s[0] + h * k3[0],
    s[1] + h * k3[1],
    s[2] + h * k3[2],
    s[3] + h * k3[3],
  ]);
  return [
    s[0] + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
    s[1] + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
    s[2] + (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
    s[3] + (h / 6) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
  ];
}

export function HeroPhysicsStage() {
  const [mode, setMode] = useState<DemoMode>("double_pendulum");
  const [hudLeft, setHudLeft] = useState<string>("θ₁ = 2.15 rad  •  θ₂ = 2.40 rad");
  const [hudRight, setHudRight] = useState<string>("Δθ = 0.004 rad");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pointerRef = useRef<{ active: boolean; nx: number; ny: number }>({
    active: false,
    nx: 0.5,
    ny: 0.5,
  });
  const resetCounterRef = useRef(0);
  const modeRef = useRef<DemoMode>(mode);
  modeRef.current = mode;

  const triggerPerturb = () => {
    resetCounterRef.current += 1;
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let rafId = 0;
    let isLight = document.documentElement.dataset.theme === "daylight";
    const themeObserver = new MutationObserver(() => {
      isLight = document.documentElement.dataset.theme === "daylight";
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    let lastReset = resetCounterRef.current;
    // Primary + Twin (+0.004 rad separation) to demonstrate chaos divergence live
    let dpMain: [number, number, number, number] = [2.15, 0.15, 2.4, -0.25];
    let dpTwin: [number, number, number, number] = [2.154, 0.15, 2.4, -0.25];
    let trailMain: [number, number][] = [];
    let trailTwin: [number, number][] = [];

    let oscState: [number, number] = [1.45, 0.0];
    let oscTrail: [number, number][] = [];

    let fieldParticle: [number, number] = [2.4, 1.4];
    let fieldTrail: [number, number][] = [];
    let frameTick = 0;

    const resetSim = (bump = 0) => {
      const baseTheta = 2.0 + ((bump % 4) - 1.5) * 0.18;
      dpMain = [baseTheta, 0.18, 2.42 - (bump % 2) * 0.25, -0.22];
      dpTwin = [baseTheta + 0.004, 0.18, 2.42 - (bump % 2) * 0.25, -0.22];
      trailMain = [];
      trailTwin = [];

      oscState = [1.45, ((bump % 3) - 1) * 0.6];
      oscTrail = [];
      fieldParticle = [2.5 - (bump % 3) * 0.35, 1.4];
      fieldTrail = [];
    };

    const draw = () => {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      if (resetCounterRef.current !== lastReset) {
        lastReset = resetCounterRef.current;
        resetSim(lastReset);
      }

      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      ctx.fillStyle = isLight ? "#fafafa" : "#030304";
      ctx.fillRect(0, 0, w, h);

      // Subtle architectural hairline grid
      ctx.strokeStyle = isLight ? "rgba(9,9,11,0.055)" : "rgba(255,255,255,0.05)";
      ctx.lineWidth = 1;
      for (let gx = 40; gx < w; gx += 40) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (let gy = 40; gy < h; gy += 40) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      const inkStrong = isLight ? "#09090b" : "#ffffff";
      const inkMid = isLight ? "rgba(9,9,11,0.58)" : "rgba(255,255,255,0.62)";
      const inkTwin = isLight ? "rgba(9,9,11,0.22)" : "rgba(255,255,255,0.26)";
      const inkSoft = isLight ? "rgba(9,9,11,0.14)" : "rgba(255,255,255,0.16)";

      const curMode = modeRef.current;
      if (curMode === "double_pendulum") {
        for (let s = 0; s < 3; s++) {
          dpMain = rk4DoublePendulum(dpMain, 0.0085);
          dpTwin = rk4DoublePendulum(dpTwin, 0.0085);
        }
        const ox = w * 0.5;
        const oy = h * 0.36;
        const arm = Math.min(w, h) * 0.24;

        const m1x = ox + arm * Math.sin(dpMain[0]);
        const m1y = oy + arm * Math.cos(dpMain[0]);
        const m2x = m1x + arm * Math.sin(dpMain[2]);
        const m2y = m1y + arm * Math.cos(dpMain[2]);

        const t1x = ox + arm * Math.sin(dpTwin[0]);
        const t1y = oy + arm * Math.cos(dpTwin[0]);
        const t2x = t1x + arm * Math.sin(dpTwin[2]);
        const t2y = t1y + arm * Math.cos(dpTwin[2]);

        trailMain.push([m2x, m2y]);
        trailTwin.push([t2x, t2y]);
        if (trailMain.length > 140) trailMain.shift();
        if (trailTwin.length > 140) trailTwin.shift();

        // Twin ghost trail first
        for (let i = 1; i < trailTwin.length; i++) {
          const alpha = (i / trailTwin.length) * 0.32;
          ctx.strokeStyle = isLight
            ? `rgba(9, 9, 11, ${alpha})`
            : `rgba(255, 255, 255, ${alpha})`;
          ctx.lineWidth = 1.1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(trailTwin[i - 1][0], trailTwin[i - 1][1]);
          ctx.lineTo(trailTwin[i][0], trailTwin[i][1]);
          ctx.stroke();
        }
        ctx.setLineDash([]);

        // Ghost Twin arms
        ctx.strokeStyle = inkTwin;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(t1x, t1y);
        ctx.lineTo(t2x, t2y);
        ctx.stroke();

        ctx.fillStyle = inkTwin;
        ctx.beginPath();
        ctx.arc(t2x, t2y, 4.5, 0, Math.PI * 2);
        ctx.fill();

        // Primary luminous trail
        for (let i = 1; i < trailMain.length; i++) {
          const alpha = (i / trailMain.length) * 0.85;
          ctx.strokeStyle = isLight
            ? `rgba(9, 9, 11, ${alpha * 0.72})`
            : `rgba(255, 255, 255, ${alpha})`;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(trailMain[i - 1][0], trailMain[i - 1][1]);
          ctx.lineTo(trailMain[i][0], trailMain[i][1]);
          ctx.stroke();
        }

        // Primary arms + glowing bob
        ctx.strokeStyle = inkMid;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(m1x, m1y);
        ctx.lineTo(m2x, m2y);
        ctx.stroke();

        ctx.fillStyle = inkMid;
        ctx.beginPath();
        ctx.arc(ox, oy, 3.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = inkStrong;
        ctx.beginPath();
        ctx.arc(m1x, m1y, 5.5, 0, Math.PI * 2);
        ctx.fill();

        if (!isLight) {
          ctx.shadowColor = "rgba(255,255,255,0.65)";
          ctx.shadowBlur = 12;
        }
        ctx.beginPath();
        ctx.arc(m2x, m2y, 7.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;

        if (frameTick % 8 === 0) {
          const sep = Math.abs(dpMain[2] - dpTwin[2]);
          setHudLeft(`θ₁ ${dpMain[0].toFixed(1)} • θ₂ ${dpMain[2].toFixed(1)} rad`);
          setHudRight(`Δθ ${sep.toFixed(2)} rad`);
        }
      } else if (curMode === "oscillator") {
        const hStep = 0.012;
        for (let s = 0; s < 3; s++) {
          const [x, v] = oscState;
          const a = -0.1 * v - 5.5 * x;
          const xm = x + 0.5 * hStep * v;
          const vm = v + 0.5 * hStep * a;
          const am = -0.1 * vm - 5.5 * xm;
          oscState = [x + hStep * vm, v + hStep * am];
          if (Math.hypot(oscState[0], oscState[1]) < 0.09) {
            oscState = [1.45, 0.2];
            oscTrail = [];
          }
        }
        const cx = w * 0.5;
        const cy = h * 0.62;
        const sx = cx + oscState[0] * (w * 0.24);
        const sy = cy - oscState[1] * (h * 0.075);
        oscTrail.push([sx, sy]);
        if (oscTrail.length > 220) oscTrail.shift();

        // Top spring + mass bar
        const anchorX = w * 0.14;
        const beamY = h * 0.2;
        const massX = cx + oscState[0] * (w * 0.2);
        ctx.strokeStyle = inkSoft;
        ctx.beginPath();
        ctx.moveTo(anchorX, beamY - 14);
        ctx.lineTo(anchorX, beamY + 14);
        ctx.stroke();

        ctx.strokeStyle = inkMid;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        const coils = 12;
        ctx.moveTo(anchorX, beamY);
        for (let c = 1; c < coils; c++) {
          const px = anchorX + ((massX - anchorX - 16) * c) / coils;
          const py = beamY + (c % 2 === 0 ? -8 : 8);
          ctx.lineTo(px, py);
        }
        ctx.lineTo(massX - 14, beamY);
        ctx.stroke();

        ctx.fillStyle = inkStrong;
        ctx.fillRect(massX - 14, beamY - 12, 28, 24);

        // Phase axes
        ctx.strokeStyle = inkSoft;
        ctx.beginPath();
        ctx.moveTo(w * 0.12, cy);
        ctx.lineTo(w * 0.88, cy);
        ctx.moveTo(cx, h * 0.36);
        ctx.lineTo(cx, h * 0.92);
        ctx.stroke();

        for (let i = 1; i < oscTrail.length; i++) {
          const alpha = i / oscTrail.length;
          ctx.strokeStyle = isLight
            ? `rgba(9,9,11,${alpha * 0.8})`
            : `rgba(255,255,255,${alpha * 0.9})`;
          ctx.lineWidth = 1.9;
          ctx.beginPath();
          ctx.moveTo(oscTrail[i - 1][0], oscTrail[i - 1][1]);
          ctx.lineTo(oscTrail[i][0], oscTrail[i][1]);
          ctx.stroke();
        }
        ctx.fillStyle = inkStrong;
        ctx.beginPath();
        ctx.arc(sx, sy, 5.2, 0, Math.PI * 2);
        ctx.fill();

        if (frameTick % 8 === 0) {
          setHudLeft(`x = ${oscState[0].toFixed(2)} m  •  v = ${oscState[1].toFixed(2)} m/s`);
          setHudRight("Phase Spiral • RK2");
        }
      } else {
        const cols = 15;
        const rows = 9;
        ctx.strokeStyle = inkSoft;
        ctx.lineWidth = 1.1;
        for (let c = 0; c < cols; c++) {
          for (let r = 0; r < rows; r++) {
            const px = (w / (cols + 1)) * (c + 1);
            const py = (h / (rows + 1)) * (r + 1);
            const th = ((px - w * 0.5) / (w * 0.45)) * Math.PI;
            const om = -((py - h * 0.5) / (h * 0.42)) * 3.8;
            const dth = om;
            const dom = -4.5 * Math.sin(th) - 0.16 * om;
            const norm = Math.hypot(dth, dom) || 1;
            const dx = (dth / norm) * 12;
            const dy = -(dom / norm) * 12;
            ctx.beginPath();
            ctx.moveTo(px - dx * 0.45, py - dy * 0.45);
            ctx.lineTo(px + dx * 0.45, py + dy * 0.45);
            ctx.stroke();
          }
        }

        const dtStep = 0.025;
        for (let s = 0; s < 2; s++) {
          const [th, om] = fieldParticle;
          const dom = -4.5 * Math.sin(th) - 0.16 * om;
          fieldParticle = [th + dtStep * om, om + dtStep * dom];
          if (Math.hypot(fieldParticle[0], fieldParticle[1]) < 0.08) {
            fieldParticle = [2.65, 1.35];
            fieldTrail = [];
          }
        }
        const fpx = w * 0.5 + (fieldParticle[0] / Math.PI) * (w * 0.45);
        const fpy = h * 0.5 - (fieldParticle[1] / 3.8) * (h * 0.42);
        fieldTrail.push([fpx, fpy]);
        if (fieldTrail.length > 180) fieldTrail.shift();

        for (let i = 1; i < fieldTrail.length; i++) {
          const alpha = i / fieldTrail.length;
          ctx.strokeStyle = isLight
            ? `rgba(9,9,11,${alpha * 0.85})`
            : `rgba(255,255,255,${alpha * 0.92})`;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(fieldTrail[i - 1][0], fieldTrail[i - 1][1]);
          ctx.lineTo(fieldTrail[i][0], fieldTrail[i][1]);
          ctx.stroke();
        }
        ctx.fillStyle = inkStrong;
        ctx.beginPath();
        ctx.arc(fpx, fpy, 5.5, 0, Math.PI * 2);
        ctx.fill();

        if (frameTick % 8 === 0) {
          setHudLeft(`θ = ${fieldParticle[0].toFixed(2)} rad  •  ω = ${fieldParticle[1].toFixed(2)} rad/s`);
          setHudRight("Phase Flow Portrait");
        }
      }

      // Subtle interactive cursor reticle when hovering
      if (pointerRef.current.active) {
        const mx = pointerRef.current.nx * w;
        const my = pointerRef.current.ny * h;
        ctx.strokeStyle = isLight ? "rgba(9,9,11,0.16)" : "rgba(255,255,255,0.18)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(mx, 0);
        ctx.lineTo(mx, h);
        ctx.moveTo(0, my);
        ctx.lineTo(w, my);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      frameTick++;
      rafId = window.requestAnimationFrame(draw);
    };

    rafId = window.requestAnimationFrame(draw);
    return () => {
      window.cancelAnimationFrame(rafId);
      themeObserver.disconnect();
    };
  }, [mode]);

  const activeInfo = MODES.find((m) => m.id === mode)!;

  return (
    <div className="sci-panel hud-frame p-3.5 sm:p-4 flex flex-col gap-3">
      {/* Compact single-row mode switcher — never wraps awkwardly */}
      <div className="flex items-center justify-between gap-2">
        <div
          style={{
            borderColor: "var(--border-subtle)",
            backgroundColor: "var(--bg-surface-2)",
          }}
          className="inline-flex items-center rounded-full border p-0.5 gap-0.5 min-w-0"
        >
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMode(m.id)}
              title={m.label}
              className="rounded-full px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-all"
              style={
                mode === m.id
                  ? {
                      backgroundColor: "var(--btn-primary-bg)",
                      color: "var(--btn-primary-fg)",
                    }
                  : {
                      backgroundColor: "transparent",
                      color: "var(--text-muted)",
                    }
              }
            >
              {m.shortLabel}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={triggerPerturb}
          title="Perturb initial conditions"
          className="sci-btn-secondary py-1 px-2.5 text-[11px]"
        >
          <RotateCcw className="h-3 w-3" />
          Perturb
        </button>
      </div>

      <div
        onClick={triggerPerturb}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          pointerRef.current = {
            active: true,
            nx: (e.clientX - rect.left) / rect.width,
            ny: (e.clientY - rect.top) / rect.height,
          };
        }}
        onMouseLeave={() => {
          pointerRef.current.active = false;
        }}
        title="Click canvas to perturb initial conditions"
        style={{ borderColor: "var(--border-subtle)" }}
        className="relative overflow-hidden rounded-xl border cursor-crosshair"
      >
        <canvas
          ref={canvasRef}
          width={540}
          height={330}
          className="w-full h-[265px] sm:h-[300px] block object-cover"
        />
        <div className="pointer-events-none absolute top-3 left-3 rounded-full border border-white/15 bg-black/75 px-3 py-1 font-mono text-[10px] text-zinc-100 backdrop-blur-md">
          {activeInfo.eq}
        </div>
        <div className="pointer-events-none absolute bottom-3 right-3 rounded-full border border-white/10 bg-black/75 px-2.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-zinc-300 backdrop-blur-md">
          Click to perturb
        </div>
      </div>

      <div
        style={{ color: "var(--text-muted)" }}
        className="flex items-center justify-between gap-2 text-[11px] font-mono px-1"
      >
        <span className="truncate">{hudLeft}</span>
        <span
          style={{ color: "var(--text-primary)" }}
          className="shrink-0 text-[10px] font-semibold tracking-wider uppercase"
        >
          {hudRight}
        </span>
      </div>
    </div>
  );
}
