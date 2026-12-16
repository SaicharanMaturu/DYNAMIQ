"use client";

import React, { useCallback, useEffect, useState } from "react";
import { usePathname } from "next/navigation";

const BOOT_MODULES = ["SYMPY", "RK4 / VERLET", "PCAMD 2.0", "LNN", "OPENCV"];

export function PageTransitionLoader() {
  const pathname = usePathname();
  const [showSplash, setShowSplash] = useState(false);
  const [fading, setFading] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);
  const [navProgress, setNavProgress] = useState(false);

  const launchIntro = useCallback(() => {
    setFading(false);
    setActiveIdx(0);
    setShowSplash(true);
  }, []);

  // Show iconic opening splash on first tab load
  useEffect(() => {
    if (typeof window === "undefined") return;
    const seen = window.sessionStorage.getItem("dynamiq_intro_v3_shown");
    if (!seen) {
      launchIntro();
    }
    const onReplay = () => launchIntro();
    window.addEventListener("dynamiq:replay-intro", onReplay);
    return () => window.removeEventListener("dynamiq:replay-intro", onReplay);
  }, [launchIntro]);

  // Step through micro engine telemetry & dismiss cleanly
  useEffect(() => {
    if (!showSplash) return;
    const stepTimer = window.setInterval(() => {
      setActiveIdx((i) => Math.min(BOOT_MODULES.length - 1, i + 1));
    }, 170);
    const tFade = window.setTimeout(() => setFading(true), 950);
    const tHide = window.setTimeout(() => {
      setShowSplash(false);
      setFading(false);
      if (typeof window !== "undefined") {
        window.sessionStorage.setItem("dynamiq_intro_v3_shown", "1");
      }
    }, 1300);

    return () => {
      window.clearInterval(stepTimer);
      window.clearTimeout(tFade);
      window.clearTimeout(tHide);
    };
  }, [showSplash]);

  // Slim luminous white progress bar across route changes
  useEffect(() => {
    setNavProgress(true);
    const t = window.setTimeout(() => setNavProgress(false), 380);
    return () => window.clearTimeout(t);
  }, [pathname]);

  return (
    <>
      {navProgress && (
        <div className="fixed top-0 left-0 right-0 z-50 h-[2px] overflow-hidden bg-transparent pointer-events-none">
          <div className="h-full w-1/2 bg-gradient-to-r from-transparent via-zinc-200 to-transparent animate-shimmer" />
        </div>
      )}

      {showSplash && (
        <div
          onClick={() => setShowSplash(false)}
          className={`fixed inset-0 z-[100] flex flex-col items-center justify-center bg-black text-white transition-all duration-350 select-none ${
            fading ? "opacity-0 scale-[1.025] pointer-events-none" : "opacity-100 scale-100"
          }`}
        >
          {/* Ambient spotlight & hairline telemetry grid */}
          <div
            className="pointer-events-none absolute inset-0"
            style={{
              backgroundImage:
                "radial-gradient(ellipse 65% 55% at 50% 45%, rgba(34,211,238,0.13) 0%, rgba(167,139,250,0.06) 35%, transparent 68%), radial-gradient(circle at 1px 1px, rgba(255,255,255,0.06) 1px, transparent 0)",
              backgroundSize: "100% 100%, 30px 30px",
            }}
          />

          {/* Corner instrumentation reticles */}
          <div className="pointer-events-none absolute inset-6 sm:inset-12 hud-frame opacity-70" />

          {/* Precision Degree Reticle + Dual Counter-Rotating Gyroscope + Pendulum Mark */}
          <div className="relative flex items-center justify-center mb-10 h-44 w-44">
            <svg
              viewBox="0 0 140 140"
              className="absolute inset-0 h-full w-full text-cyan-300/35 animate-orbit-slow"
              fill="none"
            >
              <circle cx="70" cy="70" r="64" stroke="currentColor" strokeWidth="1" strokeDasharray="4 6" />
              <circle cx="70" cy="6" r="3" fill="#22d3ee" />
              <line x1="70" y1="0" x2="70" y2="11" stroke="rgba(255,255,255,0.7)" strokeWidth="1.2" />
              <line x1="70" y1="129" x2="70" y2="140" stroke="rgba(255,255,255,0.7)" strokeWidth="1.2" />
              <line x1="0" y1="70" x2="11" y2="70" stroke="rgba(255,255,255,0.7)" strokeWidth="1.2" />
              <line x1="129" y1="70" x2="140" y2="70" stroke="rgba(255,255,255,0.7)" strokeWidth="1.2" />
            </svg>

            <div className="absolute inset-6 rounded-full border border-violet-300/25 animate-orbit-reverse">
              <span className="block h-2 w-2 rounded-full bg-violet-300 mx-auto -mt-1 shadow-[0_0_12px_#a78bfa]" />
            </div>

            <div className="relative h-20 w-20 rounded-2xl border border-cyan-300/45 bg-white/[0.05] backdrop-blur-xl flex items-center justify-center shadow-[0_0_55px_rgba(34,211,238,0.28)]">
              <svg width="36" height="36" viewBox="0 0 28 28" fill="none" aria-hidden="true">
                <circle cx="14" cy="5.5" r="2.2" fill="#22d3ee" />
                <line x1="14" y1="5.5" x2="19.5" y2="14.5" stroke="rgba(255,255,255,0.9)" strokeWidth="1.6" />
                <circle cx="19.5" cy="14.5" r="2.5" fill="#ffffff" />
                <line x1="19.5" y1="14.5" x2="11" y2="22" stroke="rgba(167,139,250,0.85)" strokeWidth="1.5" />
                <circle cx="11" cy="22" r="2.9" fill="#a78bfa" />
              </svg>
            </div>
          </div>

          {/* Architectural Brand Lockup */}
          <div className="text-center space-y-3 relative px-4">
            <div className="font-mono text-xs tracking-[0.28em] text-cyan-300/80 uppercase">
              V2.0 • PCAMD 2.0 • LAGRANGIAN AI • UNIVERSAL VISION
            </div>
            <h1 className="hero-headline-gradient font-display text-4xl sm:text-6xl font-bold tracking-[0.34em] pl-[0.34em]">
              DYNAMIQ
            </h1>
            <p className="font-mono text-xs sm:text-sm uppercase tracking-[0.22em] text-zinc-300">
              From Mathematical Formulation to Physical Discovery
            </p>
          </div>

          {/* Live Engine Pill Sequence */}
          <div className="mt-8 flex flex-wrap items-center justify-center gap-2.5 px-4">
            {BOOT_MODULES.map((mod, idx) => (
              <span
                key={mod}
                className={`rounded-full border px-3.5 py-1 font-mono text-[11px] tracking-widest transition-all duration-150 ${
                  idx <= activeIdx
                    ? "border-cyan-300/60 bg-white text-black font-bold shadow-[0_0_20px_rgba(34,211,238,0.4)]"
                    : "border-white/15 bg-white/[0.03] text-zinc-500"
                }`}
              >
                {mod}
              </span>
            ))}
          </div>

          {/* Luminous Horizon Sweep Bar */}
          <div className="mt-7 w-72 h-[3px] rounded-full bg-zinc-900 overflow-hidden border border-white/15">
            <div className="h-full w-1/2 rounded-full bg-gradient-to-r from-transparent via-cyan-300 to-transparent animate-shimmer" />
          </div>

          <span className="mt-5 font-mono text-[11px] tracking-[0.22em] text-zinc-500 uppercase">
            Click anywhere to enter workspace
          </span>
        </div>
      )}
    </>
  );
}
