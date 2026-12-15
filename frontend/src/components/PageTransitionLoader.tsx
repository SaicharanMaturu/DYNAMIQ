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
          {/* Ambient spotlight & hairline grid */}
          <div
            className="pointer-events-none absolute inset-0"
            style={{
              backgroundImage:
                "radial-gradient(circle at center, rgba(255,255,255,0.09) 0%, transparent 56%), radial-gradient(circle at 1px 1px, rgba(255,255,255,0.05) 1px, transparent 0)",
              backgroundSize: "100% 100%, 28px 28px",
            }}
          />

          {/* Corner instrumentation reticles */}
          <div className="pointer-events-none absolute inset-6 sm:inset-10 hud-frame opacity-60" />

          {/* Precision Degree Reticle + Dual Counter-Rotating Gyroscope + Pendulum Mark */}
          <div className="relative flex items-center justify-center mb-8 h-36 w-36">
            <svg
              viewBox="0 0 140 140"
              className="absolute inset-0 h-full w-full text-white/20 animate-orbit-slow"
              fill="none"
            >
              <circle cx="70" cy="70" r="64" stroke="currentColor" strokeWidth="1" strokeDasharray="3 5" />
              <circle cx="70" cy="6" r="2.6" fill="#ffffff" />
              <line x1="70" y1="0" x2="70" y2="10" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
              <line x1="70" y1="130" x2="70" y2="140" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
              <line x1="0" y1="70" x2="10" y2="70" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
              <line x1="130" y1="70" x2="140" y2="70" stroke="rgba(255,255,255,0.6)" strokeWidth="1" />
            </svg>

            <div className="absolute inset-5 rounded-full border border-white/15 animate-orbit-reverse">
              <span className="block h-1.5 w-1.5 rounded-full bg-zinc-400 mx-auto -mt-0.5" />
            </div>

            <div className="relative h-16 w-16 rounded-2xl border border-white/30 bg-white/[0.04] backdrop-blur-md flex items-center justify-center shadow-[0_0_40px_rgba(255,255,255,0.14)]">
              <svg width="30" height="30" viewBox="0 0 28 28" fill="none" aria-hidden="true">
                <circle cx="14" cy="5.5" r="2" fill="#ffffff" />
                <line x1="14" y1="5.5" x2="19.5" y2="14.5" stroke="rgba(255,255,255,0.85)" strokeWidth="1.5" />
                <circle cx="19.5" cy="14.5" r="2.3" fill="#ffffff" />
                <line x1="19.5" y1="14.5" x2="11" y2="22" stroke="rgba(255,255,255,0.65)" strokeWidth="1.4" />
                <circle cx="11" cy="22" r="2.7" fill="#ffffff" />
              </svg>
            </div>
          </div>

          {/* Architectural Brand Lockup */}
          <div className="text-center space-y-2 relative">
            <div className="font-mono text-[10px] tracking-[0.28em] text-zinc-500 uppercase">
              V1.0 • PCAMD 2.0 • LAGRANGIAN AI
            </div>
            <h1 className="font-display text-3xl sm:text-4xl font-semibold tracking-[0.38em] text-white pl-[0.38em]">
              DYNAMIQ
            </h1>
            <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-zinc-400">
              From Mathematical Formulation to Discovery
            </p>
          </div>

          {/* Live Engine Pill Sequence */}
          <div className="mt-7 flex flex-wrap items-center justify-center gap-2 px-4">
            {BOOT_MODULES.map((mod, idx) => (
              <span
                key={mod}
                className={`rounded-full border px-2.5 py-0.5 font-mono text-[9px] tracking-widest transition-all duration-150 ${
                  idx <= activeIdx
                    ? "border-white/45 bg-white text-black font-semibold"
                    : "border-white/10 bg-white/[0.02] text-zinc-600"
                }`}
              >
                {mod}
              </span>
            ))}
          </div>

          {/* Razor-thin sweep line */}
          <div className="mt-6 w-60 h-[2px] rounded-full bg-zinc-900 overflow-hidden border border-white/10">
            <div className="h-full w-1/2 rounded-full bg-gradient-to-r from-transparent via-white to-transparent animate-shimmer" />
          </div>

          <span className="mt-4 font-mono text-[9px] tracking-[0.2em] text-zinc-600 uppercase">
            Click anywhere to enter
          </span>
        </div>
      )}
    </>
  );
}
