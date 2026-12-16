"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Activity,
  Atom,
  BookOpen,
  Bot,
  Brain,
  Calculator,
  CheckCircle2,
  Command,
  Compass,
  FlaskConical,
  GitCompare,
  History,
  Menu,
  Moon,
  Play,
  RotateCcw,
  Search,
  Sigma,
  Sparkles,
  Sun,
  Video,
  X,
} from "lucide-react";
import { apiRequest } from "@/lib/api";
import { PageTransitionLoader } from "./PageTransitionLoader";

const NAV_GROUPS = [
  {
    label: "Workspace",
    items: [
      { href: "/", title: "Home Overview", icon: Compass },
      { href: "/library", title: "Mechanics Library", icon: BookOpen },
    ],
  },
  {
    label: "Derivation & Solvers",
    items: [
      { href: "/derivation", title: "Math Derivation Lab", icon: Sigma },
      { href: "/simulation", title: "Physics Simulation Lab", icon: Play },
      { href: "/numerical", title: "Numerical Methods Lab", icon: Calculator },
      { href: "/validation", title: "Physics Validation Lab", icon: CheckCircle2 },
    ],
  },
  {
    label: "AI Discovery & Vision",
    items: [
      { href: "/discovery", title: "AI Equation Discovery", icon: Sparkles },
      { href: "/pcamd", title: "PCAMD 2.0 Research", icon: FlaskConical },
      { href: "/deep-learning", title: "Deep Learning (LNN)", icon: Brain },
      { href: "/vision", title: "Video-to-Physics Lab", icon: Video },
    ],
  },
  {
    label: "Experiments & Reports",
    items: [
      { href: "/comparison", title: "Model Comparison", icon: GitCompare },
      { href: "/experiments", title: "Experiment Workflow", icon: FlaskConical },
      { href: "/assistant", title: "Scientific Assistant", icon: Bot },
      { href: "/history", title: "History & Reports", icon: History },
    ],
  },
];

const ALL_NAV_ITEMS = NAV_GROUPS.flatMap((g) => g.items);

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [theme, setTheme] = useState<"obsidian" | "daylight">("obsidian");
  const [cmdOpen, setCmdOpen] = useState(false);
  const [cmdQuery, setCmdQuery] = useState("");
  const [cmdIdx, setCmdIdx] = useState(0);
  const cmdInputRef = useRef<HTMLInputElement | null>(null);
  const [health, setHealth] = useState<{
    status: string;
    gemini_configured?: boolean;
    gemini_model?: string | null;
    version?: string;
  } | null>(null);

  useEffect(() => {
    const saved = window.localStorage.getItem("dynamiq_theme");
    const next: "obsidian" | "daylight" = saved === "daylight" ? "daylight" : "obsidian";
    setTheme(next);
    document.documentElement.dataset.theme = next;
    document.documentElement.classList.toggle("dark", next === "obsidian");
  }, []);

  const toggleTheme = () => {
    const next: "obsidian" | "daylight" = theme === "obsidian" ? "daylight" : "obsidian";
    setTheme(next);
    window.localStorage.setItem("dynamiq_theme", next);
    document.documentElement.dataset.theme = next;
    document.documentElement.classList.toggle("dark", next === "obsidian");
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((o) => !o);
        setCmdQuery("");
        setCmdIdx(0);
      } else if (e.key === "Escape") {
        setCmdOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (cmdOpen) {
      window.setTimeout(() => cmdInputRef.current?.focus(), 20);
    }
  }, [cmdOpen]);

  const commandActions = useMemo(() => {
    const navCmds = ALL_NAV_ITEMS.map((item) => ({
      id: item.href,
      title: item.title,
      group: "Laboratories",
      icon: item.icon,
      run: () => router.push(item.href),
    }));
    const quickCmds = [
      {
        id: "theme-toggle",
        title: theme === "obsidian" ? "Switch to Pure White Theme" : "Switch to Full Black Obsidian Theme",
        group: "Appearance",
        icon: theme === "obsidian" ? Sun : Moon,
        run: () => toggleTheme(),
      },
      {
        id: "replay-intro",
        title: "Replay Boot Launch Animation",
        group: "Experience",
        icon: RotateCcw,
        run: () => window.dispatchEvent(new CustomEvent("dynamiq:replay-intro")),
      },
      {
        id: "quick-pendulum",
        title: "Simple Pendulum — Step-by-Step Derivation",
        group: "Quick Launch",
        icon: Sigma,
        run: () => router.push("/derivation?system=simple_pendulum"),
      },
      {
        id: "quick-double-pendulum",
        title: "Double Pendulum — 3D Chaos Simulation",
        group: "Quick Launch",
        icon: Play,
        run: () => router.push("/simulation?system=double_pendulum"),
      },
    ];
    const all = [...quickCmds, ...navCmds];
    const q = cmdQuery.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      (c) => c.title.toLowerCase().includes(q) || c.group.toLowerCase().includes(q)
    );
  }, [cmdQuery, theme, router]);

  useEffect(() => {
    apiRequest<{ status: string; gemini_configured: boolean; gemini_model: string | null; version: string }>("/api/health")
      .then(setHealth)
      .catch(() => setHealth({ status: "offline" }));
  }, []);

  const currentNav = ALL_NAV_ITEMS.find((item) => item.href === pathname);

  return (
    <div className="min-h-screen flex" style={{ color: "var(--text-secondary)" }}>
      <PageTransitionLoader />

      {/* Mobile backdrop */}
      {mobileOpen && (
        <div
          onClick={() => setMobileOpen(false)}
          className="fixed inset-0 z-30 bg-black/70 backdrop-blur-sm lg:hidden"
        />
      )}

      {/* Obsidian / Daylight Architectural Sidebar */}
      <aside
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
        className={`fixed inset-y-0 left-0 z-40 w-[276px] border-r backdrop-blur-2xl flex flex-col transition-transform duration-200 ease-out lg:static lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div
          style={{ borderColor: "var(--border-subtle)" }}
          className="flex items-center justify-between px-5 py-5 border-b"
        >
          <Link href="/" className="flex items-center gap-3.5 group">
            <div
              style={{
                backgroundColor: "var(--btn-primary-bg)",
                color: "var(--btn-primary-fg)",
              }}
              className="h-10 w-10 rounded-xl flex items-center justify-center transition-all duration-200 group-hover:scale-105 shadow-[0_0_24px_-6px_rgba(34,211,238,0.45)]"
            >
              <Atom className="h-5 w-5" />
            </div>
            <div>
              <div
                style={{ color: "var(--text-primary)" }}
                className="font-display text-base font-bold tracking-[0.16em]"
              >
                DYNAMIQ
              </div>
              <div style={{ color: "var(--text-muted)" }} className="text-xs font-mono tracking-wider uppercase">
                Physics &amp; AI Lab
              </div>
            </div>
          </Link>
          <button
            onClick={() => setMobileOpen(false)}
            className="lg:hidden rounded-lg p-2 hover:opacity-80 transition-opacity"
            style={{ color: "var(--text-muted)" }}
            aria-label="Close menu"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-4 py-6 space-y-6">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <div
                style={{ color: "var(--text-muted)" }}
                className="px-3.5 mb-2.5 text-[11px] font-mono font-bold uppercase tracking-[0.16em]"
              >
                {group.label}
              </div>
              <div className="space-y-1.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = pathname === item.href;
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      onClick={() => setMobileOpen(false)}
                      style={
                        active
                          ? {
                              backgroundColor: "var(--btn-primary-bg)",
                              color: "var(--btn-primary-fg)",
                            }
                          : { color: "var(--text-muted)" }
                      }
                      className={`flex items-center justify-between gap-3 rounded-xl px-3.5 py-2.5 text-[13.5px] font-medium transition-all duration-150 ${
                        active
                          ? "shadow-[0_8px_24px_-8px_rgba(34,211,238,0.4)] font-semibold"
                          : "hover:bg-white/[0.06] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      <span className="flex items-center gap-3 min-w-0">
                        <Icon className="h-4 w-4 shrink-0" />
                        <span className="truncate">{item.title}</span>
                      </span>
                      {active && (
                        <span className="h-1.5 w-1.5 rounded-full bg-cyan-400 shrink-0" />
                      )}
                    </Link>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div
          style={{
            borderColor: "var(--border-subtle)",
            backgroundColor: "var(--bg-canvas)",
          }}
          className="border-t p-4 text-xs space-y-2.5"
        >
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--text-muted)" }}>Engine Backend</span>
            <span
              className={`inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold ${
                health?.status === "ok" ? "text-emerald-400" : "text-amber-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === "ok" ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-amber-400 animate-pulse"
                }`}
              />
              {health?.status === "ok" ? "ONLINE" : "CONNECTING"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--text-muted)" }}>Gemini Assistant</span>
            <span
              style={{ color: "var(--text-primary)" }}
              className="font-mono text-[11px] font-semibold"
            >
              {health?.gemini_configured ? "ACTIVE" : "FALLBACK"}
            </span>
          </div>
          <button
            type="button"
            onClick={() => window.dispatchEvent(new CustomEvent("dynamiq:replay-intro"))}
            style={{
              borderColor: "var(--border-subtle)",
              color: "var(--text-muted)",
            }}
            className="mt-1 w-full rounded-xl border px-3 py-2 text-[11px] font-mono uppercase tracking-wider flex items-center justify-center gap-2 hover:border-cyan-400/50 hover:text-[var(--text-primary)] transition-all"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Replay Intro
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header
          style={{
            borderColor: "var(--border-subtle)",
            backgroundColor:
              theme === "daylight" ? "rgba(255, 255, 255, 0.88)" : "rgba(0, 0, 0, 0.84)",
          }}
          className="sticky top-0 z-30 border-b backdrop-blur-2xl px-6 lg:px-10 py-4 flex items-center justify-between gap-4"
        >
          <div className="flex items-center gap-3.5 min-w-0">
            <button
              onClick={() => setMobileOpen(true)}
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
              className="lg:hidden rounded-xl p-2 border transition-opacity hover:opacity-80"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-3 text-sm min-w-0">
              <span
                style={{ color: "var(--text-primary)" }}
                className="font-display text-base font-bold whitespace-nowrap hidden sm:inline"
              >
                {currentNav?.title || "DYNAMIQ Laboratory"}
              </span>
              <span style={{ color: "var(--text-muted)" }} className="hidden 2xl:inline">
                •
              </span>
              <span style={{ color: "var(--text-muted)" }} className="hidden 2xl:inline whitespace-nowrap text-xs font-mono uppercase tracking-wider">
                Computational Mechanics &amp; Physical Law Discovery
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => {
                setCmdQuery("");
                setCmdIdx(0);
                setCmdOpen(true);
              }}
              title="Open Quick Command Palette (Ctrl+K)"
              className="sci-btn-secondary py-2 px-3.5 text-xs hidden md:inline-flex"
            >
              <Search className="h-3.5 w-3.5" />
              <span>Quick Jump</span>
              <kbd className="ml-1 rounded border border-white/15 px-1.5 py-0.5 font-mono text-[10px] opacity-80">
                Ctrl K
              </kbd>
            </button>
            <button
              type="button"
              onClick={toggleTheme}
              title={theme === "obsidian" ? "Switch to Pure White theme" : "Switch to Full Black theme"}
              className="sci-btn-secondary py-2 px-3.5 text-xs"
            >
              {theme === "obsidian" ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-300" />
                  <span className="hidden sm:inline">White</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-cyan-700" />
                  <span className="hidden sm:inline">Black</span>
                </>
              )}
            </button>
            <Link href="/vision" className="sci-btn-secondary py-2 px-3.5 text-xs hidden sm:inline-flex">
              <Video className="h-3.5 w-3.5 text-cyan-400" />
              Video Lab
            </Link>
            <Link href="/experiments" className="sci-btn-primary py-2 px-4 text-xs">
              <Activity className="h-3.5 w-3.5" />
              Run Full Workflow
            </Link>
          </div>
        </header>

        <main className="flex-1 p-6 sm:p-8 lg:p-10 max-w-[1620px] w-full mx-auto">
          <div key={pathname} className="animate-page-enter">
            {children}
          </div>
        </main>
      </div>

      {/* Monochrome Ctrl+K Quick Command Palette */}
      {cmdOpen && (
        <div
          onClick={() => setCmdOpen(false)}
          className="fixed inset-0 z-50 flex items-start justify-center pt-[14vh] px-4 bg-black/75 backdrop-blur-md"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-strong)",
            }}
            className="w-full max-w-lg rounded-2xl border shadow-2xl overflow-hidden"
          >
            <div
              style={{ borderColor: "var(--border-subtle)" }}
              className="flex items-center gap-2.5 border-b px-4 py-3"
            >
              <Command className="h-4 w-4 shrink-0" style={{ color: "var(--text-muted)" }} />
              <input
                ref={cmdInputRef}
                value={cmdQuery}
                onChange={(e) => {
                  setCmdQuery(e.target.value);
                  setCmdIdx(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setCmdIdx((i) => Math.min(Math.max(0, commandActions.length - 1), i + 1));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setCmdIdx((i) => Math.max(0, i - 1));
                  } else if (e.key === "Enter" && commandActions[cmdIdx]) {
                    e.preventDefault();
                    commandActions[cmdIdx].run();
                    setCmdOpen(false);
                  }
                }}
                placeholder="Jump to lab, derivation, solver, or theme..."
                style={{ color: "var(--text-primary)" }}
                className="flex-1 bg-transparent text-sm outline-none placeholder:text-zinc-500"
              />
              <button
                type="button"
                onClick={() => setCmdOpen(false)}
                className="rounded border px-1.5 py-0.5 font-mono text-[10px]"
                style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
              >
                ESC
              </button>
            </div>

            <div className="max-h-72 overflow-y-auto p-2 space-y-1">
              {commandActions.length === 0 ? (
                <div className="py-8 text-center text-xs" style={{ color: "var(--text-muted)" }}>
                  No matching laboratory or action.
                </div>
              ) : (
                commandActions.map((act, idx) => {
                  const Icon = act.icon;
                  const active = idx === cmdIdx;
                  return (
                    <button
                      key={act.id}
                      type="button"
                      onMouseEnter={() => setCmdIdx(idx)}
                      onClick={() => {
                        act.run();
                        setCmdOpen(false);
                      }}
                      style={
                        active
                          ? {
                              backgroundColor: "var(--btn-primary-bg)",
                              color: "var(--btn-primary-fg)",
                            }
                          : { color: "var(--text-secondary)" }
                      }
                      className="w-full flex items-center justify-between gap-3 rounded-xl px-3 py-2 text-left text-xs transition-colors"
                    >
                      <span className="flex items-center gap-2.5 min-w-0">
                        <Icon className="h-4 w-4 shrink-0" />
                        <span className="font-medium truncate">{act.title}</span>
                      </span>
                      <span className="text-[10px] font-mono uppercase tracking-wider opacity-70 shrink-0">
                        {act.group}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
