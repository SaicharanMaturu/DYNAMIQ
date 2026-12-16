"use client";

import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { Download, Maximize2, Minimize2, RotateCcw } from "lucide-react";

export interface PlotlyTrace {
  x: (number | string)[];
  y: number[];
  name?: string;
  type?: "scatter" | "bar";
  mode?: "lines" | "markers" | "lines+markers";
  line?: {
    color?: string;
    width?: number;
    dash?: "solid" | "dot" | "dash" | "dashdot";
    shape?: "linear" | "spline";
    smoothing?: number;
  };
  marker?: {
    color?: string;
    size?: number;
    symbol?: string;
    line?: { color?: string; width?: number };
  };
  fill?: "none" | "tozeroy" | "tonexty";
  fillcolor?: string;
  opacity?: number;
  yaxis?: "y" | "y2";
  hovertemplate?: string;
}

interface PlotlyChartProps {
  traces: PlotlyTrace[];
  title?: string;
  subtitle?: string;
  xLabel?: string;
  yLabel?: string;
  y2Label?: string;
  height?: number;
  yLog?: boolean;
  allowLogToggle?: boolean;
  barmode?: "group" | "stack" | "relative";
  aspectEqual?: boolean;
  yInverted?: boolean;
  cursorX?: number | null;
  activeMarker?: { x: number; y: number; name?: string; color?: string } | null;
  hideToolbar?: boolean;
  onPointClick?: (point: { x: number | string; y: number; pointIndex: number }) => void;
}

const DEFAULT_PALETTE = [
  "#22d3ee",
  "#34d399",
  "#a78bfa",
  "#fbbf24",
  "#f472b6",
  "#60a5fa",
];

function renderPlotInto(
  Plotly: any,
  targetEl: HTMLDivElement,
  traces: PlotlyTrace[],
  opts: {
    xLabel?: string;
    yLabel?: string;
    y2Label?: string;
    useLogY: boolean;
    barmode: "group" | "stack" | "relative";
    aspectEqual?: boolean;
    yInverted?: boolean;
    cursorX?: number | null;
    activeMarker?: { x: number; y: number; name?: string; color?: string } | null;
  }
) {
  const isLight = document.documentElement.dataset.theme === "daylight";
  const fgPrimary = isLight ? "#09090b" : "#fafafa";
  const fgMuted = isLight ? "#52525b" : "#a1a1aa";
  const gridColor = isLight ? "rgba(9,9,11,0.08)" : "rgba(255,255,255,0.075)";
  const zeroColor = isLight ? "rgba(9,9,11,0.22)" : "rgba(255,255,255,0.2)";
  const spikeColor = isLight ? "rgba(8,145,178,0.55)" : "rgba(34,211,238,0.55)";
  const plotBg = isLight ? "#ffffff" : "#040406";

  const enrichedTraces: any[] = traces.map((tr, idx) => {
    const color = tr.line?.color || tr.marker?.color || DEFAULT_PALETTE[idx % DEFAULT_PALETTE.length];
    const clean: any = { ...tr };
    if (clean.marker === undefined) delete clean.marker;
    if (clean.line === undefined) delete clean.line;
    if (tr.type !== "bar") {
      clean.line = { width: 2.1, ...(tr.line || {}), color };
    }
    if (tr.marker || tr.type === "bar") {
      clean.marker = { ...(tr.marker || {}), color: tr.marker?.color || color };
    }
    return clean;
  });

  if (opts.activeMarker !== undefined) {
    const validPt = opts.activeMarker && Number.isFinite(opts.activeMarker.x) && Number.isFinite(opts.activeMarker.y);
    enrichedTraces.push({
      x: validPt ? [opts.activeMarker!.x] : [],
      y: validPt ? [opts.activeMarker!.y] : [],
      name: opts.activeMarker?.name || "Current Frame",
      meta: "active_cursor",
      showlegend: Boolean(validPt),
      type: "scatter",
      mode: "markers",
      marker: {
        color: opts.activeMarker?.color || (isLight ? "#09090b" : "#ffffff"),
        size: 10,
        line: { color: "#22d3ee", width: 2.5 },
      },
      hoverinfo: "x+y+name",
    });
  }

  const shapes: any[] = [];
  if (typeof opts.cursorX === "number" && Number.isFinite(opts.cursorX)) {
    shapes.push({
      type: "line",
      xref: "x",
      yref: "paper",
      x0: opts.cursorX,
      x1: opts.cursorX,
      y0: 0,
      y1: 1,
      line: {
        color: isLight ? "rgba(9,9,11,0.72)" : "rgba(255,255,255,0.75)",
        width: 1.5,
        dash: "dash",
      },
    });
  }

  const hasY2 = traces.some((t) => t.yaxis === "y2");

  const layout: Record<string, any> = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: plotBg,
    font: {
      family: "var(--font-inter), Inter, system-ui, sans-serif",
      color: fgMuted,
      size: 11,
    },
    margin: { t: 32, r: hasY2 ? 58 : 20, b: 54, l: 60 },
    xaxis: {
      title: opts.xLabel
        ? { text: opts.xLabel, font: { size: 11, color: fgPrimary }, standoff: 10 }
        : undefined,
      automargin: true,
      gridcolor: gridColor,
      zerolinecolor: zeroColor,
      tickfont: { family: "var(--font-mono), monospace", size: 10, color: fgMuted },
      showspikes: true,
      spikemode: "across",
      spikedash: "dot",
      spikethickness: 1,
      spikecolor: spikeColor,
      spikesnap: "cursor",
    },
    yaxis: {
      title: opts.yLabel
        ? { text: opts.yLabel, font: { size: 11, color: fgPrimary }, standoff: 8 }
        : undefined,
      automargin: true,
      type: opts.useLogY ? "log" : "linear",
      autorange: opts.yInverted ? "reversed" : true,
      scaleanchor: opts.aspectEqual ? "x" : undefined,
      scaleratio: opts.aspectEqual ? 1 : undefined,
      gridcolor: gridColor,
      zerolinecolor: zeroColor,
      tickfont: { family: "var(--font-mono), monospace", size: 10, color: fgMuted },
      showspikes: true,
      spikemode: "across",
      spikedash: "dot",
      spikethickness: 1,
      spikecolor: spikeColor,
    },
    ...(hasY2
      ? {
          yaxis2: {
            title: opts.y2Label ? { text: opts.y2Label, font: { size: 11, color: fgMuted } } : undefined,
            automargin: true,
            overlaying: "y",
            side: "right",
            showgrid: false,
            tickfont: { family: "var(--font-mono), monospace", size: 10, color: fgMuted },
          },
        }
      : {}),
    legend: {
      orientation: "h",
      y: 1.03,
      yanchor: "bottom",
      x: 0,
      bgcolor: "rgba(0,0,0,0)",
      font: { size: 10.5, color: fgPrimary },
    },
    hovermode: "x unified",
    hoverlabel: {
      bgcolor: isLight ? "#ffffff" : "#0b0b0f",
      bordercolor: isLight ? "rgba(9,9,11,0.2)" : "rgba(255,255,255,0.22)",
      font: {
        family: "var(--font-mono), monospace",
        size: 11,
        color: fgPrimary,
      },
    },
    shapes,
    barmode: opts.barmode,
  };

  return Plotly.react(targetEl, enrichedTraces, layout, {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "toImage"],
  });
}

export function PlotlyChart({
  traces,
  title,
  subtitle,
  xLabel,
  yLabel,
  y2Label,
  height = 300,
  yLog = false,
  allowLogToggle = false,
  barmode = "group",
  aspectEqual = false,
  yInverted = false,
  cursorX = null,
  activeMarker = null,
  hideToolbar = false,
  onPointClick,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const modalRef = useRef<HTMLDivElement | null>(null);
  const plotlyModRef = useRef<any>(null);
  const renderedRef = useRef<boolean>(false);
  const onPointClickRef = useRef(onPointClick);
  onPointClickRef.current = onPointClick;
  const cursorXRef = useRef(cursorX);
  cursorXRef.current = cursorX;
  const activeMarkerRef = useRef(activeMarker);
  activeMarkerRef.current = activeMarker;
  const [useLogY, setUseLogY] = useState<boolean>(yLog);
  const [expanded, setExpanded] = useState<boolean>(false);
  const uid = useId();

  useEffect(() => {
    setUseLogY(yLog);
  }, [yLog]);

  const drawMain = useCallback(async () => {
    const el = containerRef.current;
    if (!el) return;
    const Plotly = plotlyModRef.current || (await import("plotly.js-dist-min")).default;
    plotlyModRef.current = Plotly;
    await renderPlotInto(Plotly, el, traces, {
      xLabel,
      yLabel,
      y2Label,
      useLogY,
      barmode,
      aspectEqual,
      yInverted,
      cursorX: cursorXRef.current,
      activeMarker: activeMarkerRef.current,
    });
    renderedRef.current = true;
    const pEl = el as any;
    if (typeof pEl.removeAllListeners === "function") {
      pEl.removeAllListeners("plotly_click");
    }
    if (typeof pEl.on === "function" && onPointClickRef.current) {
      pEl.on("plotly_click", (evt: any) => {
        const pt = evt?.points?.[0];
        if (pt && onPointClickRef.current) {
          onPointClickRef.current({
            x: pt.x,
            y: Number(pt.y),
            pointIndex: Number(pt.pointIndex ?? 0),
          });
        }
      });
    }
  }, [traces, xLabel, yLabel, y2Label, useLogY, barmode, aspectEqual, yInverted]);

  // Fast <0.8ms cursor line / marker update without rebuilding chart DOM
  useEffect(() => {
    const el = containerRef.current;
    const Plotly = plotlyModRef.current;
    if (!el || !Plotly || !renderedRef.current) return;
    const isLight = document.documentElement.dataset.theme === "daylight";
    const shapes =
      typeof cursorX === "number" && Number.isFinite(cursorX)
        ? [
            {
              type: "line",
              xref: "x",
              yref: "paper",
              x0: cursorX,
              x1: cursorX,
              y0: 0,
              y1: 1,
              line: {
                color: isLight ? "rgba(9,9,11,0.72)" : "rgba(255,255,255,0.75)",
                width: 1.5,
                dash: "dash",
              },
            },
          ]
        : [];
    try {
      void Plotly.relayout(el, { shapes });
      if (activeMarker && Number.isFinite(activeMarker.x) && Number.isFinite(activeMarker.y)) {
        const mIdx = (el as any).data ? (el as any).data.length - 1 : -1;
        if (mIdx >= 0 && (el as any).data[mIdx]?.meta === "active_cursor") {
          void Plotly.restyle(el, { x: [[activeMarker.x]], y: [[activeMarker.y]] }, [mIdx]);
        }
      }
    } catch {
      // ignore concurrent dispose
    }
  }, [cursorX, activeMarker]);

  useEffect(() => {
    let active = true;
    const el = containerRef.current;
    if (!el) return;

    const run = async () => {
      if (!active) return;
      await drawMain();
    };
    void run();

    const themeObserver = new MutationObserver(() => {
      void drawMain();
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    const ro = new ResizeObserver(() => {
      if (plotlyModRef.current && containerRef.current) {
        plotlyModRef.current.Plots.resize(containerRef.current);
      }
    });
    ro.observe(el);

    return () => {
      active = false;
      themeObserver.disconnect();
      ro.disconnect();
    };
  }, [drawMain]);

  useEffect(() => {
    if (!expanded) return;
    let active = true;
    const drawModal = async () => {
      const mel = modalRef.current;
      if (!mel) return;
      const Plotly = plotlyModRef.current || (await import("plotly.js-dist-min")).default;
      plotlyModRef.current = Plotly;
      if (!active) return;
      await renderPlotInto(Plotly, mel, traces, {
        xLabel,
        yLabel,
        y2Label,
        useLogY,
        barmode,
        aspectEqual,
        yInverted,
        cursorX,
        activeMarker,
      });
    };
    void drawModal();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      active = false;
      window.removeEventListener("keydown", onKey);
    };
  }, [expanded, traces, xLabel, yLabel, y2Label, useLogY, barmode, aspectEqual, yInverted, cursorX, activeMarker]);

  const handleReset = () => {
    const target = expanded ? modalRef.current : containerRef.current;
    if (plotlyModRef.current && target) {
      plotlyModRef.current.relayout(target, {
        "xaxis.autorange": true,
        "yaxis.autorange": yInverted ? "reversed" : true,
      });
    }
  };

  const handleDownload = async () => {
    const target = expanded ? modalRef.current : containerRef.current;
    if (!plotlyModRef.current || !target) return;
    const safeName = (title || "dynamiq-chart")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    await plotlyModRef.current.downloadImage(target, {
      format: "png",
      width: 1400,
      height: 760,
      scale: 2,
      filename: safeName || `dynamiq-plot-${uid.replace(/:/g, "")}`,
    });
  };

  const canLog = useMemo(() => {
    if (!allowLogToggle && !yLog) return false;
    return traces.some((t) => t.y.some((v) => typeof v === "number" && v > 0));
  }, [allowLogToggle, yLog, traces]);

  return (
    <>
      <div className="sci-subsurface p-3 space-y-2">
        {(title || subtitle || !hideToolbar) && (
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="min-w-0">
              {title && (
                <div
                  style={{ color: "var(--text-primary)" }}
                  className="font-heading text-xs font-semibold tracking-tight truncate"
                >
                  {title}
                </div>
              )}
              {subtitle && (
                <div style={{ color: "var(--text-muted)" }} className="text-[10px] font-mono truncate">
                  {subtitle}
                </div>
              )}
            </div>

            {!hideToolbar && (
              <div className="flex items-center gap-1">
                {canLog && (
                  <button
                    type="button"
                    onClick={() => setUseLogY((v) => !v)}
                    className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] transition-colors ${
                      useLogY ? "sci-pill-info" : "border-white/10 text-slate-400 hover:text-white"
                    }`}
                    title="Toggle Logarithmic Y Axis"
                  >
                    {useLogY ? "LOG" : "LIN"}
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleReset}
                  title="Reset zoom"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
                  className="rounded-md border p-1 hover:opacity-90 transition-opacity"
                >
                  <RotateCcw className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  onClick={handleDownload}
                  title="Export 2x PNG chart"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
                  className="rounded-md border p-1 hover:opacity-90 transition-opacity"
                >
                  <Download className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  onClick={() => setExpanded(true)}
                  title="Expand chart fullscreen"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
                  className="rounded-md border p-1 hover:opacity-90 transition-opacity"
                >
                  <Maximize2 className="h-3 w-3" />
                </button>
              </div>
            )}
          </div>
        )}

        <div
          ref={containerRef}
          style={{ height: `${height}px`, width: "100%" }}
          className="rounded-lg overflow-hidden"
        />
      </div>

      {expanded && (
        <div
          onClick={() => setExpanded(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-md p-4 sm:p-8"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="sci-panel w-full max-w-6xl p-4 sm:p-6 space-y-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div style={{ color: "var(--text-primary)" }} className="font-heading text-base font-semibold">
                  {title || "Scientific Graph Inspector"}
                </div>
                {subtitle && (
                  <div style={{ color: "var(--text-muted)" }} className="text-xs font-mono">
                    {subtitle}
                  </div>
                )}
              </div>
              <div className="flex items-center gap-2">
                {canLog && (
                  <button
                    type="button"
                    onClick={() => setUseLogY((v) => !v)}
                    className="sci-btn-secondary py-1 px-2.5 text-xs font-mono"
                  >
                    Scale: {useLogY ? "Logarithmic" : "Linear"}
                  </button>
                )}
                <button type="button" onClick={handleReset} className="sci-btn-secondary py-1 px-2.5 text-xs">
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset Zoom
                </button>
                <button type="button" onClick={handleDownload} className="sci-btn-secondary py-1 px-2.5 text-xs">
                  <Download className="h-3.5 w-3.5" />
                  Export PNG
                </button>
                <button type="button" onClick={() => setExpanded(false)} className="sci-btn-primary py-1 px-3 text-xs">
                  <Minimize2 className="h-3.5 w-3.5" />
                  Close
                </button>
              </div>
            </div>
            <div ref={modalRef} style={{ height: "70vh", width: "100%" }} className="rounded-xl overflow-hidden" />
          </div>
        </div>
      )}
    </>
  );
}
