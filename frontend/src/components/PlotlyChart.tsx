"use client";

import React, { useEffect, useRef } from "react";

export interface PlotlyTrace {
  x: (number | string)[];
  y: number[];
  name?: string;
  type?: "scatter" | "bar";
  mode?: "lines" | "markers" | "lines+markers";
  line?: { color?: string; width?: number; dash?: "solid" | "dot" | "dash" };
  marker?: { color?: string; size?: number };
}

interface PlotlyChartProps {
  traces: PlotlyTrace[];
  title?: string;
  xLabel?: string;
  yLabel?: string;
  height?: number;
  yLog?: boolean;
  barmode?: "group" | "stack" | "relative";
}

export function PlotlyChart({
  traces,
  title,
  xLabel,
  yLabel,
  height = 300,
  yLog = false,
  barmode = "group",
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let plotlyRef: any = null;
    const el = containerRef.current;
    if (!el) return;

    const renderPlot = async () => {
      const Plotly = (await import("plotly.js-dist-min")).default;
      plotlyRef = Plotly;
      if (!active || !containerRef.current) return;

      const isLight = document.documentElement.dataset.theme === "daylight";
      const layout = {
        title: title
          ? { text: title, font: { color: isLight ? "#09090b" : "#ffffff", size: 13 }, y: 0.97 }
          : undefined,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: isLight ? "#fafafa" : "#050506",
        font: { color: isLight ? "#52525b" : "#a1a1aa", size: 11 },
        margin: { t: title ? 62 : 34, r: 16, b: 44, l: 54 },
        xaxis: {
          title: xLabel ? { text: xLabel, font: { size: 11 }, standoff: 8 } : undefined,
          gridcolor: isLight ? "#e4e4e7" : "#18181b",
          zerolinecolor: isLight ? "#a1a1aa" : "#3f3f46",
        },
        yaxis: {
          title: yLabel ? { text: yLabel, font: { size: 11 } } : undefined,
          type: yLog ? "log" : "linear",
          gridcolor: isLight ? "#e4e4e7" : "#18181b",
          zerolinecolor: isLight ? "#a1a1aa" : "#3f3f46",
        },
        legend: {
          orientation: "h",
          y: 1.02,
          yanchor: "bottom",
          x: 0,
          font: { size: 10, color: isLight ? "#18181b" : "#e4e4e7" },
        },
        hovermode: "x unified",
        barmode,
      };

      await Plotly.react(containerRef.current, traces as any, layout as any, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
      });
    };

    renderPlot();

    const themeObserver = new MutationObserver(() => {
      void renderPlot();
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    const ro = new ResizeObserver(() => {
      if (plotlyRef && containerRef.current) {
        plotlyRef.Plots.resize(containerRef.current);
      }
    });
    ro.observe(el);

    return () => {
      active = false;
      themeObserver.disconnect();
      ro.disconnect();
    };
  }, [traces, title, xLabel, yLabel, yLog, barmode]);

  return (
    <div
      ref={containerRef}
      style={{ height: `${height}px`, width: "100%" }}
      className="rounded-md overflow-hidden"
    />
  );
}
