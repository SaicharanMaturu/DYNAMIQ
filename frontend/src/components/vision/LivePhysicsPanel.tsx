"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Download,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Ruler,
  Sparkles,
  Square,
  Target,
  Video,
} from "lucide-react";
import { API_BASE_URL, apiRequest } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";

interface LivePhysicsPanelProps {
  onPromoteFramesToVision: (payload: {
    frames_b64: string[];
    fps: number;
    target_box: number[] | null;
    is_calibrated: boolean;
    pixels_per_meter: number | null;
    calib_point1: number[] | null;
    calib_point2: number[] | null;
    calib_length_m: number | null;
    filename: string;
  }) => Promise<void>;
}

interface LiveSample {
  t: number;
  u: number;
  v: number;
  confidence: number;
}

const MAX_RECORDED_FRAMES = 95;

export function LivePhysicsPanel({ onPromoteFramesToVision }: LivePhysicsPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);

  const [sourceMode, setSourceMode] = useState<"idle" | "webcam" | "synthetic_stream">("idle");
  const [statusState, setStatusState] = useState<"idle" | "running" | "paused" | "stopped">("idle");
  const [camError, setCamError] = useState<string | null>(null);

  // Selection & tracking state refs for zero-lag loop
  const targetBoxRef = useRef<{ x: number; y: number; w: number; h: number } | null>(null);
  const templatePatchRef = useRef<Float32Array | null>(null);
  const startMsRef = useRef<number>(0);
  const lastSampleMsRef = useRef<number>(0);
  const lastCaptureMsRef = useRef<number>(0);
  const synThetaRef = useRef<number>(0);

  const samplesRef = useRef<LiveSample[]>([]);
  const framesB64Ref = useRef<string[]>([]);

  const [targetBox, setTargetBox] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [samples, setSamples] = useState<LiveSample[]>([]);
  const [recordedFrames, setRecordedFrames] = useState<string[]>([]);
  const [replayIdx, setReplayIdx] = useState<number>(0);
  const [recordingEnabled, setRecordingEnabled] = useState<boolean>(true);

  // Live 2-pt calibration state
  const [toolMode, setToolMode] = useState<"select" | "calibrate">("select");
  const [calibP1, setCalibP1] = useState<[number, number] | null>(null);
  const [calibP2, setCalibP2] = useState<[number, number] | null>(null);
  const [calibLenM, setCalibLenM] = useState<string>("0.50");
  const [pixelsPerMeter, setPixelsPerMeter] = useState<number | null>(null);
  const [isCalibrated, setIsCalibrated] = useState<boolean>(false);

  // Live preliminary backend classification/kinematics
  const [prelim, setPrelim] = useState<any>(null);
  const [chartTab, setChartTab] = useState<"position" | "velocity" | "acceleration" | "trajectory">("position");
  const [promoting, setPromoting] = useState<boolean>(false);

  const dragStartRef = useRef<[number, number] | null>(null);

  const stopHardwareStream = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    return () => stopHardwareStream();
  }, [stopHardwareStream]);

  const extractGrayPatch = (
    ctx: CanvasRenderingContext2D,
    bx: number,
    by: number,
    bw: number,
    bh: number
  ): Float32Array => {
    const img = ctx.getImageData(bx, by, bw, bh).data;
    const out = new Float32Array(bw * bh);
    for (let i = 0; i < out.length; i++) {
      const p = i * 4;
      out[i] = 0.299 * img[p] + 0.587 * img[p + 1] + 0.114 * img[p + 2];
    }
    return out;
  };

  const trackTemplateWindow = (
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number
  ): { x: number; y: number; conf: number } | null => {
    const box = targetBoxRef.current;
    const tmpl = templatePatchRef.current;
    if (!box || !tmpl) return null;

    const searchPad = 24;
    const xMin = Math.max(0, Math.round(box.x - searchPad));
    const yMin = Math.max(0, Math.round(box.y - searchPad));
    const xMax = Math.min(width - box.w, Math.round(box.x + searchPad));
    const yMax = Math.min(height - box.h, Math.round(box.y + searchPad));

    const sw = xMax - xMin + box.w;
    const sh = yMax - yMin + box.h;
    if (sw <= box.w || sh <= box.h) return null;

    const patchData = ctx.getImageData(xMin, yMin, sw, sh).data;
    const gray = new Float32Array(sw * sh);
    for (let i = 0; i < gray.length; i++) {
      const p = i * 4;
      gray[i] = 0.299 * patchData[p] + 0.587 * patchData[p + 1] + 0.114 * patchData[p + 2];
    }

    let bestSad = Number.POSITIVE_INFINITY;
    let bestOx = Math.round(box.x - xMin);
    let bestOy = Math.round(box.y - yMin);

    const step = 2;
    for (let oy = 0; oy <= sh - box.h; oy += step) {
      for (let ox = 0; ox <= sw - box.w; ox += step) {
        let sad = 0;
        for (let py = 0; py < box.h; py += 2) {
          const rowG = (oy + py) * sw + ox;
          const rowT = py * box.w;
          for (let px = 0; px < box.w; px += 2) {
            sad += Math.abs(gray[rowG + px] - tmpl[rowT + px]);
          }
        }
        if (sad < bestSad) {
          bestSad = sad;
          bestOx = ox;
          bestOy = oy;
        }
      }
    }

    // Refine 1px neighborhood around coarse minimum
    let fBestOx = bestOx;
    let fBestOy = bestOy;
    let fBestSad = bestSad;
    for (let oy = Math.max(0, bestOy - 2); oy <= Math.min(sh - box.h, bestOy + 2); oy++) {
      for (let ox = Math.max(0, bestOx - 2); ox <= Math.min(sw - box.w, bestOx + 2); ox++) {
        let sad = 0;
        for (let py = 0; py < box.h; py += 2) {
          const rowG = (oy + py) * sw + ox;
          const rowT = py * box.w;
          for (let px = 0; px < box.w; px += 2) {
            sad += Math.abs(gray[rowG + px] - tmpl[rowT + px]);
          }
        }
        if (sad < fBestSad) {
          fBestSad = sad;
          fBestOx = ox;
          fBestOy = oy;
        }
      }
    }

    const nChecked = Math.ceil(box.h / 2) * Math.ceil(box.w / 2);
    const mad = fBestSad / Math.max(1, nChecked);
    const conf = Math.max(0, Math.min(1, 1 - mad / 65));
    const nx = xMin + fBestOx;
    const ny = yMin + fBestOy;
    targetBoxRef.current = { x: nx, y: ny, w: box.w, h: box.h };
    // Smooth EMA template adaptation when high confidence
    if (conf > 0.58) {
      const fresh = extractGrayPatch(ctx, nx, ny, box.w, box.h);
      for (let i = 0; i < tmpl.length; i++) {
        tmpl[i] = 0.85 * tmpl[i] + 0.15 * fresh[i];
      }
    }
    return { x: nx + box.w / 2, y: ny + box.h / 2, conf };
  };

  const fetchPreliminary = useCallback(async () => {
    const arr = samplesRef.current;
    if (arr.length < 8) return;
    try {
      const out = await apiRequest("/api/vision/live-prelim", {
        method: "POST",
        body: JSON.stringify({
          time: arr.map((s) => s.t),
          u_px: arr.map((s) => s.u),
          v_px: arr.map((s) => s.v),
          pixels_per_meter: pixelsPerMeter,
          is_calibrated: isCalibrated,
          width_px: 480,
          height_px: 320,
        }),
      });
      setPrelim(out);
    } catch {
      // keep live canvas smooth even if backend offline
    }
  }, [pixelsPerMeter, isCalibrated]);

  useEffect(() => {
    if (statusState !== "running") return;
    const id = window.setInterval(() => {
      void fetchPreliminary();
    }, 1100);
    return () => window.clearInterval(id);
  }, [statusState, fetchPreliminary]);

  const drawFrameLoop = useCallback(() => {
    if (statusState !== "running") return;
    const canvas = canvasRef.current;
    const off = offscreenRef.current;
    if (!canvas || !off) return;
    const ctx = canvas.getContext("2d");
    const offCtx = off.getContext("2d", { willReadFrequently: true });
    if (!ctx || !offCtx) return;

    const W = 480;
    const H = 320;
    const now = performance.now();
    if (startMsRef.current === 0) startMsRef.current = now;
    const elapsedS = (now - startMsRef.current) / 1000;

    if (sourceMode === "webcam" && videoRef.current && videoRef.current.readyState >= 2) {
      offCtx.drawImage(videoRef.current, 0, 0, W, H);
    } else if (sourceMode === "synthetic_stream") {
      // Honest live test stream: simulated damped pendulum rendering onto canvas so pipeline can be verified without webcam hardware
      offCtx.fillStyle = "#0a0e17";
      offCtx.fillRect(0, 0, W, H);
      offCtx.strokeStyle = "rgba(148,163,184,0.18)";
      offCtx.lineWidth = 1;
      for (let gx = 40; gx < W; gx += 40) {
        offCtx.beginPath();
        offCtx.moveTo(gx, 0);
        offCtx.lineTo(gx, H);
        offCtx.stroke();
      }
      for (let gy = 40; gy < H; gy += 40) {
        offCtx.beginPath();
        offCtx.moveTo(0, gy);
        offCtx.lineTo(W, gy);
        offCtx.stroke();
      }
      const L_px = 165;
      const th = 0.55 * Math.exp(-0.08 * elapsedS) * Math.cos(3.15 * elapsedS);
      synThetaRef.current = th;
      const pivX = W / 2;
      const pivY = 48;
      const bx = pivX + L_px * Math.sin(th);
      const by = pivY + L_px * Math.cos(th);
      offCtx.strokeStyle = "#cbd5e1";
      offCtx.lineWidth = 2;
      offCtx.beginPath();
      offCtx.moveTo(pivX, pivY);
      offCtx.lineTo(bx, by);
      offCtx.stroke();
      offCtx.fillStyle = "#22d3ee";
      offCtx.beginPath();
      offCtx.arc(bx, by, 14, 0, Math.PI * 2);
      offCtx.fill();
      offCtx.fillStyle = "#f8fafc";
      offCtx.font = "11px monospace";
      offCtx.fillText("SYNTHETIC LIVE STREAM (Damped Pendulum 165 px/m)", 12, H - 12);

      // Auto-seed box on first frame of synthetic test stream
      if (!targetBoxRef.current) {
        const bw = 34;
        const initBox = { x: Math.round(bx - bw / 2), y: Math.round(by - bw / 2), w: bw, h: bw };
        targetBoxRef.current = initBox;
        templatePatchRef.current = extractGrayPatch(offCtx, initBox.x, initBox.y, bw, bw);
        setTargetBox(initBox);
      }
    }

    // Store raw capture frame at ~18fps (cap at MAX_RECORDED_FRAMES) for backend promotion / replay
    if (recordingEnabled && now - lastCaptureMsRef.current >= 55 && framesB64Ref.current.length < MAX_RECORDED_FRAMES) {
      lastCaptureMsRef.current = now;
      framesB64Ref.current.push(off.toDataURL("image/jpeg", 0.72));
    }

    // Track object every ~33ms
    if (now - lastSampleMsRef.current >= 33) {
      lastSampleMsRef.current = now;
      const trk = trackTemplateWindow(offCtx, W, H);
      if (trk) {
        samplesRef.current = [...samplesRef.current.slice(-299), { t: elapsedS, u: trk.x, v: trk.y, confidence: trk.conf }];
        setSamples([...samplesRef.current]);
        setTargetBox(targetBoxRef.current ? { ...targetBoxRef.current } : null);
      }
      if (framesB64Ref.current.length !== recordedFrames.length) {
        setRecordedFrames([...framesB64Ref.current]);
      }
    }

    // Render annotated live view to display canvas
    ctx.drawImage(off, 0, 0, W, H);
    const pts = samplesRef.current;
    if (pts.length > 1) {
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p.u, p.v);
        else ctx.lineTo(p.u, p.v);
      });
      ctx.stroke();
    }
    if (targetBoxRef.current) {
      const b = targetBoxRef.current;
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2;
      ctx.strokeRect(b.x, b.y, b.w, b.h);
    }
    if (calibP1 && calibP2) {
      ctx.strokeStyle = "#a78bfa";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(calibP1[0], calibP1[1]);
      ctx.lineTo(calibP2[0], calibP2[1]);
      ctx.stroke();
    }

    rafRef.current = requestAnimationFrame(drawFrameLoop);
  }, [statusState, sourceMode, recordingEnabled, calibP1, calibP2, recordedFrames.length]);

  useEffect(() => {
    if (statusState === "running") {
      rafRef.current = requestAnimationFrame(drawFrameLoop);
    }
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [statusState, drawFrameLoop]);

  const startWebcam = async () => {
    setCamError(null);
    stopHardwareStream();
    samplesRef.current = [];
    framesB64Ref.current = [];
    targetBoxRef.current = null;
    templatePatchRef.current = null;
    startMsRef.current = 0;
    setSamples([]);
    setRecordedFrames([]);
    setPrelim(null);
    setTargetBox(null);

    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setCamError("Camera API unavailable in this browser context. Use HTTPS / localhost or run Synthetic Live Stream below.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 320, facingMode: "environment" }, audio: false });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setSourceMode("webcam");
      setStatusState("running");
    } catch (err: any) {
      setCamError(`Camera access blocked or not found (${err?.message || "Permission denied"}). You can test Live Physics using the Virtual Calibration Feed.`);
    }
  };

  const startSyntheticStream = () => {
    setCamError(null);
    stopHardwareStream();
    samplesRef.current = [];
    framesB64Ref.current = [];
    targetBoxRef.current = null;
    templatePatchRef.current = null;
    startMsRef.current = 0;
    setSamples([]);
    setRecordedFrames([]);
    setPrelim(null);
    setTargetBox(null);
    setSourceMode("synthetic_stream");
    setStatusState("running");
  };

  const handleStop = () => {
    stopHardwareStream();
    setStatusState("stopped");
    setReplayIdx(0);
    void fetchPreliminary();
  };

  const handleReset = () => {
    stopHardwareStream();
    samplesRef.current = [];
    framesB64Ref.current = [];
    targetBoxRef.current = null;
    templatePatchRef.current = null;
    startMsRef.current = 0;
    setSamples([]);
    setRecordedFrames([]);
    setPrelim(null);
    setTargetBox(null);
    setSourceMode("idle");
    setStatusState("idle");
  };

  const getCanvasCoords = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - rect.left) / rect.width) * 480, ((e.clientY - rect.top) / rect.height) * 320];
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = getCanvasCoords(e);
    if (toolMode === "calibrate") {
      if (!calibP1 || (calibP1 && calibP2)) {
        setCalibP1(pt);
        setCalibP2(null);
      } else {
        setCalibP2(pt);
        const pxDist = Math.hypot(pt[0] - calibP1[0], pt[1] - calibP1[1]);
        const meters = parseFloat(calibLenM);
        if (pxDist > 5 && meters > 0) {
          setPixelsPerMeter(pxDist / meters);
          setIsCalibrated(true);
        }
      }
      return;
    }
    dragStartRef.current = pt;
  };

  const handleCanvasMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (toolMode !== "select" || !dragStartRef.current || !offscreenRef.current) return;
    const p1 = dragStartRef.current;
    const p2 = getCanvasCoords(e);
    dragStartRef.current = null;

    const dx = Math.abs(p2[0] - p1[0]);
    const dy = Math.abs(p2[1] - p1[1]);
    const bw = dx > 12 ? Math.min(110, Math.round(dx)) : 36;
    const bh = dy > 12 ? Math.min(110, Math.round(dy)) : 36;
    const bx = dx > 12 ? Math.round(Math.min(p1[0], p2[0])) : Math.max(0, Math.round(p1[0] - bw / 2));
    const by = dy > 12 ? Math.round(Math.min(p1[1], p2[1])) : Math.max(0, Math.round(p1[1] - bh / 2));

    const offCtx = offscreenRef.current.getContext("2d", { willReadFrequently: true });
    if (!offCtx) return;
    const clampedBox = {
      x: Math.max(0, Math.min(480 - bw, bx)),
      y: Math.max(0, Math.min(320 - bh, by)),
      w: bw,
      h: bh,
    };
    targetBoxRef.current = clampedBox;
    templatePatchRef.current = extractGrayPatch(offCtx, clampedBox.x, clampedBox.y, bw, bh);
    setTargetBox(clampedBox);
  };

  const promoteToFullDiscovery = async () => {
    if (framesB64Ref.current.length < 8) return;
    setPromoting(true);
    try {
      const box = targetBoxRef.current;
      const dur = samplesRef.current.length > 1 ? samplesRef.current[samplesRef.current.length - 1].t : 2.5;
      const estFps = Math.max(10, Math.min(30, framesB64Ref.current.length / Math.max(dur, 0.5)));
      await onPromoteFramesToVision({
        frames_b64: framesB64Ref.current,
        fps: estFps,
        target_box: box ? [box.x, box.y, box.w, box.h] : null,
        is_calibrated: isCalibrated,
        pixels_per_meter: pixelsPerMeter,
        calib_point1: calibP1,
        calib_point2: calibP2,
        calib_length_m: parseFloat(calibLenM) || null,
        filename: sourceMode === "webcam" ? "webcam_live_experiment.mp4" : "live_stream_pendulum.mp4",
      });
    } finally {
      setPromoting(false);
    }
  };

  const exportLiveJson = () => {
    const blob = new Blob(
      [JSON.stringify({ sourceMode, isCalibrated, pixelsPerMeter, samples, prelim }, null, 2)],
      { type: "application/json" }
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `dynamiq_live_experiment_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const liveT = prelim?.series?.time || samples.map((s) => s.t);
  const posX = prelim?.series?.x || samples.map((s) => s.u);
  const posY = prelim?.series?.y || samples.map((s) => 320 - s.v);
  const velX = prelim?.series?.vx || [];
  const velY = prelim?.series?.vy || [];
  const accX = prelim?.series?.ax || [];
  const accY = prelim?.series?.ay || [];
  const unitLabel = prelim?.units || (isCalibrated ? "m" : "px");

  return (
    <div className="space-y-4">
      <div className="sci-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Radio className={`h-4 w-4 ${statusState === "running" ? "text-emerald-400 animate-pulse" : "text-cyan-400"}`} />
            <h2 className="text-sm font-semibold text-white">Real-Time Live Physics Capture Lab</h2>
            <span className="rounded-full border border-amber-500/40 bg-amber-950/30 px-2 py-0.5 text-[10px] font-mono text-amber-300">
              {statusState === "running" ? "LIVE STREAMING" : "PRELIMINARY TRACKER"}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Real-time optical patch tracking runs locally at interactive frame rates; promote recorded buffer to full OpenCV + PCAMD 2.0 discovery when stopped.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button onClick={startWebcam} className="sci-btn-primary text-xs">
            <Camera className="h-3.5 w-3.5" /> Start Live Webcam
          </button>
          <button onClick={startSyntheticStream} className="sci-btn-secondary text-xs">
            <Video className="h-3.5 w-3.5 text-cyan-400" /> Virtual Live Stream (No Camera)
          </button>
          {statusState === "running" && (
            <button onClick={() => setStatusState("paused")} className="sci-btn-secondary text-xs">
              <Pause className="h-3.5 w-3.5" /> Pause
            </button>
          )}
          {statusState === "paused" && (
            <button onClick={() => setStatusState("running")} className="sci-btn-secondary text-xs">
              <Play className="h-3.5 w-3.5 text-emerald-400" /> Resume
            </button>
          )}
          {(statusState === "running" || statusState === "paused") && (
            <button onClick={handleStop} className="sci-btn-secondary text-xs">
              <Square className="h-3.5 w-3.5 text-rose-400" /> Stop
            </button>
          )}
          <button onClick={handleReset} className="sci-btn-secondary text-xs">
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </button>
        </div>
      </div>

      {camError && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">{camError}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Live Viewport & Replay */}
        <div className="lg:col-span-6 sci-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex gap-1.5">
              <button
                onClick={() => setToolMode("select")}
                className={`px-2.5 py-1 rounded border text-[11px] inline-flex items-center gap-1 ${
                  toolMode === "select" ? "bg-cyan-500/20 border-cyan-500/50 text-cyan-200" : "border-slate-700 text-slate-300"
                }`}
              >
                <Target className="h-3 w-3" /> Select Object
              </button>
              <button
                onClick={() => setToolMode("calibrate")}
                className={`px-2.5 py-1 rounded border text-[11px] inline-flex items-center gap-1 ${
                  toolMode === "calibrate" ? "bg-violet-500/20 border-violet-500/50 text-violet-200" : "border-slate-700 text-slate-300"
                }`}
              >
                <Ruler className="h-3 w-3" /> 2-Pt Live Calib
              </button>
            </div>
            <div className="flex items-center gap-2 text-[11px] text-slate-400">
              <span>Ref (m):</span>
              <input
                type="number"
                step="0.05"
                value={calibLenM}
                onChange={(e) => setCalibLenM(e.target.value)}
                className="sci-input w-16 py-0.5 px-1.5 text-[11px]"
              />
              <span className="font-mono text-cyan-300">
                {isCalibrated && pixelsPerMeter ? `${pixelsPerMeter.toFixed(1)} px/m` : "Uncalibrated"}
              </span>
            </div>
          </div>

          <video ref={videoRef} playsInline muted className="hidden" />
          <canvas ref={offscreenRef} width={480} height={320} className="hidden" />

          {statusState === "stopped" && recordedFrames.length > 0 ? (
            <div className="space-y-2">
              <div className="text-[11px] text-emerald-300 font-mono flex items-center justify-between">
                <span>RECORDED REPLAY ({recordedFrames.length} frames captured)</span>
                <span>Frame {replayIdx + 1}/{recordedFrames.length}</span>
              </div>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={recordedFrames[Math.min(replayIdx, recordedFrames.length - 1)]}
                alt="Recorded experiment replay frame"
                className="w-full rounded border border-slate-800 bg-black aspect-[3/2] object-contain"
              />
              <input
                type="range"
                min={0}
                max={Math.max(0, recordedFrames.length - 1)}
                value={replayIdx}
                onChange={(e) => setReplayIdx(Number(e.target.value))}
                className="w-full accent-cyan-400"
              />
            </div>
          ) : (
            <canvas
              ref={canvasRef}
              width={480}
              height={320}
              onMouseDown={handleCanvasMouseDown}
              onMouseUp={handleCanvasMouseUp}
              className="w-full rounded border border-slate-800 bg-black cursor-crosshair aspect-[3/2]"
            />
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={recordingEnabled} onChange={(e) => setRecordingEnabled(e.target.checked)} className="accent-cyan-400" />
              Record frames for full OpenCV + PCAMD 2.0 promotion
            </label>
            <span>
              Tracked samples: <strong className="text-white font-mono">{samples.length}</strong> | Target box:{" "}
              <span className="font-mono text-cyan-300">{targetBox ? `${targetBox.w}x${targetBox.h}px` : "Click or drag on feed"}</span>
            </span>
          </div>

          <div className="flex flex-wrap gap-2 pt-1">
            <button
              onClick={promoteToFullDiscovery}
              disabled={promoting || recordedFrames.length < 8}
              className="sci-btn-primary text-xs disabled:opacity-40"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {promoting ? "Sending to OpenCV + PCAMD 2.0..." : "Analyze Recorded Buffer with PCAMD 2.0"}
            </button>
            <button onClick={exportLiveJson} disabled={samples.length === 0} className="sci-btn-secondary text-xs disabled:opacity-40">
              <Download className="h-3.5 w-3.5" /> Export Live JSON
            </button>
          </div>
        </div>

        {/* Live Telemetry & Preliminary Model */}
        <div className="lg:col-span-6 sci-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
            <div className="flex flex-wrap gap-1.5">
              {(["position", "velocity", "acceleration", "trajectory"] as const).map((tab) => (
                <button
                  key={tab}
                  onClick={() => setChartTab(tab)}
                  className={`px-2.5 py-1 rounded text-[11px] capitalize ${
                    chartTab === tab ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40" : "text-slate-400 hover:text-white"
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
            {prelim?.motion_classification && (
              <span className="text-[11px] font-mono text-emerald-300 inline-flex items-center gap-1">
                <CheckCircle2 className="h-3.5 w-3.5" />
                PRELIMINARY: {prelim.motion_classification.predicted_category} ({Math.round((prelim.motion_classification.confidence || 0) * 100)}%)
              </span>
            )}
          </div>

          {liveT.length >= 2 ? (
            <PlotlyChart
              height={280}
              xLabel={chartTab === "trajectory" ? `x (${unitLabel})` : "t (s)"}
              yLabel={
                chartTab === "trajectory"
                  ? `y (${unitLabel})`
                  : chartTab === "velocity"
                  ? `v (${unitLabel}/s)`
                  : chartTab === "acceleration"
                  ? `a (${unitLabel}/s^2)`
                  : `pos (${unitLabel})`
              }
              aspectEqual={chartTab === "trajectory"}
              traces={
                chartTab === "trajectory"
                  ? [{ x: posX, y: posY, name: "Live Path", mode: "lines+markers", line: { color: "#22d3ee" }, marker: { size: 4 } }]
                  : chartTab === "velocity"
                  ? [
                      { x: liveT, y: velX, name: `vx (${unitLabel}/s)`, line: { color: "#22d3ee" } },
                      { x: liveT, y: velY, name: `vy (${unitLabel}/s)`, line: { color: "#a78bfa" } },
                    ]
                  : chartTab === "acceleration"
                  ? [
                      { x: liveT, y: accX, name: `ax (${unitLabel}/s^2)`, line: { color: "#34d399" } },
                      { x: liveT, y: accY, name: `ay (${unitLabel}/s^2)`, line: { color: "#f59e0b" } },
                    ]
                  : [
                      { x: liveT, y: posX, name: `x (${unitLabel})`, line: { color: "#22d3ee" } },
                      { x: liveT, y: posY, name: `y (${unitLabel})`, line: { color: "#34d399" } },
                    ]
              }
            />
          ) : (
            <div className="h-[280px] flex items-center justify-center rounded border border-slate-800/80 bg-slate-950/60 text-xs text-slate-400">
              Start Live Webcam or Virtual Calibration Feed and click/drag an object to see real-time telemetry.
            </div>
          )}

          {prelim?.ready && (
            <div className="sci-subsurface p-3 grid grid-cols-3 gap-2 text-xs">
              <div>
                <div className="text-[10px] text-slate-400 uppercase">Prelim Speed</div>
                <div className="font-mono text-white">
                  {Number(prelim.preliminary_estimates?.mean_speed || 0).toFixed(2)} {unitLabel}/s
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400 uppercase">Dominant Freq</div>
                <div className="font-mono text-white">
                  {prelim.preliminary_estimates?.dominant_freq_hz != null
                    ? `${Number(prelim.preliminary_estimates.dominant_freq_hz).toFixed(3)} Hz`
                    : "n/a"}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400 uppercase">Prelim Gravity</div>
                <div className="font-mono text-white">
                  {prelim.preliminary_estimates?.gravity_g_m_s2 != null
                    ? `${Number(prelim.preliminary_estimates.gravity_g_m_s2).toFixed(2)} m/s^2`
                    : "n/a"}
                </div>
              </div>
              <div className="col-span-3 text-[11px] text-amber-300/90 border-t border-slate-800 pt-1.5">
                {prelim.status_note}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
