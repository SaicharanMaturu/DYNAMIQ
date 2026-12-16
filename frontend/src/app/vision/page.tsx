"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Camera,
  CheckCircle2,
  Download,
  Film,
  Focus,
  Grid,
  MousePointer2,
  Pause,
  Play,
  RefreshCw,
  Ruler,
  SkipBack,
  SkipForward,
  Sparkles,
  Square,
  Target,
  Upload,
} from "lucide-react";
import { API_BASE_URL, apiRequest, saveLocalDataset, saveVisionHandoff } from "@/lib/api";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";
import { LivePhysicsPanel } from "@/components/vision/LivePhysicsPanel";
import { DiscoveryCompetitionPanel, HierarchicalMathPanel, UnderstandingPanel } from "@/components/vision/VisionDeepPanels";

const MOTION_CATEGORIES = [
  ["auto", "Auto-Classify Motion"],
  ["projectile", "Projectile Motion"],
  ["simple_pendulum", "Simple Pendulum"],
  ["spring_mass", "Spring-Mass Oscillation"],
  ["damped_oscillation", "Damped Oscillation"],
  ["double_pendulum", "Double Pendulum"],
  ["rotational_motion", "Rotational Motion"],
  ["circular_motion", "Circular Motion"],
  ["collision_bouncing", "Collision & Bouncing"],
  ["linear_motion", "Linear / Rolling Motion"],
  ["nonlinear_motion", "Nonlinear Oscillator"],
  ["unknown", "Unknown Physics (Data-Driven)"],
] as const;

const WORLD_UNIT_SQUARE = [
  [0, 1],
  [1, 1],
  [1, 0],
  [0, 0],
];

async function extractBrowserFrames(file: File, maxFrames = 85): Promise<{ frames_b64: string[]; fps: number }> {
  const url = URL.createObjectURL(file);
  try {
    const vid = document.createElement("video");
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = "auto";
    vid.src = url;
    await new Promise<void>((resolve, reject) => {
      vid.onloadedmetadata = () => resolve();
      vid.onerror = () => reject(new Error("Browser could not decode this video format; try MP4 (H.264) or WebM."));
    });
    const dur = Math.max(0.2, Math.min(vid.duration || 3.0, 12.0));
    const count = Math.min(maxFrames, Math.max(12, Math.round(dur * 20)));
    const fps = count / dur;
    const scale = Math.min(1, 380 / Math.max(vid.videoWidth || 380, 1));
    const cw = Math.max(160, Math.round((vid.videoWidth || 380) * scale));
    const ch = Math.max(120, Math.round((vid.videoHeight || 285) * scale));
    const canvas = document.createElement("canvas");
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    const out: string[] = [];
    let totalBytes = 0;
    for (let i = 0; i < count; i++) {
      const targetT = Math.min(dur - 0.01, (i / Math.max(1, count - 1)) * dur);
      vid.currentTime = targetT;
      await new Promise<void>((res) => {
        vid.onseeked = () => res();
      });
      if (ctx) {
        ctx.drawImage(vid, 0, 0, cw, ch);
        const frameStr = canvas.toDataURL("image/jpeg", 0.58);
        if (totalBytes + frameStr.length > 3_100_000) break;
        totalBytes += frameStr.length;
        out.push(frameStr);
      }
    }
    return { frames_b64: out, fps: out.length / dur };
  } finally {
    URL.revokeObjectURL(url);
  }
}

export default function VideoToPhysicsLabPage() {
  const [workspaceMode, setWorkspaceMode] = useState<"video" | "live">("video");
  const [activeStage, setActiveStage] = useState<number>(1);

  const [analysis, setAnalysis] = useState<any>(null);
  const [physicsRes, setPhysicsRes] = useState<any>(null);
  const [chartTab, setChartTab] = useState<"trajectory" | "position" | "velocity" | "acceleration">("trajectory");

  // Tracker & calibration controls
  const [trackerMethod, setTrackerMethod] = useState<string>("auto_motion");
  const [motionModel, setMotionModel] = useState<string>("auto");
  const [originMode, setOriginMode] = useState<string>("bottom_left");
  const [useKalman, setUseKalman] = useState<boolean>(false);
  const [compensateCam, setCompensateCam] = useState<boolean>(true);
  const [smoothingMethod, setSmoothingMethod] = useState<string>("savgol");
  const [isCalibrated, setIsCalibrated] = useState<boolean>(true);
  const [pixelsPerMeter, setPixelsPerMeter] = useState<string>("180");
  const [cameraTiltDeg, setCameraTiltDeg] = useState<string>("0");
  const [lensK1, setLensK1] = useState<string>("0");
  const [hsvPreset, setHsvPreset] = useState<"amber" | "cyan">("amber");

  // Interactive canvas tools & annotations
  const [canvasTool, setCanvasTool] = useState<"inspect" | "ruler" | "homography" | "ref_box" | "roi" | "multi_target" | "manual_fix">("inspect");
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [calibP1, setCalibP1] = useState<[number, number] | null>(null);
  const [calibP2, setCalibP2] = useState<[number, number] | null>(null);
  const [calibLengthM, setCalibLengthM] = useState<string>("1.0");
  const [homographyPts, setHomographyPts] = useState<[number, number][]>([]);
  const [homographySideM, setHomographySideM] = useState<string>("1.0");
  const [refBox, setRefBox] = useState<[number, number, number, number] | null>(null);
  const [refLengthM, setRefLengthM] = useState<string>("0.50");
  const [roi, setRoi] = useState<[number, number, number, number] | null>(null);
  const [targetBoxes, setTargetBoxes] = useState<[number, number, number, number][]>([]);
  const [targetPoints, setTargetPoints] = useState<[number, number][]>([]);
  const [manualPoints, setManualPoints] = useState<Record<string, [number, number]>>({});
  const [boxDragStart, setBoxDragStart] = useState<[number, number] | null>(null);

  // Playback cursor synchronized with charts + double-buffered memory canvas cache
  const [framePosIdx, setFramePosIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [reanalyzing, setReanalyzing] = useState<boolean>(false);
  const [discovering, setDiscovering] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [framesMap, setFramesMap] = useState<Record<string, string>>({});
  const [canvasReadyTick, setCanvasReadyTick] = useState<number>(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const decodedImgCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const [uploadedFileName, setUploadedFileName] = useState<string>("");

  const syncControlsFromResult = (res: any, replaceFrames = true) => {
    const vm = res?.video_metadata || {};
    if (vm.tracker_method) setTrackerMethod(vm.tracker_method);
    if (vm.origin_mode) setOriginMode(vm.origin_mode);
    if (vm.smoothing_method) setSmoothingMethod(vm.smoothing_method);
    setIsCalibrated(Boolean(vm.is_calibrated));
    if (vm.pixels_per_meter) setPixelsPerMeter(String(Number(vm.pixels_per_meter).toFixed(2)));
    if (res?.parameter_inference?.motion_model) setMotionModel("auto");

    const incoming = res?.client_frames_b64;
    if (replaceFrames) {
      decodedImgCacheRef.current.clear();
    }
    if (incoming && typeof incoming === "object") {
      const nextEntries: Record<string, string> = {};
      Object.entries(incoming).forEach(([k, v]) => {
        if (typeof v === "string" && v.startsWith("data:image")) {
          nextEntries[String(k)] = v;
          if (!decodedImgCacheRef.current.has(String(k))) {
            const img = new Image();
            img.onload = () => setCanvasReadyTick((t) => t + 1);
            img.src = v;
            decodedImgCacheRef.current.set(String(k), img);
          }
        }
      });
      setFramesMap((prev) => (replaceFrames ? nextEntries : { ...prev, ...nextEntries }));
    } else if (replaceFrames) {
      setFramesMap({});
    }
  };

  const loadSample = async (scenario: string) => {
    setUploadedFileName("");
    setLoading(true);
    setPlaying(false);
    setError(null);
    setPhysicsRes(null);
    setTargetBoxes([]);
    setTargetPoints([]);
    setManualPoints({});
    setRoi(null);
    setHomographyPts([]);
    setRefBox(null);
    setCalibP1(null);
    setCalibP2(null);
    try {
      const defTracker =
        scenario === "double_pendulum"
          ? "dual_color"
          : scenario === "bouncing_ball" || scenario === "collision"
          ? "auto_motion"
          : "auto_motion";
      const res = await apiRequest("/api/vision/sample", {
        method: "POST",
        body: JSON.stringify({
          scenario,
          tracker_method: defTracker,
          use_kalman: useKalman,
          compensate_camera_motion: compensateCam,
          smoothing_method: smoothingMethod,
          is_calibrated: true,
        }),
      });
      setAnalysis(res);
      syncControlsFromResult(res);
      setFramePosIdx(0);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadSample("pendulum");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadedFileName(file.name);
    setLoading(true);
    setPlaying(false);
    setError(null);
    setPhysicsRes(null);
    setTargetBoxes([]);
    setTargetPoints([]);
    setManualPoints({});
    setRoi(null);
    setHomographyPts([]);
    setRefBox(null);
    setCalibP1(null);
    setCalibP2(null);

    // Reset stale demo settings so real uploaded video starts with zero-color universal auto tracking & uncalibrated safety
    const upTracker = "auto_motion";
    const upMotion = "auto";
    const upOrigin = "bottom_left";
    const upCalibrated = false;
    setTrackerMethod(upTracker);
    setMotionModel(upMotion);
    setOriginMode(upOrigin);
    setIsCalibrated(upCalibrated);

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("tracker_method", upTracker);
      fd.append("motion_model", upMotion);
      fd.append("origin_mode", upOrigin);
      fd.append("use_kalman", String(useKalman));
      fd.append("compensate_camera_motion", String(compensateCam));
      fd.append("smoothing_method", smoothingMethod);
      fd.append("is_calibrated", String(upCalibrated));
      fd.append("camera_tilt_deg", cameraTiltDeg || "0");
      fd.append("lens_k1", lensK1 || "0");
      if (hsvPreset === "cyan") {
        fd.append("hsv_h_min", "85");
        fd.append("hsv_h_max", "115");
      }

      try {
        const res = await apiRequest("/api/vision/upload", { method: "POST", body: fd });
        setAnalysis(res);
        syncControlsFromResult(res);
        setFramePosIdx(0);
      } catch (uploadErr: any) {
        // Fallback: browser frame extraction for oversized/serverless deployments
        const { frames_b64, fps } = await extractBrowserFrames(file, 85);
        const res = await apiRequest("/api/vision/analyze-frames", {
          method: "POST",
          body: JSON.stringify({
            filename: file.name,
            fps,
            frames_b64,
            tracker_method: upTracker,
            pixels_per_meter: null,
            origin_mode: upOrigin,
            motion_model: upMotion,
            use_kalman: useKalman,
            compensate_camera_motion: compensateCam,
            smoothing_method: smoothingMethod,
            is_calibrated: upCalibrated,
            camera_tilt_deg: Number(cameraTiltDeg) || 0,
            lens_k1: Number(lensK1) || 0,
          }),
        });
        setAnalysis(res);
        syncControlsFromResult(res);
        setFramePosIdx(0);
        if (!res?.video_id && uploadErr) throw uploadErr;
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      e.target.value = "";
      setLoading(false);
    }
  };

  const triggerReanalyze = async (overrideMotion?: string) => {
    if (!analysis?.video_id) return;
    setReanalyzing(true);
    setPlaying(false);
    setError(null);
    setPhysicsRes(null);
    const effMotion = overrideMotion ?? motionModel;
    if (overrideMotion) setMotionModel(overrideMotion);
    try {
      const worldPts =
        homographyPts.length === 4
          ? WORLD_UNIT_SQUARE.map(([wx, wy]) => [wx * (Number(homographySideM) || 1.0), wy * (Number(homographySideM) || 1.0)])
          : null;
      const bodyPayload = {
        tracker_method: trackerMethod,
        motion_model: effMotion,
        is_calibrated: isCalibrated || homographyPts.length === 4 || refBox !== null || (calibP1 !== null && calibP2 !== null),
        pixels_per_meter: Number(pixelsPerMeter) > 0 ? Number(pixelsPerMeter) : null,
        calib_point1: calibP1,
        calib_point2: calibP2,
        calib_length_m: Number(calibLengthM) || null,
        homography_img_pts: homographyPts.length === 4 ? homographyPts : null,
        homography_world_pts_m: worldPts,
        ref_bbox_px: refBox,
        ref_length_m: refBox ? Number(refLengthM) || 0.5 : null,
        lens_k1: Number(lensK1) || 0,
        camera_tilt_deg: Number(cameraTiltDeg) || 0,
        origin_mode: originMode,
        use_kalman: useKalman,
        compensate_camera_motion: compensateCam,
        smoothing_method: smoothingMethod,
        hsv_lower: hsvPreset === "cyan" ? [85, 100, 100] : [5, 100, 100],
        hsv_upper: hsvPreset === "cyan" ? [115, 255, 255] : [30, 255, 255],
        roi,
        target_boxes: targetBoxes.length > 0 ? targetBoxes : null,
        target_points: targetPoints.length > 0 ? targetPoints : null,
        manual_points: Object.keys(manualPoints).length > 0 ? manualPoints : null,
      };
      const res = await apiRequest(`/api/vision/reanalyze/${analysis.video_id}`, {
        method: "POST",
        body: JSON.stringify(bodyPayload),
      });
      setAnalysis(res);
      syncControlsFromResult(res, false);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setReanalyzing(false);
    }
  };

  const runDiscoveryBridge = async () => {
    if (!analysis?.video_id) return;
    setDiscovering(true);
    setError(null);
    try {
      const { client_frames_b64: _omitFrames, preview_frames: _omitPrev, ...cleanSnapshot } = analysis;
      const res = await apiRequest(`/api/vision/to-physics/${analysis.video_id}`, {
        method: "POST",
        body: JSON.stringify({
          system_id: motionModel === "auto" ? null : motionModel,
          allow_dimensionless_pendulum: true,
          analysis_snapshot: cleanSnapshot,
        }),
      });
      setPhysicsRes(res);
      setActiveStage(5);

      if (res.dataset_id) {
        saveLocalDataset({
          id: res.dataset_id,
          name: `Vision Track (${analysis.video_metadata?.filename || analysis.video_id})`,
          source_type: "vision",
          system_id: res.system_id,
          row_count: analysis.trajectory?.time?.length || 0,
          created_at: new Date().toISOString(),
        });
      }
      saveVisionHandoff({
        video_id: res.video_id,
        system_id: res.system_id,
        dataset_id: res.dataset_id,
        is_calibrated: res.is_calibrated,
        parameters: res.estimated_parameters,
        initial_conditions: res.estimated_initial_conditions,
        motion_category: analysis?.motion_classification?.predicted_category,
        pcamd_v2: res.pcamd_v2,
        model_competition: res.model_competition,
        theory_experiment_ai_comparison: res.theory_experiment_ai_comparison,
        experiment_understanding: res.experiment_understanding,
        markdown_report: res.markdown_report,
      });
    } catch (e: any) {
      setError(e.message);
    } finally {
      setDiscovering(false);
    }
  };

  const handlePromoteLiveFrames = async (payload: any) => {
    setLoading(true);
    setError(null);
    setPhysicsRes(null);
    try {
      const res = await apiRequest("/api/vision/analyze-frames", {
        method: "POST",
        body: JSON.stringify({
          filename: payload.filename,
          fps: payload.fps,
          frames_b64: payload.frames_b64,
          tracker_method: payload.target_box ? "hybrid_box" : "auto_motion",
          pixels_per_meter: payload.pixels_per_meter,
          is_calibrated: payload.is_calibrated,
          calib_point1: payload.calib_point1,
          calib_point2: payload.calib_point2,
          calib_length_m: payload.calib_length_m,
          target_boxes: payload.target_box ? [payload.target_box] : null,
          compensate_camera_motion: true,
          smoothing_method: "savgol",
        }),
      });
      setAnalysis(res);
      syncControlsFromResult(res);
      setWorkspaceMode("video");
      setActiveStage(1);
      setFramePosIdx(0);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  // Synchronized frame playback timer via rAF delta accumulator (smooth 30-60fps, zero stutter)
  const traj = analysis?.trajectory;
  const frameIndices: number[] = traj?.frame_indices || [];
  const totalTrackedFrames = frameIndices.length;

  useEffect(() => {
    if (!playing || totalTrackedFrames <= 1) return;
    const targetFps = Math.max(8, Math.min(35, Number(analysis?.video_metadata?.fps_used) || 24));
    const stepMs = 1000 / targetFps;
    let rafId = 0;
    let lastMs = performance.now();
    let accum = 0;

    const tick = (now: number) => {
      const delta = Math.min(120, now - lastMs);
      lastMs = now;
      accum += delta;
      if (accum >= stepMs) {
        const steps = Math.max(1, Math.floor(accum / stepMs));
        accum -= steps * stepMs;
        setFramePosIdx((prev) => (prev + steps) % totalTrackedFrames);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, totalTrackedFrames, analysis?.video_metadata?.fps_used]);

  const safePosIdx = Math.min(framePosIdx, Math.max(0, totalTrackedFrames - 1));
  const currentFrameIdx = frameIndices[safePosIdx] ?? 0;
  const currentTime = traj?.time?.[safePosIdx] ?? 0;
  const vidW = analysis?.video_metadata?.width_px || 640;
  const vidH = analysis?.video_metadata?.height_px || 480;

  // Double-buffered Canvas frame painting (zero DOM <img> flash or network stutter)
  useEffect(() => {
    const canvas = videoCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const key = String(currentFrameIdx);
    const cachedImg = decodedImgCacheRef.current.get(key);
    if (cachedImg && cachedImg.complete && cachedImg.naturalWidth > 0) {
      ctx.drawImage(cachedImg, 0, 0, canvas.width, canvas.height);
      return;
    }

    const memUrl = framesMap[key];
    if (memUrl) {
      const img = new Image();
      img.onload = () => {
        decodedImgCacheRef.current.set(key, img);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      };
      img.src = memUrl;
      return;
    }

    if (analysis?.video_id) {
      const fallbackUrl = `${API_BASE_URL}/api/vision/frame/${analysis.video_id}/${currentFrameIdx}?show_overlay=false&fmt=jpeg`;
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        decodedImgCacheRef.current.set(key, img);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      };
      img.src = fallbackUrl;
    }
  }, [currentFrameIdx, framesMap, canvasReadyTick, analysis?.video_id, vidW, vidH]);

  const getVideoPxCoords = (e: React.MouseEvent<HTMLDivElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - rect.left) / rect.width) * vidW, ((e.clientY - rect.top) / rect.height) * vidH];
  };

  const handleVideoMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (canvasTool === "inspect") return;
    const [px, py] = getVideoPxCoords(e);
    if (canvasTool === "ruler") {
      if (!calibP1 || (calibP1 && calibP2)) {
        setCalibP1([px, py]);
        setCalibP2(null);
      } else {
        setCalibP2([px, py]);
        const pxDist = Math.hypot(px - calibP1[0], py - calibP1[1]);
        const mLen = Number(calibLengthM) || 1.0;
        if (pxDist > 5) {
          setPixelsPerMeter((pxDist / mLen).toFixed(2));
          setIsCalibrated(true);
        }
      }
      return;
    }
    if (canvasTool === "homography") {
      setHomographyPts((prev) => (prev.length >= 4 ? [[px, py]] : [...prev, [px, py]]));
      if (homographyPts.length === 3) setIsCalibrated(true);
      return;
    }
    if (canvasTool === "manual_fix") {
      setManualPoints((prev) => ({ ...prev, [String(currentFrameIdx)]: [px, py] }));
      return;
    }
    setBoxDragStart([px, py]);
  };

  const handleVideoMouseUp = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!boxDragStart) return;
    const [x1, y1] = boxDragStart;
    const [x2, y2] = getVideoPxCoords(e);
    setBoxDragStart(null);
    const dx = Math.abs(x2 - x1);
    const dy = Math.abs(y2 - y1);

    if (canvasTool === "multi_target") {
      if (dx > 12 && dy > 12) {
        const bx: [number, number, number, number] = [Math.round(Math.min(x1, x2)), Math.round(Math.min(y1, y2)), Math.round(dx), Math.round(dy)];
        setTargetBoxes((prev) => [...prev.slice(-3), bx]);
        setTrackerMethod(targetBoxes.length >= 1 ? "multi_object" : "hybrid_box");
      } else {
        setTargetPoints((prev) => [...prev.slice(-3), [x2, y2]]);
        setTrackerMethod(targetPoints.length >= 1 ? "multi_object" : "hybrid_box");
      }
      return;
    }
    if (dx < 8 || dy < 8) return;
    const rectBox: [number, number, number, number] = [Math.round(Math.min(x1, x2)), Math.round(Math.min(y1, y2)), Math.round(dx), Math.round(dy)];
    if (canvasTool === "roi") setRoi(rectBox);
    if (canvasTool === "ref_box") {
      setRefBox(rectBox);
      const pxSpan = Math.max(rectBox[2], rectBox[3]);
      const rm = Number(refLengthM) || 0.5;
      if (pxSpan > 5) {
        setPixelsPerMeter((pxSpan / rm).toFixed(2));
        setIsCalibrated(true);
      }
    }
  };

  // Bidirectional plot-to-video frame jump on Plotly point click
  const handlePlotPointClick = (pt: { x: number | string; y: number; pointIndex: number }) => {
    if (!traj?.time?.length) return;
    if (chartTab === "trajectory") {
      if (pt.pointIndex >= 0 && pt.pointIndex < traj.time.length) {
        setPlaying(false);
        setFramePosIdx(pt.pointIndex);
      }
      return;
    }
    const tx = Number(pt.x);
    if (!Number.isFinite(tx)) return;
    let bestIdx = 0;
    let bestErr = Number.POSITIVE_INFINITY;
    traj.time.forEach((tv: number, i: number) => {
      const err = Math.abs(tv - tx);
      if (err < bestErr) {
        bestErr = err;
        bestIdx = i;
      }
    });
    setPlaying(false);
    setFramePosIdx(bestIdx);
  };

  const metricOk = Boolean(traj?.metric_units_available);
  const posXKey = metricOk ? "x" : "pixel_u";
  const posYKey = metricOk ? "y" : "pixel_v";
  const velXKey = metricOk ? "vx" : "vx_px_s";
  const velYKey = metricOk ? "vy" : "vy_px_s";
  const accXKey = metricOk ? "ax" : "ax_px_s2";
  const accYKey = metricOk ? "ay" : "ay_px_s2";
  const unitPos = metricOk ? "m" : "px";
  const unitVel = metricOk ? "m/s" : "px/s";
  const unitAcc = metricOk ? "m/s^2" : "px/s^2";

  const curTrajX = traj?.[posXKey]?.[safePosIdx];
  const curTrajY = traj?.[posYKey]?.[safePosIdx];
  const trkEval = analysis?.tracking_evaluation || {};
  const est = analysis?.parameter_inference?.estimated || {};

  // Memoize Plotly traces cleanly so 30fps video playback never triggers full Plotly re-renders
  const plotTraces = useMemo(() => {
    if (!traj?.time?.length) return [];
    if (chartTab === "trajectory") {
      return [
        { x: traj[posXKey], y: traj[posYKey], name: "Primary Object", line: { color: "#22d3ee" } },
        ...(traj.secondary_pixel_u
          ? [
              {
                x: metricOk && traj.secondary_x ? traj.secondary_x : traj.secondary_pixel_u,
                y: metricOk && traj.secondary_y ? traj.secondary_y : traj.secondary_pixel_v,
                name: "Secondary Object",
                line: { color: "#a78bfa" },
              },
            ]
          : []),
      ];
    }
    if (chartTab === "velocity") {
      return [
        ...(traj.omega ? [{ x: traj.time, y: traj.omega, name: "omega (rad/s)", line: { color: "#34d399" } }] : []),
        { x: traj.time, y: traj[velXKey], name: `${velXKey} (${unitVel})`, line: { color: "#22d3ee" } },
        { x: traj.time, y: traj[velYKey], name: `${velYKey} (${unitVel})`, line: { color: "#a78bfa" } },
      ];
    }
    if (chartTab === "acceleration") {
      return [
        ...(traj.alpha ? [{ x: traj.time, y: traj.alpha, name: "alpha (rad/s^2)", line: { color: "#34d399" } }] : []),
        { x: traj.time, y: traj[accXKey], name: `${accXKey} (${unitAcc})`, line: { color: "#22d3ee" } },
        { x: traj.time, y: traj[accYKey], name: `${accYKey} (${unitAcc})`, line: { color: "#f59e0b" } },
      ];
    }
    if (traj.theta) {
      return [
        { x: traj.time, y: traj.theta, name: "theta (rad smoothed)", line: { color: "#34d399" } },
        ...(traj.theta_raw
          ? [{ x: traj.time, y: traj.theta_raw, name: "theta (raw)", mode: "markers" as const, marker: { size: 3, color: "#94a3b8" } }]
          : []),
      ];
    }
    return [
      { x: traj.time, y: traj[posXKey], name: `${posXKey} (${unitPos})`, line: { color: "#22d3ee" } },
      { x: traj.time, y: traj[posYKey], name: `${posYKey} (${unitPos})`, line: { color: "#a78bfa" } },
      ...(traj.pixel_u_raw && !metricOk
        ? [{ x: traj.time, y: traj.pixel_u_raw, name: "u raw px", mode: "markers" as const, marker: { size: 3, color: "#94a3b8" } }]
        : []),
    ];
  }, [traj, chartTab, metricOk, posXKey, posYKey, velXKey, velYKey, accXKey, accYKey, unitPos, unitVel, unitAcc]);

  const activePlotMarker = useMemo(() => {
    if (chartTab !== "trajectory" || curTrajX == null || curTrajY == null) return null;
    return { x: curTrajX, y: curTrajY, name: `Frame ${currentFrameIdx}` };
  }, [chartTab, curTrajX, curTrajY, currentFrameIdx]);

  return (
    <div className="space-y-5">
      {/* Header & Workspace Mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Camera className="h-5 w-5 text-cyan-400" />
            DYNAMIQ 2.0 — Intelligent Video-to-Physics Laboratory
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Automatic experiment understanding, color-independent multi-object tracking, 4-point homography calibration, model competition & live camera capture.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950/70 p-0.5 text-xs">
            <button
              onClick={() => setWorkspaceMode("video")}
              className={`px-3 py-1.5 rounded-md inline-flex items-center gap-1.5 ${
                workspaceMode === "video" ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40" : "text-slate-400 hover:text-white"
              }`}
            >
              <Film className="h-3.5 w-3.5" /> Video Experiment Lab
            </button>
            <button
              onClick={() => setWorkspaceMode("live")}
              className={`px-3 py-1.5 rounded-md inline-flex items-center gap-1.5 ${
                workspaceMode === "live" ? "bg-emerald-500/20 text-emerald-200 border border-emerald-500/40" : "text-slate-400 hover:text-white"
              }`}
            >
              <Camera className="h-3.5 w-3.5" /> Live Camera Physics Mode
            </button>
          </div>
          {analysis && workspaceMode === "video" && (
            <ExplainWithAssistantButton
              systemId={physicsRes?.system_id || analysis?.motion_classification?.predicted_category}
              question="Audit the automatic experiment understanding, tracking accuracy, physical model competition, and theory vs experiment vs AI discrepancies."
              contextPayload={{ vision: analysis, physics_discovery: physicsRes }}
            />
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">{error}</div>
      )}

      {workspaceMode === "live" ? (
        <LivePhysicsPanel onPromoteFramesToVision={handlePromoteLiveFrames} />
      ) : (
        <>
          {/* Sample Library & Upload Ribbon */}
          <div className="sci-panel p-4 space-y-3">
            {/* Row A: User Video Upload + Motion Model Selector for CURRENT video */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <input ref={fileInputRef} type="file" accept=".mp4,.avi,.mov,.mkv,.webm,video/*" onChange={handleUploadFile} className="hidden" />
                <button onClick={() => fileInputRef.current?.click()} disabled={loading} className="sci-btn-primary text-xs">
                  <Upload className="h-3.5 w-3.5" />
                  {loading ? "Analyzing Video..." : uploadedFileName ? `Replace Video (${uploadedFileName})` : "Upload Your Video (MP4 / AVI / MOV)"}
                </button>
                {analysis?.video_metadata?.filename && (
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[10px] font-mono ${
                      analysis.is_sample_calibration_video
                        ? "border-violet-500/40 bg-violet-950/40 text-violet-200"
                        : "border-emerald-500/40 bg-emerald-950/40 text-emerald-200"
                    }`}
                  >
                    {analysis.is_sample_calibration_video
                      ? `SYNTHETIC DEMO VIDEO: ${analysis.video_metadata.filename}`
                      : `ACTIVE USER UPLOAD: ${analysis.video_metadata.filename}`}
                  </span>
                )}
              </div>

              {analysis && (
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-[11px] text-slate-400">Set Active Video Physics:</span>
                  <select
                    value={motionModel}
                    onChange={(e) => setMotionModel(e.target.value)}
                    className="sci-input py-1 px-2 text-xs"
                  >
                    {MOTION_CATEGORIES.map(([k, l]) => (
                      <option key={k} value={k}>{l}</option>
                    ))}
                  </select>
                  <button onClick={() => void triggerReanalyze()} disabled={reanalyzing} className="sci-btn-secondary py-1 px-2.5 text-xs">
                    <RefreshCw className={`h-3 w-3 ${reanalyzing ? "animate-spin" : ""}`} />
                    {reanalyzing ? "Updating..." : "Re-Analyze Active Video"}
                  </button>
                </div>
              )}
            </div>

            {/* Row B: Built-In Synthetic Sample Fixture Loader (explicitly separated so users never confuse them with motion categories) */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5">
              <span className="text-[11px] text-slate-400">
                Or replace active video with a <strong className="text-slate-200">Built-In Synthetic Demo Video</strong>:
              </span>
              <div className="flex flex-wrap gap-1.5">
                {[
                  ["pendulum", "Demo: Pendulum"],
                  ["projectile", "Demo: Projectile"],
                  ["spring_mass", "Demo: Spring-Mass"],
                  ["double_pendulum", "Demo: Double Pendulum"],
                  ["rotational", "Demo: Rotational"],
                  ["bouncing_ball", "Demo: Bouncing Ball"],
                  ["collision", "Demo: 2-Disc Collision"],
                ].map(([sc, label]) => (
                  <button key={sc} onClick={() => loadSample(sc)} disabled={loading} className="sci-btn-secondary text-[11px] py-1 px-2.5">
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* 6 Internal Workflow Stage Pills */}
            <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 pt-3 text-[11px]">
              {[
                [1, "1. Experiment Understanding"],
                [2, "2. Universal Tracking"],
                [3, "3. Calibration & Audit"],
                [4, "4. Reconstruction & Math"],
                [5, "5. Model Competition & AI"],
                [6, "6. Validation & Report"],
              ].map(([stNum, stLbl]) => (
                <button
                  key={stNum}
                  onClick={() => setActiveStage(Number(stNum))}
                  className={`px-2.5 py-1 rounded-full border transition ${
                    activeStage === stNum
                      ? "bg-cyan-500/20 border-cyan-500/50 text-cyan-200 font-semibold"
                      : "border-slate-800 text-slate-400 hover:text-white"
                  }`}
                >
                  {stLbl}
                </button>
              ))}
            </div>
          </div>

          {analysis && (
            <>
              {/* Stage 1: Automatic Experiment Understanding */}
              {(activeStage === 1 || activeStage === 6) && (
                <UnderstandingPanel
                  understanding={physicsRes?.experiment_understanding || analysis.experiment_understanding}
                  onSelectCategory={(cat) => void triggerReanalyze(cat)}
                />
              )}

              {/* Core Interactive Stage: Video Player + Synchronized Plots + Controls */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                {/* Left: Video Frame Player + Interactive Overlay Tools */}
                <div className="lg:col-span-6 sci-panel p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-white">
                      Tracked Video & Calibration Viewport{" "}
                      <span className="font-mono text-[10px] text-cyan-300">
                        ({vidW}x{vidH} @ {Number(analysis.video_metadata?.fps_used || 30).toFixed(1)}fps)
                      </span>
                    </span>
                    <span className={`rounded px-2 py-0.5 text-[10px] font-mono ${
                      metricOk ? "bg-emerald-950/60 text-emerald-300 border border-emerald-500/40" : "bg-amber-950/60 text-amber-300 border border-amber-500/40"
                    }`}>
                      {metricOk ? `CALIBRATED (${analysis.video_metadata?.calibration_source})` : "UNCALIBRATED (PIXELS ONLY)"}
                    </span>
                  </div>

                  {/* Annotation / Calibration Toolbar */}
                  <div className="flex flex-wrap gap-1.5 text-[11px]">
                    {[
                      ["inspect", "Inspect", MousePointer2],
                      ["multi_target", "Click/Box Object(s)", Target],
                      ["ruler", "2-Pt Ruler", Ruler],
                      ["homography", "4-Pt Homography", Grid],
                      ["ref_box", "Ref Object Scale", Square],
                      ["roi", "Crop ROI", Focus],
                      ["manual_fix", "Manual Frame Fix", Activity],
                    ].map(([toolKey, lbl, Icon]: any) => (
                      <button
                        key={toolKey}
                        onClick={() => setCanvasTool(toolKey)}
                        className={`px-2 py-1 rounded border inline-flex items-center gap-1 ${
                          canvasTool === toolKey ? "bg-cyan-500/20 border-cyan-500/50 text-cyan-200" : "border-slate-800 text-slate-400 hover:text-white"
                        }`}
                      >
                        <Icon className="h-3 w-3" /> {lbl}
                      </button>
                    ))}
                  </div>

                  {/* Double-buffered Canvas + Real-time SVG Tracking Overlay */}
                  <div
                    onMouseDown={handleVideoMouseDown}
                    onMouseUp={handleVideoMouseUp}
                    className={`relative w-full overflow-hidden rounded border border-slate-800 bg-black aspect-[4/3] ${
                      canvasTool === "inspect" ? "cursor-default" : "cursor-crosshair"
                    }`}
                  >
                    <canvas
                      ref={videoCanvasRef}
                      width={vidW}
                      height={vidH}
                      className="w-full h-full object-fill select-none pointer-events-none block"
                    />

                    {/* Crisp interactive trajectory, dual-bob markers & calibration SVG overlay */}
                    <svg viewBox={`0 0 ${vidW} ${vidH}`} className="absolute inset-0 w-full h-full pointer-events-none">
                      {showOverlay && traj?.pixel_u?.length > 1 && (
                        <>
                          <polyline
                            fill="none"
                            stroke="#facc15"
                            strokeWidth="2.5"
                            strokeOpacity="0.9"
                            points={traj.pixel_u
                              .slice(0, safePosIdx + 1)
                              .map((pu: number, idx: number) => `${pu},${traj.pixel_v[idx]}`)
                              .join(" ")}
                          />
                          {traj.pixel_u[safePosIdx] != null && traj.pixel_v[safePosIdx] != null && (
                            <g>
                              <circle cx={traj.pixel_u[safePosIdx]} cy={traj.pixel_v[safePosIdx]} r="11" fill="none" stroke="#22d3ee" strokeWidth="2" />
                              <line x1={traj.pixel_u[safePosIdx] - 8} y1={traj.pixel_v[safePosIdx]} x2={traj.pixel_u[safePosIdx] + 8} y2={traj.pixel_v[safePosIdx]} stroke="#22d3ee" strokeWidth="2" />
                              <line x1={traj.pixel_u[safePosIdx]} y1={traj.pixel_v[safePosIdx] - 8} x2={traj.pixel_u[safePosIdx]} y2={traj.pixel_v[safePosIdx] + 8} stroke="#22d3ee" strokeWidth="2" />
                            </g>
                          )}
                          {traj.secondary_pixel_u?.length > safePosIdx && traj.secondary_pixel_v?.[safePosIdx] != null && (
                            <>
                              <polyline
                                fill="none"
                                stroke="#e879f9"
                                strokeWidth="2"
                                strokeOpacity="0.85"
                                points={traj.secondary_pixel_u
                                  .slice(0, safePosIdx + 1)
                                  .map((su: number, idx: number) => `${su},${traj.secondary_pixel_v[idx]}`)
                                  .join(" ")}
                              />
                              <circle cx={traj.secondary_pixel_u[safePosIdx]} cy={traj.secondary_pixel_v[safePosIdx]} r="10" fill="none" stroke="#e879f9" strokeWidth="2" />
                            </>
                          )}
                        </>
                      )}
                      {calibP1 && <circle cx={calibP1[0]} cy={calibP1[1]} r="5" fill="#22d3ee" />}
                      {calibP1 && calibP2 && (
                        <>
                          <line x1={calibP1[0]} y1={calibP1[1]} x2={calibP2[0]} y2={calibP2[1]} stroke="#22d3ee" strokeWidth="2.5" />
                          <circle cx={calibP2[0]} cy={calibP2[1]} r="5" fill="#22d3ee" />
                        </>
                      )}
                      {homographyPts.map((hp, i) => (
                        <circle key={i} cx={hp[0]} cy={hp[1]} r="5" fill="#a78bfa" />
                      ))}
                      {homographyPts.length === 4 && (
                        <polygon points={homographyPts.map((p) => p.join(",")).join(" ")} fill="rgba(167,139,250,0.12)" stroke="#a78bfa" strokeWidth="2" />
                      )}
                      {refBox && <rect x={refBox[0]} y={refBox[1]} width={refBox[2]} height={refBox[3]} fill="none" stroke="#f59e0b" strokeWidth="2" strokeDasharray="4" />}
                      {roi && <rect x={roi[0]} y={roi[1]} width={roi[2]} height={roi[3]} fill="none" stroke="#fbbf24" strokeWidth="2" />}
                      {targetBoxes.map((b, i) => (
                        <rect key={i} x={b[0]} y={b[1]} width={b[2]} height={b[3]} fill="none" stroke="#34d399" strokeWidth="2" />
                      ))}
                      {targetPoints.map((tp, i) => (
                        <circle key={i} cx={tp[0]} cy={tp[1]} r="6" fill="none" stroke="#34d399" strokeWidth="2" />
                      ))}
                    </svg>
                  </div>

                  {/* Playback Bar */}
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <button onClick={() => setPlaying((p) => !p)} className="sci-btn-secondary py-1 px-2.5">
                      {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5 text-emerald-400" />}
                    </button>
                    <button onClick={() => { setPlaying(false); setFramePosIdx((i) => Math.max(0, i - 1)); }} className="sci-btn-secondary py-1 px-2">
                      <SkipBack className="h-3.5 w-3.5" />
                    </button>
                    <button onClick={() => { setPlaying(false); setFramePosIdx((i) => Math.min(Math.max(0, totalTrackedFrames - 1), i + 1)); }} className="sci-btn-secondary py-1 px-2">
                      <SkipForward className="h-3.5 w-3.5" />
                    </button>
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, totalTrackedFrames - 1)}
                      value={framePosIdx}
                      onChange={(e) => { setPlaying(false); setFramePosIdx(Number(e.target.value)); }}
                      className="flex-1 accent-cyan-400"
                    />
                    <span className="font-mono text-[11px] text-cyan-300">
                      f={currentFrameIdx} ({Number(currentTime).toFixed(2)}s)
                    </span>
                    <label className="inline-flex items-center gap-1 text-[11px] text-slate-400 cursor-pointer">
                      <input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} className="accent-cyan-400" />
                      Trail
                    </label>
                  </div>

                  {/* Tracking Evaluation Metrics Row */}
                  <div className="grid grid-cols-4 gap-2 text-[11px] pt-1">
                    <div className="sci-subsurface p-2">
                      <div className="text-[10px] text-slate-400">Continuity</div>
                      <div className="font-mono text-white">{Number(trkEval.continuity_pct ?? 100).toFixed(1)}%</div>
                    </div>
                    <div className="sci-subsurface p-2">
                      <div className="text-[10px] text-slate-400">Recoveries</div>
                      <div className="font-mono text-white">{trkEval.recovery_events ?? 0}</div>
                    </div>
                    <div className="sci-subsurface p-2">
                      <div className="text-[10px] text-slate-400">Outlier Jumps</div>
                      <div className="font-mono text-white">{trkEval.outlier_jump_count ?? 0}</div>
                    </div>
                    <div className="sci-subsurface p-2">
                      <div className="text-[10px] text-slate-400">Track Speed</div>
                      <div className="font-mono text-white">{Number(trkEval.processing_fps ?? 0).toFixed(1)} fps</div>
                    </div>
                  </div>
                </div>

                {/* Right: Synchronized Kinematics Plots (Click any point to jump frame!) */}
                <div className="lg:col-span-6 sci-panel p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
                    <div className="flex flex-wrap gap-1.5 text-xs">
                      {(["trajectory", "position", "velocity", "acceleration"] as const).map((tab) => (
                        <button
                          key={tab}
                          onClick={() => setChartTab(tab)}
                          className={`px-2.5 py-1 rounded capitalize ${
                            chartTab === tab ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40" : "text-slate-400 hover:text-white"
                          }`}
                        >
                          {tab}
                        </button>
                      ))}
                    </div>
                    <span className="text-[10px] text-slate-400">Click any chart point to jump to video frame</span>
                  </div>

                  {traj?.time?.length ? (
                    <PlotlyChart
                      height={310}
                      xLabel={chartTab === "trajectory" ? `${posXKey} (${unitPos})` : "time (s)"}
                      yLabel={
                        chartTab === "trajectory"
                          ? `${posYKey} (${unitPos})`
                          : chartTab === "velocity"
                          ? `velocity (${unitVel})`
                          : chartTab === "acceleration"
                          ? `accel (${unitAcc})`
                          : `position / angle`
                      }
                      aspectEqual={chartTab === "trajectory"}
                      yInverted={chartTab === "trajectory" && !metricOk}
                      cursorX={chartTab === "trajectory" ? null : currentTime}
                      activeMarker={activePlotMarker}
                      onPointClick={handlePlotPointClick}
                      traces={plotTraces}
                    />
                  ) : null}

                  {/* Extracted Summary Metrics & Action Trigger */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-2.5">
                    <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                      {Object.entries(est)
                        .slice(0, 4)
                        .map(([k, v]: any) => (
                          <span key={k} className="sci-subsurface px-2 py-1 text-slate-200">
                            {k}: <strong className="text-cyan-300">{Array.isArray(v) ? `[${v.map((x: number) => Number(x).toFixed(2)).join(",")}]` : typeof v === "number" ? v.toFixed(3) : String(v)}</strong>
                          </span>
                        ))}
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <a
                        href={`${API_BASE_URL}/api/vision/export-csv/${analysis.video_id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="sci-btn-secondary text-xs"
                      >
                        <Download className="h-3.5 w-3.5" /> CSV
                      </a>
                      <button onClick={runDiscoveryBridge} disabled={discovering} className="sci-btn-primary text-xs">
                        <Sparkles className="h-3.5 w-3.5" />
                        {discovering ? "Competing Models + PCAMD 2.0..." : "Discover Equations, Compete Models & Validate"}
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              {/* Stage 2 & 3 Controls: Tracker, Calibration (Ruler, Homography, Ref Object, Lens k1) & Reconstruction */}
              {(activeStage === 2 || activeStage === 3 || activeStage === 4) && (
                <div className="sci-panel p-4 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-white">
                      Tracker, Spatial Calibration & Signal Reconstruction Settings
                    </h3>
                    <button onClick={() => triggerReanalyze()} disabled={reanalyzing} className="sci-btn-primary text-xs">
                      <RefreshCw className={`h-3.5 w-3.5 ${reanalyzing ? "animate-spin" : ""}`} />
                      {reanalyzing ? "Re-Analyzing..." : "Apply & Re-Analyze Video"}
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                    <div>
                      <label className="text-[11px] text-slate-400">Tracking Algorithm</label>
                      <select value={trackerMethod} onChange={(e) => setTrackerMethod(e.target.value)} className="sci-input mt-1 w-full">
                        <option value="auto_motion">Auto Motion (Zero-Color Universal)</option>
                        <option value="hybrid_box">Hybrid Box (KLT + Template + MIL)</option>
                        <option value="multi_object">Multi-Object Persistent Track</option>
                        <option value="color_hsv">HSV Color Marker</option>
                        <option value="dual_color">Dual-Bob Color (2x)</option>
                        <option value="motion_mog2">Background Subtraction (MOG2)</option>
                        <option value="optical_flow">Lucas-Kanade Optical Flow</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-400">Motion Category</label>
                      <select value={motionModel} onChange={(e) => setMotionModel(e.target.value)} className="sci-input mt-1 w-full">
                        {MOTION_CATEGORIES.map(([k, l]) => (
                          <option key={k} value={k}>{l}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-400">Smoothing & Differentiation</label>
                      <select value={smoothingMethod} onChange={(e) => setSmoothingMethod(e.target.value)} className="sci-input mt-1 w-full">
                        <option value="savgol">Savitzky-Golay Adaptive</option>
                        <option value="finite_diff">Central Finite Difference (Raw)</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-400">Origin & HSV Preset</label>
                      <div className="flex gap-2 mt-1">
                        <select value={originMode} onChange={(e) => setOriginMode(e.target.value)} className="sci-input w-full">
                          <option value="bottom_left">Bottom-Left</option>
                          <option value="top_center">Top-Center</option>
                          <option value="first_frame">First Frame</option>
                        </select>
                        <select value={hsvPreset} onChange={(e) => setHsvPreset(e.target.value as any)} className="sci-input w-24">
                          <option value="amber">Amber</option>
                          <option value="cyan">Cyan</option>
                        </select>
                      </div>
                    </div>

                    {/* Calibration Fields */}
                    <div>
                      <label className="text-[11px] text-slate-400">Scale (px/m) / Active Calib</label>
                      <div className="flex items-center gap-2 mt-1">
                        <input type="checkbox" checked={isCalibrated} onChange={(e) => setIsCalibrated(e.target.checked)} className="accent-cyan-400" />
                        <input type="number" step="1" value={pixelsPerMeter} onChange={(e) => setPixelsPerMeter(e.target.value)} className="sci-input w-full" placeholder="px/m" />
                      </div>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-400">2-Pt Ruler / Ref Object Length (m)</label>
                      <div className="flex gap-2 mt-1">
                        <input type="number" step="0.05" value={calibLengthM} onChange={(e) => setCalibLengthM(e.target.value)} className="sci-input w-full" title="2-Point Ruler Length (m)" />
                        <input type="number" step="0.05" value={refLengthM} onChange={(e) => setRefLengthM(e.target.value)} className="sci-input w-full" title="Ref Box Width/Height (m)" />
                      </div>
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-400">4-Pt Homography Square (m) ({homographyPts.length}/4 pts)</label>
                      <input type="number" step="0.1" value={homographySideM} onChange={(e) => setHomographySideM(e.target.value)} className="sci-input mt-1 w-full" />
                    </div>
                    <div>
                      <label className="text-[11px] text-slate-400">Tilt (deg) / Lens Distortion k1</label>
                      <div className="flex gap-2 mt-1">
                        <input type="number" step="0.5" value={cameraTiltDeg} onChange={(e) => setCameraTiltDeg(e.target.value)} className="sci-input w-full" placeholder="Tilt deg" />
                        <input type="number" step="0.05" value={lensK1} onChange={(e) => setLensK1(e.target.value)} className="sci-input w-full" placeholder="k1" />
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-4 text-xs text-slate-300 pt-1">
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input type="checkbox" checked={useKalman} onChange={(e) => setUseKalman(e.target.checked)} className="accent-cyan-400" />
                      Kalman State Smoothing
                    </label>
                    <label className="inline-flex items-center gap-1.5 cursor-pointer">
                      <input type="checkbox" checked={compensateCam} onChange={(e) => setCompensateCam(e.target.checked)} className="accent-cyan-400" />
                      RANSAC Background Camera Stabilization ({analysis.camera_motion_audit?.is_camera_moving ? "Camera Motion Active" : "Stable"})
                    </label>
                    {(roi || targetBoxes.length > 0 || targetPoints.length > 0 || homographyPts.length > 0 || refBox) && (
                      <button
                        onClick={() => { setRoi(null); setTargetBoxes([]); setTargetPoints([]); setHomographyPts([]); setRefBox(null); setManualPoints({}); }}
                        className="text-[11px] text-rose-300 hover:underline"
                      >
                        Clear Selected Boxes / Calibration Points
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Stage 4: Hierarchical Mathematical Formulation (SymPy + Empirical) */}
              {(activeStage === 4 || activeStage === 5 || activeStage === 6) && (
                <HierarchicalMathPanel hierMath={physicsRes?.hierarchical_math || analysis.hierarchical_math} />
              )}

              {/* Stage 5 & 6: Model Competition, Theory vs Experiment vs AI, Bridge & 20-Section Report */}
              {physicsRes && (activeStage === 5 || activeStage === 6) && (
                <DiscoveryCompetitionPanel physicsRes={physicsRes} analysis={analysis} />
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
