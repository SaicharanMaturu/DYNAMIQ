"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Crosshair,
  Download,
  Eraser,
  FileText,
  Gauge,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  Sparkles,
  SquareDashed,
  Upload,
  Video,
} from "lucide-react";
import { API_BASE_URL, apiRequest, saveLocalDataset, saveLocalRun, visionFrameUrl } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { MarkdownProse } from "@/components/MarkdownProse";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

type CanvasTool = "inspect" | "calibrate_2pt" | "set_roi" | "manual_point";
type PlotTab = "overview" | "trajectory" | "position" | "velocity" | "acceleration" | "phase" | "confidence";

export default function VideoToPhysicsLabPage() {
  const [videoId, setVideoId] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<any>(null);
  const [toPhysicsRes, setToPhysicsRes] = useState<any>(null);

  // Video & Tracking parameters
  const [trackerMethod, setTrackerMethod] = useState<string>("color_hsv");
  const [motionModel, setMotionModel] = useState<string>("auto");
  const [originMode, setOriginMode] = useState<string>("bottom_left");
  const [useKalman, setUseKalman] = useState<boolean>(false);
  const [hsvPreset, setHsvPreset] = useState<"orange" | "cyan" | "custom">("orange");

  // Calibration & interactive image canvas controls
  const [isCalibrated, setIsCalibrated] = useState<boolean>(false);
  const [ppmInput, setPpmInput] = useState<string>("");
  const [calibP1, setCalibP1] = useState<[number, number] | null>(null);
  const [calibP2, setCalibP2] = useState<[number, number] | null>(null);
  const [calibLengthVal, setCalibLengthVal] = useState<number>(1.0);
  const [calibUnit, setCalibUnit] = useState<"m" | "cm">("m");
  const [cameraTilt, setCameraTilt] = useState<number>(0);

  const [roi, setRoi] = useState<[number, number, number, number] | null>(null);
  const [roiFirstCorner, setRoiFirstCorner] = useState<[number, number] | null>(null);
  const [manualPoints, setManualPoints] = useState<Record<number, [number, number]>>({});
  const [canvasTool, setCanvasTool] = useState<CanvasTool>("inspect");

  // Playback / inspection state
  const [framePosIdx, setFramePosIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [plotTab, setPlotTab] = useState<PlotTab>("overview");
  const [loading, setLoading] = useState<boolean>(false);
  const [physicsLoading, setPhysicsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [copiedReport, setCopiedReport] = useState<boolean>(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const frameCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const inflightFrameRef = useRef<Map<string, Promise<HTMLImageElement | null>>>(new Map());
  const framePosIdxRef = useRef<number>(0);
  const uploadedFileRef = useRef<File | null>(null);
  const uploadedFramesRef = useRef<{ framesB64: string[]; fps: number } | null>(null);

  const hsvBounds = () => {
    if (hsvPreset === "cyan") return { lo: [80, 80, 80], hi: [110, 255, 255] };
    return { lo: [5, 100, 100], hi: [30, 255, 255] };
  };

  const warmFrameCacheFromMap = async (vid: string, framesMap: Record<string, string>) => {
    await Promise.all(
      Object.entries(framesMap).map(
        ([idxStr, src]) =>
          new Promise<void>((resolve) => {
            const img = new Image();
            img.onload = () => {
              frameCacheRef.current.set(`${vid}:${idxStr}`, img);
              resolve();
            };
            img.onerror = () => resolve();
            img.src = src;
          })
      )
    );
  };

  const warmFrameCacheFromDataUrls = async (vid: string, framesB64: string[]) => {
    await Promise.all(
      framesB64.map(
        (src, idx) =>
          new Promise<void>((resolve) => {
            const img = new Image();
            img.onload = () => {
              frameCacheRef.current.set(`${vid}:${idx}`, img);
              resolve();
            };
            img.onerror = () => resolve();
            img.src = src;
          })
      )
    );
  };

  const extractVideoFramesInBrowser = (
    file: File
  ): Promise<{ framesB64: string[]; fps: number } | null> => {
    return new Promise((resolve) => {
      if (typeof document === "undefined") {
        resolve(null);
        return;
      }
      const url = URL.createObjectURL(file);
      const video = document.createElement("video");
      video.preload = "auto";
      video.muted = true;
      video.playsInline = true;

      let settled = false;
      const finish = (out: { framesB64: string[]; fps: number } | null) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(guardTimer);
        URL.revokeObjectURL(url);
        resolve(out);
      };

      const guardTimer = window.setTimeout(() => finish(null), 15000);
      video.onerror = () => finish(null);

      video.onloadedmetadata = async () => {
        try {
          const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
          if (!dur || !video.videoWidth || !video.videoHeight) {
            finish(null);
            return;
          }
          const targetW = Math.min(640, video.videoWidth);
          const targetH = Math.max(120, Math.round((video.videoHeight * targetW) / video.videoWidth));
          const sampleCount = Math.min(115, Math.max(20, Math.round(dur * 20)));
          let effFps = sampleCount / dur;

          const off = document.createElement("canvas");
          off.width = targetW;
          off.height = targetH;
          const ctx = off.getContext("2d");
          if (!ctx) {
            finish(null);
            return;
          }

          const seekTo = (t: number) =>
            new Promise<void>((resSeek) => {
              let done = false;
              const onSeeked = () => {
                if (!done) {
                  done = true;
                  video.removeEventListener("seeked", onSeeked);
                  resSeek();
                }
              };
              video.addEventListener("seeked", onSeeked);
              video.currentTime = Math.min(Math.max(0, t), Math.max(0, dur - 0.01));
              window.setTimeout(onSeeked, 450);
            });

          const framesB64: string[] = [];
          const span = Math.max(0.02, dur - 0.02);
          for (let i = 0; i < sampleCount; i++) {
            await seekTo((i / Math.max(1, sampleCount - 1)) * span);
            ctx.drawImage(video, 0, 0, targetW, targetH);
            framesB64.push(off.toDataURL("image/jpeg", 0.72));
          }

          let packed = framesB64;
          while (
            packed.length > 20 &&
            packed.reduce((acc, s) => acc + s.length, 0) > 2_900_000
          ) {
            packed = packed.filter((_, idx) => idx % 2 === 0);
            effFps = packed.length / dur;
          }
          finish({ framesB64: packed, fps: Math.max(5, Number(effFps.toFixed(2))) });
        } catch {
          finish(null);
        }
      };

      video.src = url;
    });
  };

  const loadSampleScenario = async (scenario: string, calibrated = true) => {
    setLoading(true);
    setError(null);
    setUploadNotice(null);
    setPlaying(false);
    setToPhysicsRes(null);
    setManualPoints({});
    setRoi(null);
    uploadedFileRef.current = null;
    uploadedFramesRef.current = null;
    try {
      const res = await apiRequest("/api/vision/sample", {
        method: "POST",
        body: JSON.stringify({
          scenario,
          tracker_method: scenario === "double_pendulum" ? "dual_color" : trackerMethod,
          use_kalman: useKalman,
          is_calibrated: calibrated,
        }),
      });
      if (res?.client_frames_b64 && res?.video_id) {
        await warmFrameCacheFromMap(res.video_id, res.client_frames_b64);
      }
      setAnalysis(res);
      setVideoId(res.video_id);
      setFramePosIdx(0);
      setIsCalibrated(Boolean(res.video_metadata?.is_calibrated));
      if (res.video_metadata?.pixels_per_meter) {
        setPpmInput(String(Number(res.video_metadata.pixels_per_meter).toFixed(2)));
      } else {
        setPpmInput("");
      }
      setCalibP1(null);
      setCalibP2(null);
      setTrackerMethod(res.video_metadata?.tracker_method || "color_hsv");
      setOriginMode(res.video_metadata?.origin_mode || "bottom_left");
      setMotionModel(res.motion_classification?.predicted_category || "auto");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSampleScenario("pendulum", false);
  }, []);

  const handleFileUpload = async (file: File) => {
    setLoading(true);
    setError(null);
    setUploadNotice(null);
    setPlaying(false);
    setToPhysicsRes(null);
    setManualPoints({});
    setRoi(null);
    setCalibP1(null);
    setCalibP2(null);
    setSelectedFile(file);
    uploadedFileRef.current = file;
    uploadedFramesRef.current = null;

    const hsv = hsvBounds();
    const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
    const shouldCompressForCloud = file.size > 3.5 * 1024 * 1024;

    const analyzeViaFrames = async (packed: { framesB64: string[]; fps: number }) => {
      uploadedFramesRef.current = packed;
      setUploadNotice(
        `Uploading ${packed.framesB64.length} compressed frames (${packed.fps.toFixed(1)} fps) for OpenCV analysis...`
      );
      const res = await apiRequest("/api/vision/analyze-frames", {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          fps: packed.fps,
          frames_b64: packed.framesB64,
          tracker_method: trackerMethod,
          motion_model: "auto",
          origin_mode: originMode,
          is_calibrated: false,
          use_kalman: useKalman,
          hsv_lower: hsv.lo,
          hsv_upper: hsv.hi,
        }),
      });
      await warmFrameCacheFromDataUrls(res.video_id, packed.framesB64);
      setAnalysis(res);
      setVideoId(res.video_id);
      setFramePosIdx(0);
      setIsCalibrated(false);
      setPpmInput("");
      setMotionModel("auto");
      setUploadNotice(null);
    };

    try {
      if (shouldCompressForCloud) {
        setUploadNotice(
          `Compressing ${file.name} (${sizeMB} MB) client-side so it fits cleanly within cloud upload limits...`
        );
        const packed = await extractVideoFramesInBrowser(file);
        if (!packed || packed.framesB64.length < 5) {
          throw new Error(
            `${file.name} (${sizeMB} MB) exceeds Vercel's 4.5 MB upload limit and its video codec could not be decoded in browser for compression. Convert to H.264 MP4 (< 4 MB or browser-playable) or run DYNAMIQ locally.`
          );
        }
        await analyzeViaFrames(packed);
        return;
      }

      const fd = new FormData();
      fd.append("file", file);
      fd.append("tracker_method", trackerMethod);
      fd.append("motion_model", "auto");
      fd.append("origin_mode", originMode);
      fd.append("is_calibrated", "false");
      fd.append("use_kalman", String(useKalman));
      fd.append("hsv_h_min", String(hsv.lo[0]));
      fd.append("hsv_s_min", String(hsv.lo[1]));
      fd.append("hsv_v_min", String(hsv.lo[2]));
      fd.append("hsv_h_max", String(hsv.hi[0]));
      fd.append("hsv_s_max", String(hsv.hi[1]));
      fd.append("hsv_v_max", String(hsv.hi[2]));

      let res: any = null;
      try {
        const resp = await fetch(`${API_BASE_URL}/api/vision/upload`, {
          method: "POST",
          body: fd,
        });
        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }
        res = await resp.json();
      } catch (directErr: any) {
        setUploadNotice(
          `Direct upload interrupted (${directErr?.message || "network"}); trying browser frame extraction...`
        );
        const packed = await extractVideoFramesInBrowser(file);
        if (packed && packed.framesB64.length >= 5) {
          await analyzeViaFrames(packed);
          return;
        }
        throw new Error(
          directErr?.message === "Failed to fetch"
            ? `Upload request failed (${file.name}, ${sizeMB} MB). Cloud edge rejects raw uploads above 4.5 MB or non-H.264 codecs that browsers cannot pre-compress.`
            : directErr?.message || "Video upload failed."
        );
      }

      if (res?.client_frames_b64 && res?.video_id) {
        await warmFrameCacheFromMap(res.video_id, res.client_frames_b64);
      } else {
        const localFrames = await extractVideoFramesInBrowser(file);
        if (localFrames && localFrames.framesB64.length >= 5 && res?.video_id) {
          uploadedFramesRef.current = localFrames;
          await warmFrameCacheFromDataUrls(res.video_id, localFrames.framesB64);
        }
      }
      setAnalysis(res);
      setVideoId(res.video_id);
      setFramePosIdx(0);
      setIsCalibrated(false);
      setPpmInput("");
      setMotionModel("auto");
      setUploadNotice(null);
    } catch (e: any) {
      setError(e?.message || "Video upload failed.");
      setUploadNotice(null);
    } finally {
      setLoading(false);
    }
  };

  const reanalyzeVideo = async (
    overrides?: Partial<{
      calibrated: boolean;
      p1: [number, number] | null;
      p2: [number, number] | null;
      roiBox: [number, number, number, number] | null;
      manual: Record<number, [number, number]>;
      mModel: string;
      ppmOverride: string | null;
    }>
  ) => {
    if (!videoId) return;
    setLoading(true);
    setError(null);
    setToPhysicsRes(null);
    const hsv = hsvBounds();
    const effCal = overrides?.calibrated ?? isCalibrated;
    const effP1 = overrides?.p1 !== undefined ? overrides.p1 : calibP1;
    const effP2 = overrides?.p2 !== undefined ? overrides.p2 : calibP2;
    const effRoi = overrides?.roiBox !== undefined ? overrides.roiBox : roi;
    const effManual = overrides?.manual !== undefined ? overrides.manual : manualPoints;
    const effModel = overrides?.mModel ?? motionModel;
    const effPpm = overrides?.ppmOverride !== undefined ? overrides.ppmOverride : ppmInput;
    const lengthMeters = calibUnit === "cm" ? calibLengthVal / 100.0 : calibLengthVal;

    const payload = {
      tracker_method: trackerMethod,
      motion_model: effModel,
      is_calibrated: effCal || Boolean(effP1 && effP2),
      pixels_per_meter: effPpm ? Number(effPpm) : null,
      calib_point1: effP1,
      calib_point2: effP2,
      calib_length_m: effP1 && effP2 ? lengthMeters : null,
      camera_tilt_deg: cameraTilt,
      origin_mode: originMode,
      use_kalman: useKalman,
      hsv_lower: hsv.lo,
      hsv_upper: hsv.hi,
      roi: effRoi,
      manual_points: Object.fromEntries(Object.entries(effManual).map(([k, v]) => [String(k), v])),
    };

    try {
      const res = await apiRequest(`/api/vision/reanalyze/${encodeURIComponent(videoId)}`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (res?.client_frames_b64) {
        await warmFrameCacheFromMap(videoId, res.client_frames_b64);
      }
      setAnalysis(res);
      setIsCalibrated(Boolean(res.video_metadata?.is_calibrated));
      if (res.video_metadata?.pixels_per_meter) {
        setPpmInput(String(Number(res.video_metadata.pixels_per_meter).toFixed(2)));
      }
    } catch (e: any) {
      const missingOnContainer = String(e?.message || "").includes("not found");
      if (missingOnContainer && uploadedFramesRef.current) {
        try {
          const packed = uploadedFramesRef.current;
          const res = await apiRequest("/api/vision/analyze-frames", {
            method: "POST",
            body: JSON.stringify({
              filename: uploadedFileRef.current?.name || "upload.mp4",
              fps: packed.fps,
              frames_b64: packed.framesB64,
              ...payload,
            }),
          });
          await warmFrameCacheFromDataUrls(res.video_id, packed.framesB64);
          setAnalysis(res);
          setVideoId(res.video_id);
          setIsCalibrated(Boolean(res.video_metadata?.is_calibrated));
          if (res.video_metadata?.pixels_per_meter) {
            setPpmInput(String(Number(res.video_metadata.pixels_per_meter).toFixed(2)));
          }
          return;
        } catch (innerErr: any) {
          setError(innerErr.message);
          return;
        }
      }
      if (missingOnContainer && uploadedFileRef.current && uploadedFileRef.current.size <= 4.0 * 1024 * 1024) {
        try {
          const f = uploadedFileRef.current;
          const fd = new FormData();
          fd.append("file", f);
          fd.append("tracker_method", payload.tracker_method);
          fd.append("motion_model", payload.motion_model);
          fd.append("origin_mode", payload.origin_mode);
          fd.append("is_calibrated", String(payload.is_calibrated));
          if (payload.pixels_per_meter !== null && payload.pixels_per_meter !== undefined) {
            fd.append("pixels_per_meter", String(payload.pixels_per_meter));
          }
          if (payload.calib_point1 && payload.calib_point2) {
            fd.append("calib_p1_x", String(payload.calib_point1[0]));
            fd.append("calib_p1_y", String(payload.calib_point1[1]));
            fd.append("calib_p2_x", String(payload.calib_point2[0]));
            fd.append("calib_p2_y", String(payload.calib_point2[1]));
          }
          if (payload.calib_length_m !== null && payload.calib_length_m !== undefined) {
            fd.append("calib_length_m", String(payload.calib_length_m));
          }
          fd.append("camera_tilt_deg", String(payload.camera_tilt_deg));
          fd.append("use_kalman", String(payload.use_kalman));
          fd.append("hsv_h_min", String(payload.hsv_lower[0]));
          fd.append("hsv_s_min", String(payload.hsv_lower[1]));
          fd.append("hsv_v_min", String(payload.hsv_lower[2]));
          fd.append("hsv_h_max", String(payload.hsv_upper[0]));
          fd.append("hsv_s_max", String(payload.hsv_upper[1]));
          fd.append("hsv_v_max", String(payload.hsv_upper[2]));
          if (payload.roi) fd.append("roi_json", JSON.stringify(payload.roi));
          if (payload.manual_points && Object.keys(payload.manual_points).length > 0) {
            fd.append("manual_points_json", JSON.stringify(payload.manual_points));
          }
          const resp = await fetch(`${API_BASE_URL}/api/vision/upload`, { method: "POST", body: fd });
          if (!resp.ok) {
            const errBody = await resp.json().catch(() => ({}));
            throw new Error(errBody.detail || `Re-analysis upload failed (${resp.status})`);
          }
          const res = await resp.json();
          if (res?.client_frames_b64 && res?.video_id) {
            await warmFrameCacheFromMap(res.video_id, res.client_frames_b64);
          }
          setAnalysis(res);
          setVideoId(res.video_id);
          setIsCalibrated(Boolean(res.video_metadata?.is_calibrated));
          if (res.video_metadata?.pixels_per_meter) {
            setPpmInput(String(Number(res.video_metadata.pixels_per_meter).toFixed(2)));
          }
          return;
        } catch (innerErr: any) {
          setError(innerErr.message);
          return;
        }
      }
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const runToPhysicsPipeline = async () => {
    if (!videoId) return;
    setPhysicsLoading(true);
    setError(null);
    try {
      const res = await apiRequest(`/api/vision/to-physics/${encodeURIComponent(videoId)}`, {
        method: "POST",
        body: JSON.stringify({
          system_id: motionModel === "auto" ? null : motionModel,
          allow_dimensionless_pendulum: true,
          analysis_snapshot: analysis,
        }),
      });
      setToPhysicsRes(res);
      if (res?.dataset_id) {
        saveLocalDataset({
          id: res.dataset_id,
          name: `Vision Track: ${analysis?.video_metadata?.filename || videoId} (${res.system_id})`,
          source_type: "vision",
          system_id: res.system_id,
          row_count: analysis?.trajectory?.time?.length || 0,
          columns: res.pcamd_v2?.coord_names || ["time"],
        });
      }
      if (res?.pcamd_v2?.selected_summary) {
        saveLocalRun({
          id: `vision_run_${res.dataset_id}`,
          run_type: "vision_pcamd_v2",
          system_id: res.system_id,
          metrics: res.pcamd_v2.selected_summary,
        });
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setPhysicsLoading(false);
    }
  };

  const exportKinematicsCsv = () => {
    if (!traj?.time?.length) return;
    const cols: string[] = ["frame", "time_s", "confidence", "pixel_u", "pixel_v"];
    if (traj.metric_units_available) cols.push("x_m", "y_m", "vx_m_s", "vy_m_s", "ax_m_s2", "ay_m_s2");
    if (traj.theta) cols.push("theta_rad", "omega_rad_s", "alpha_rad_s2");
    if (traj.theta1) cols.push("theta1_rad", "theta2_rad", "omega1_rad_s", "omega2_rad_s");
    const lines = [cols.join(",")];
    for (let i = 0; i < traj.time.length; i++) {
      const row = [
        traj.frame_indices?.[i] ?? i,
        traj.time[i],
        traj.confidence?.[i] ?? 1,
        traj.pixel_u?.[i] ?? "",
        traj.pixel_v?.[i] ?? "",
      ];
      if (traj.metric_units_available) {
        row.push(traj.x?.[i] ?? "", traj.y?.[i] ?? "", traj.vx?.[i] ?? "", traj.vy?.[i] ?? "", traj.ax?.[i] ?? "", traj.ay?.[i] ?? "");
      }
      if (traj.theta) {
        row.push(traj.theta[i] ?? "", traj.omega?.[i] ?? "", traj.alpha?.[i] ?? "");
      }
      if (traj.theta1) {
        row.push(traj.theta1[i] ?? "", traj.theta2?.[i] ?? "", traj.omega1?.[i] ?? "", traj.omega2?.[i] ?? "");
      }
      lines.push(row.join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${videoId || "dynamiq"}_kinematics.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const frameList: number[] = useMemo(
    () => analysis?.trajectory?.frame_indices || [],
    [analysis?.trajectory?.frame_indices]
  );
  const clampedPosIdx = Math.min(framePosIdx, Math.max(0, frameList.length - 1));
  const activeFrameIdx = frameList[clampedPosIdx] ?? 0;

  useEffect(() => {
    framePosIdxRef.current = clampedPosIdx;
  }, [clampedPosIdx]);

  useEffect(() => {
    if (videoId) {
      for (const k of Array.from(frameCacheRef.current.keys())) {
        if (!k.startsWith(`${videoId}:`)) frameCacheRef.current.delete(k);
      }
    } else {
      frameCacheRef.current.clear();
    }
    inflightFrameRef.current.clear();
    framePosIdxRef.current = 0;
  }, [videoId]);

  const loadRawFrame = (vid: string, fIdx: number): Promise<HTMLImageElement | null> => {
    const key = `${vid}:${fIdx}`;
    const existing = frameCacheRef.current.get(key);
    if (existing && existing.complete && existing.naturalWidth > 0) {
      return Promise.resolve(existing);
    }
    const inflight = inflightFrameRef.current.get(key);
    if (inflight) return inflight;

    const promise = new Promise<HTMLImageElement | null>((resolve) => {
      let attempt = 0;
      const tryFetch = () => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
          frameCacheRef.current.set(key, img);
          inflightFrameRef.current.delete(key);
          resolve(img);
        };
        img.onerror = () => {
          if (attempt < 1) {
            attempt += 1;
            window.setTimeout(tryFetch, 150);
          } else {
            inflightFrameRef.current.delete(key);
            resolve(null);
          }
        };
        const sep = attempt > 0 ? `&retry=${attempt}` : "";
        img.src = `${visionFrameUrl(vid, fIdx, false, "jpg")}${sep}`;
      };
      tryFetch();
    });
    inflightFrameRef.current.set(key, promise);
    return promise;
  };

  const renderFrameToCanvas = (img: HTMLImageElement | null, posIdx: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const natW = analysis?.video_metadata?.width_px || img?.naturalWidth || 640;
    const natH = analysis?.video_metadata?.height_px || img?.naturalHeight || 480;
    if (canvas.width !== natW) canvas.width = natW;
    if (canvas.height !== natH) canvas.height = natH;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    if (img) {
      ctx.clearRect(0, 0, natW, natH);
      ctx.drawImage(img, 0, 0, natW, natH);
    }
    if (!showOverlay) return;

    const trajData = analysis?.trajectory;
    const pu: number[] | undefined = trajData?.pixel_u;
    const pv: number[] | undefined = trajData?.pixel_v;
    if (pu && pv && posIdx >= 0 && posIdx < pu.length) {
      if (posIdx >= 1) {
        ctx.beginPath();
        ctx.moveTo(pu[0], pv[0]);
        for (let i = 1; i <= posIdx; i++) {
          ctx.lineTo(pu[i], pv[i]);
        }
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }
      const cx = pu[posIdx];
      const cy = pv[posIdx];
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 11, 0, Math.PI * 2);
      ctx.moveTo(cx - 14, cy);
      ctx.lineTo(cx + 14, cy);
      ctx.moveTo(cx, cy - 14);
      ctx.lineTo(cx, cy + 14);
      ctx.stroke();
    }

    const su: number[] | undefined = trajData?.secondary_pixel_u;
    const sv: number[] | undefined = trajData?.secondary_pixel_v;
    if (su && sv && posIdx >= 0 && posIdx < su.length) {
      if (posIdx >= 1) {
        ctx.beginPath();
        ctx.moveTo(su[0], sv[0]);
        for (let i = 1; i <= posIdx; i++) {
          ctx.lineTo(su[i], sv[i]);
        }
        ctx.strokeStyle = "#f0abfc";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      const cx2 = su[posIdx];
      const cy2 = sv[posIdx];
      ctx.strokeStyle = "#f5a5ff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx2 - 7, cy2 - 7);
      ctx.lineTo(cx2 + 7, cy2 + 7);
      ctx.moveTo(cx2 - 7, cy2 + 7);
      ctx.lineTo(cx2 + 7, cy2 - 7);
      ctx.stroke();
    }

    if (roi) {
      ctx.save();
      ctx.strokeStyle = "#a78bfa";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(roi[0], roi[1], roi[2], roi[3]);
      ctx.restore();
    } else if (roiFirstCorner) {
      ctx.fillStyle = "#a78bfa";
      ctx.beginPath();
      ctx.arc(roiFirstCorner[0], roiFirstCorner[1], 5, 0, Math.PI * 2);
      ctx.fill();
    }

    if (calibP1 && calibP2) {
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(calibP1[0], calibP1[1]);
      ctx.lineTo(calibP2[0], calibP2[1]);
      ctx.stroke();
      ctx.fillStyle = "#34d399";
      for (const p of [calibP1, calibP2]) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (calibP1) {
      ctx.fillStyle = "#34d399";
      ctx.beginPath();
      ctx.arc(calibP1[0], calibP1[1], 5, 0, Math.PI * 2);
      ctx.fill();
    }

    const curFrameId = frameList[posIdx];
    const manualPt = curFrameId !== undefined ? manualPoints[curFrameId] : undefined;
    if (manualPt) {
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(manualPt[0], manualPt[1], 7, 0, Math.PI * 2);
      ctx.stroke();
    }
  };

  useEffect(() => {
    if (!videoId || frameList.length === 0) return;
    let cancelled = false;
    const fIdx = activeFrameIdx;
    const key = `${videoId}:${fIdx}`;
    const cached = frameCacheRef.current.get(key);
    if (cached && cached.complete && cached.naturalWidth > 0) {
      renderFrameToCanvas(cached, clampedPosIdx);
    } else {
      loadRawFrame(videoId, fIdx).then((img) => {
        if (!cancelled && img) {
          renderFrameToCanvas(img, clampedPosIdx);
        }
      });
    }
    for (let offset = 1; offset <= 3; offset++) {
      const pf = frameList[(clampedPosIdx + offset) % frameList.length];
      if (pf !== undefined) void loadRawFrame(videoId, pf);
    }
    return () => {
      cancelled = true;
    };
  }, [
    videoId,
    activeFrameIdx,
    clampedPosIdx,
    showOverlay,
    analysis,
    calibP1,
    calibP2,
    roi,
    roiFirstCorner,
    manualPoints,
  ]);

  useEffect(() => {
    if (!playing || !videoId || frameList.length <= 1) return;
    let cancelled = false;
    let timeoutId: number | null = null;
    const fpsUsed = Math.max(1, Math.min(60, analysis?.video_metadata?.fps_used || 30));
    const frameIntervalMs = Math.max(12, Math.round(1000 / (fpsUsed * playbackSpeed)));

    const advanceLoop = async () => {
      const started = performance.now();
      const nextPos = (framePosIdxRef.current + 1) % frameList.length;
      const nextFrameIdx = frameList[nextPos];
      for (let ahead = 1; ahead <= 4; ahead++) {
        const pf = frameList[(nextPos + ahead) % frameList.length];
        if (pf !== undefined) void loadRawFrame(videoId, pf);
      }
      await loadRawFrame(videoId, nextFrameIdx);
      if (cancelled) return;
      const elapsed = performance.now() - started;
      const remaining = Math.max(0, frameIntervalMs - elapsed);
      timeoutId = window.setTimeout(() => {
        if (cancelled) return;
        framePosIdxRef.current = nextPos;
        setFramePosIdx(nextPos);
        void advanceLoop();
      }, remaining);
    };

    void advanceLoop();
    return () => {
      cancelled = true;
      if (timeoutId !== null) window.clearTimeout(timeoutId);
    };
  }, [playing, playbackSpeed, videoId, frameList, analysis?.video_metadata?.fps_used]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!canvasRef.current || !analysis?.video_metadata) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const natW = analysis.video_metadata.width_px || canvasRef.current.width || 640;
    const natH = analysis.video_metadata.height_px || canvasRef.current.height || 480;
    const u = Math.max(0, Math.min(natW, ((e.clientX - rect.left) / rect.width) * natW));
    const v = Math.max(0, Math.min(natH, ((e.clientY - rect.top) / rect.height) * natH));
    const pt: [number, number] = [Number(u.toFixed(1)), Number(v.toFixed(1))];

    if (canvasTool === "calibrate_2pt") {
      if (!calibP1 || (calibP1 && calibP2)) {
        setCalibP1(pt);
        setCalibP2(null);
      } else {
        setCalibP2(pt);
        setIsCalibrated(true);
        reanalyzeVideo({ calibrated: true, p1: calibP1, p2: pt });
        setCanvasTool("inspect");
      }
    } else if (canvasTool === "set_roi") {
      if (!roiFirstCorner) {
        setRoiFirstCorner(pt);
      } else {
        const rx = Math.round(Math.min(roiFirstCorner[0], pt[0]));
        const ry = Math.round(Math.min(roiFirstCorner[1], pt[1]));
        const rw = Math.max(12, Math.round(Math.abs(pt[0] - roiFirstCorner[0])));
        const rh = Math.max(12, Math.round(Math.abs(pt[1] - roiFirstCorner[1])));
        const box: [number, number, number, number] = [rx, ry, rw, rh];
        setRoi(box);
        setRoiFirstCorner(null);
        setCanvasTool("inspect");
        reanalyzeVideo({ roiBox: box });
      }
    } else if (canvasTool === "manual_point") {
      const nextMap = { ...manualPoints, [activeFrameIdx]: pt };
      setManualPoints(nextMap);
      reanalyzeVideo({ manual: nextMap });
    }
  };

  const downloadMarkdownReport = () => {
    if (!toPhysicsRes?.markdown_report) return;
    const blob = new Blob([toPhysicsRes.markdown_report], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${videoId || "dynamiq"}_video_physics_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const copyMarkdownReport = async () => {
    if (!toPhysicsRes?.markdown_report) return;
    try {
      await navigator.clipboard.writeText(toPhysicsRes.markdown_report);
      setCopiedReport(true);
      window.setTimeout(() => setCopiedReport(false), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  const vmeta = analysis?.video_metadata;
  const mc = analysis?.motion_classification;
  const traj = analysis?.trajectory;
  const pinf = analysis?.parameter_inference;
  const metricOk = Boolean(traj?.metric_units_available);

  const curTime = traj?.time?.[clampedPosIdx] ?? 0;
  const curU = traj?.pixel_u?.[clampedPosIdx];
  const curV = traj?.pixel_v?.[clampedPosIdx];
  const curX = traj?.x?.[clampedPosIdx];
  const curY = traj?.y?.[clampedPosIdx];
  const curConf = traj?.confidence?.[clampedPosIdx];

  // Phase portrait coordinates & active marker
  const phaseData = useMemo(() => {
    if (!traj) return null;
    if (traj.theta && traj.omega) {
      return {
        title: "Angular Phase Portrait (θ vs ω)",
        xLabel: "θ (rad)",
        yLabel: "ω (rad/s)",
        x: traj.theta as number[],
        y: traj.omega as number[],
        color: "#22d3ee",
        activeX: traj.theta[clampedPosIdx],
        activeY: traj.omega[clampedPosIdx],
      };
    }
    const px = (metricOk ? traj.x : traj.pixel_u) as number[] | undefined;
    const vx = (metricOk ? traj.vx : traj.vx_px_s) as number[] | undefined;
    if (!px || !vx) return null;
    return {
      title: metricOk ? "Horizontal Phase Space (x vs vx)" : "Image-Plane Phase Space (u vs vu)",
      xLabel: metricOk ? "x (m)" : "u (px)",
      yLabel: metricOk ? "vx (m/s)" : "vu (px/s)",
      x: px,
      y: vx,
      color: "#34d399",
      activeX: px[clampedPosIdx],
      activeY: vx[clampedPosIdx],
    };
  }, [traj, metricOk, clampedPosIdx]);

  // Residual error between observed track & PCAMD 2.0 discovered rollout
  const discoveryResiduals = useMemo(() => {
    const p2 = toPhysicsRes?.pcamd_v2;
    if (!p2?.stage_data) return null;
    const coord0 = p2.coord_names?.[0];
    if (!coord0) return null;
    const tArr: number[] = p2.stage_data.time || [];
    const obsArr: number[] = p2.stage_data.smooth_q?.[coord0] || [];
    const predArr: number[] = p2.stage_data.rollout_q?.[coord0] || [];
    if (!tArr.length || obsArr.length !== predArr.length) return null;
    const errArr = obsArr.map((o, idx) => o - predArr[idx]);
    const rmse = Math.sqrt(errArr.reduce((s, v) => s + v * v, 0) / Math.max(1, errArr.length));
    return { coord0, tArr, obsArr, predArr, errArr, rmse };
  }, [toPhysicsRes]);

  const pipelineStages = [
    { step: "01", label: "Load Video", done: Boolean(videoId && analysis) },
    {
      step: "02",
      label: "Track & Classify",
      done: Boolean(mc?.predicted_category && vmeta?.tracked_frames > 0),
    },
    {
      step: "03",
      label: metricOk ? "Calibrated (SI)" : traj?.theta ? "Angular Active" : "Calibrate Scale",
      done: metricOk || Boolean(traj?.theta),
    },
    { step: "04", label: "Kinematics & Phase", done: Boolean(traj?.time?.length > 2) },
    { step: "05", label: "PCAMD 2.0 & Answer", done: Boolean(toPhysicsRes) },
  ];

  return (
    <div className="space-y-5">
      {/* Editorial Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="sci-eyebrow mb-1">OpenCV Computer Vision → Equation Discovery</div>
          <h1
            style={{ color: "var(--text-primary)" }}
            className="font-heading text-2xl font-semibold flex items-center gap-2.5"
          >
            <Video className="h-5 w-5 text-cyan-400" />
            Intelligent Video-to-Physics Analysis Lab
          </h1>
          <p style={{ color: "var(--text-muted)" }} className="text-xs mt-1 max-w-3xl">
            Drop any real experiment video (MP4/AVI/MOV), inspect live frame telemetry, calibrate scale with the 2-point ruler, explore synced phase portraits, and synthesize verified governing equations via PCAMD 2.0.
          </p>
        </div>

        {analysis && (
          <ExplainWithAssistantButton
            systemId={toPhysicsRes?.system_id || undefined}
            question="Summarize the tracked video motion classification, calibration state, uncertainties, estimated parameters, and discovered physical equations."
            contextPayload={{
              vision: analysis,
              pcamd_v2: toPhysicsRes?.pcamd_v2,
              validation: toPhysicsRes?.validation,
            }}
          />
        )}
      </div>

      {/* 5-Stage Interactive Progress Stepper */}
      <div className="sci-panel p-3 grid grid-cols-2 sm:grid-cols-5 gap-2">
        {pipelineStages.map((st) => (
          <div
            key={st.step}
            className={`rounded-xl px-3 py-2 flex items-center gap-2.5 border transition-colors ${
              st.done ? "sci-pill-pass" : "sci-subsurface"
            }`}
          >
            <span className="font-mono text-[10px] font-bold opacity-80">{st.step}</span>
            <span className="text-xs font-medium truncate">{st.label}</span>
          </div>
        ))}
      </div>

      {/* Upload Studio + Tracker Configuration */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Interactive Drag-and-Drop Video Upload Studio */}
        <div className="lg:col-span-5 sci-panel p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="sci-eyebrow">1. Experiment Video Input</span>
            {vmeta?.filename && (
              <span className="sci-pill-info rounded-full px-2.5 py-0.5 font-mono text-[10px] truncate max-w-[200px]">
                {vmeta.filename}
              </span>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const f = e.dataTransfer.files?.[0];
              if (f) handleFileUpload(f);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`sci-dropzone cursor-pointer px-4 py-4 flex items-center justify-between gap-3 ${
              isDragging ? "sci-dropzone-active scale-[1.01]" : ""
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.avi,.mov,.mkv,.webm"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0] || null;
                if (f) handleFileUpload(f);
              }}
            />
            <div className="flex items-center gap-3 min-w-0">
              <div
                style={{ backgroundColor: "var(--bg-surface-2)", borderColor: "var(--border-subtle)" }}
                className="h-10 w-10 rounded-xl border flex items-center justify-center shrink-0"
              >
                <Upload className="h-4.5 w-4.5 text-cyan-400" />
              </div>
              <div className="min-w-0">
                <div style={{ color: "var(--text-primary)" }} className="text-xs font-semibold truncate">
                  {selectedFile
                    ? `${selectedFile.name} (${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)`
                    : "Drop video file here or click to browse"}
                </div>
                <div style={{ color: "var(--text-muted)" }} className="text-[11px] truncate">
                  MP4, AVI, MOV, WebM • Auto-compresses &gt;3.5 MB in browser
                </div>
              </div>
            </div>
            {selectedFile && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  handleFileUpload(selectedFile);
                }}
                disabled={loading}
                className="sci-btn-primary py-1.5 px-3 text-xs"
              >
                {loading ? "Analyzing..." : "Re-Upload"}
              </button>
            )}
          </div>

          {uploadNotice && (
            <div className="sci-pill-info rounded-xl px-3 py-2 text-[11px] font-mono flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-cyan-400 animate-ping shrink-0" />
              <span>{uploadNotice}</span>
            </div>
          )}

          <div className="space-y-1.5">
            <div className="sci-eyebrow">Synthetic ODE Calibration Library</div>
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: "pendulum", label: "Pendulum" },
                { id: "projectile", label: "Projectile" },
                { id: "spring_mass", label: "Spring-Mass" },
                { id: "double_pendulum", label: "Double Pendulum" },
                { id: "rotational", label: "Rotational Rotor" },
              ].map((sc) => (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => loadSampleScenario(sc.id, true)}
                  disabled={loading}
                  className="sci-btn-secondary py-1 px-2.5 text-[11px]"
                >
                  {sc.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Tracking, Motion Confirmation & Spatial Calibration Controls */}
        <div className="lg:col-span-7 sci-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="sci-eyebrow">2. Tracker &amp; Spatial Calibration Controls</span>
            <div className="flex items-center gap-2">
              {(roi || calibP1 || Object.keys(manualPoints).length > 0) && (
                <button
                  type="button"
                  onClick={() => {
                    setRoi(null);
                    setRoiFirstCorner(null);
                    setCalibP1(null);
                    setCalibP2(null);
                    setManualPoints({});
                    setIsCalibrated(false);
                    setPpmInput("");
                    reanalyzeVideo({
                      calibrated: false,
                      p1: null,
                      p2: null,
                      roiBox: null,
                      manual: {},
                      ppmOverride: null,
                    });
                  }}
                  disabled={loading}
                  className="sci-btn-secondary py-1 px-2.5 text-xs"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  Clear Overrides
                </button>
              )}
              <button
                type="button"
                onClick={() => reanalyzeVideo()}
                disabled={!videoId || loading}
                className="sci-btn-primary py-1.5 px-3.5 text-xs"
              >
                {loading ? "Processing..." : "Re-Analyze Track"}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div>
              <label className="sci-metric-label">Tracking Algorithm</label>
              <select
                value={trackerMethod}
                onChange={(e) => setTrackerMethod(e.target.value)}
                className="sci-input w-full text-xs"
              >
                <option value="color_hsv">HSV Color Tracker</option>
                <option value="dual_color">Dual-Bob Color (2x)</option>
                <option value="motion_mog2">Background Sub. (MOG2)</option>
                <option value="optical_flow">Lucas-Kanade Optical Flow</option>
              </select>
            </div>
            <div>
              <label className="sci-metric-label">Motion Category</label>
              <select
                value={motionModel}
                onChange={(e) => setMotionModel(e.target.value)}
                className="sci-input w-full text-xs"
              >
                <option value="auto">Auto-Classify Motion</option>
                <option value="projectile">Projectile Motion</option>
                <option value="pendulum">Simple Pendulum</option>
                <option value="oscillator">Spring-Mass / Damped</option>
                <option value="double_pendulum">Double Pendulum</option>
                <option value="rotational_motion">Rotational Motion</option>
                <option value="general">Other / Unknown (No Force)</option>
              </select>
            </div>
            <div>
              <label className="sci-metric-label">Origin Convention</label>
              <select
                value={originMode}
                onChange={(e) => setOriginMode(e.target.value)}
                className="sci-input w-full text-xs"
              >
                <option value="bottom_left">Bottom-Left</option>
                <option value="top_center">Top-Center Pivot</option>
                <option value="first_frame">First Frame</option>
              </select>
            </div>
            <div>
              <label className="sci-metric-label">HSV Marker Preset</label>
              <select
                value={hsvPreset}
                onChange={(e) => setHsvPreset(e.target.value as any)}
                className="sci-input w-full text-xs"
              >
                <option value="orange">Amber / Orange Marker</option>
                <option value="cyan">Cyan / Blue Marker</option>
              </select>
            </div>
          </div>

          <div
            style={{ borderColor: "var(--border-subtle)" }}
            className="flex flex-wrap items-center gap-4 pt-2.5 border-t text-xs"
          >
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={useKalman}
                onChange={(e) => setUseKalman(e.target.checked)}
                className="accent-cyan-400"
              />
              <span>Kalman Filter Smoothing</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={isCalibrated}
                onChange={(e) => setIsCalibrated(e.target.checked)}
                className="accent-emerald-400"
              />
              <span>Calibrated Scale Active</span>
            </label>
            <div className="flex items-center gap-1.5">
              <span style={{ color: "var(--text-muted)" }}>px/m:</span>
              <input
                type="number"
                step="0.5"
                placeholder="Uncal."
                value={ppmInput}
                onChange={(e) => {
                  setPpmInput(e.target.value);
                  if (Number(e.target.value) > 0) setIsCalibrated(true);
                }}
                className="sci-input w-24 text-xs font-mono"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <span style={{ color: "var(--text-muted)" }}>Tilt (deg):</span>
              <input
                type="number"
                step="1"
                value={cameraTilt}
                onChange={(e) => setCameraTilt(Number(e.target.value))}
                className="sci-input w-16 text-xs font-mono"
              />
            </div>
          </div>
        </div>
      </div>

      {error && <div className="sci-pill-fail rounded-xl px-3.5 py-2.5 text-xs">{error}</div>}

      {analysis && videoId && (
        <>
          {/* Classification + Strict Calibration Honesty Audit */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-6 sci-panel p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="sci-eyebrow">Automatic Motion Classification</span>
                <span className="sci-pill-info rounded-full px-2.5 py-0.5 text-[11px] font-mono">
                  Confidence: {(Number(mc?.confidence || 0) * 100).toFixed(0)}%
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2.5">
                <span
                  style={{ color: "var(--text-primary)" }}
                  className="font-heading text-lg font-semibold capitalize"
                >
                  {(mc?.predicted_category || "unknown").replace(/_/g, " ")}
                </span>
                {mc?.requires_confirmation && (
                  <span className="sci-pill-warn inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px]">
                    <AlertTriangle className="h-3 w-3" /> Manual Confirmation Recommended
                  </span>
                )}
              </div>
              <ul style={{ color: "var(--text-secondary)" }} className="text-xs space-y-1">
                {(mc?.supporting_evidence || []).map((ev: string, i: number) => (
                  <li key={i}>• {ev}</li>
                ))}
              </ul>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {(mc?.alternatives || []).map((alt: any) => (
                  <span key={alt.category} className="sci-metric px-2 py-0.5 text-[10.5px] font-mono">
                    {alt.category}: {(Number(alt.score) * 100).toFixed(0)}%
                  </span>
                ))}
              </div>
            </div>

            <div className="lg:col-span-6 sci-panel p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="sci-eyebrow">Video Inspection &amp; Calibration Audit</span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[10.5px] font-mono ${
                    metricOk ? "sci-pill-pass" : "sci-pill-warn"
                  }`}
                >
                  {metricOk ? `CALIBRATED (${Number(vmeta.pixels_per_meter).toFixed(1)} px/m)` : "UNCALIBRATED (PIXEL UNITS ONLY)"}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <div className="sci-metric">
                  <span className="sci-metric-label">Resolution / FPS</span>
                  <span className="sci-metric-value text-xs">
                    {vmeta.width_px}x{vmeta.height_px} · {Number(vmeta.fps_used).toFixed(1)}
                  </span>
                </div>
                <div className="sci-metric">
                  <span className="sci-metric-label">Tracked Frames</span>
                  <span className="sci-metric-value text-emerald-400">
                    {vmeta.tracked_frames}/{vmeta.total_frames_read}
                  </span>
                </div>
                <div className="sci-metric">
                  <span className="sci-metric-label">Occlusion Bridges</span>
                  <span className="sci-metric-value text-amber-400">{vmeta.recovered_occlusion_frames}</span>
                </div>
                <div className="sci-metric">
                  <span className="sci-metric-label">Quality</span>
                  <span className="sci-metric-value text-cyan-400 capitalize">{vmeta.quality?.label || "ok"}</span>
                </div>
              </div>
              {!metricOk && (
                <div className="sci-pill-warn rounded-xl px-3 py-2 text-[11px]">
                  Pixel velocities (<code className="font-mono">px/s</code>) cannot be reported as m/s or gravity <em>g</em> until you click <strong>2-Point Ruler</strong> below and trace a reference length.
                </div>
              )}
            </div>
          </div>

          {/* Interactive Canvas Studio + Extracted Quantities */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 sci-panel p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="sci-segment">
                  {[
                    { id: "inspect", label: "Inspect", icon: Video },
                    { id: "calibrate_2pt", label: "2-Point Ruler", icon: Ruler },
                    { id: "set_roi", label: "Set ROI", icon: SquareDashed },
                    { id: "manual_point", label: "Manual Fix", icon: Crosshair },
                  ].map((tool) => {
                    const Icon = tool.icon;
                    return (
                      <button
                        key={tool.id}
                        type="button"
                        onClick={() => setCanvasTool(tool.id as CanvasTool)}
                        className={`sci-segment-btn ${
                          canvasTool === tool.id ? "sci-segment-btn-active" : ""
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        {tool.label}
                      </button>
                    );
                  })}
                </div>
                <label className="flex items-center gap-1.5 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showOverlay}
                    onChange={(e) => setShowOverlay(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Overlay Trail
                </label>
              </div>

              {canvasTool === "calibrate_2pt" && (
                <div className="sci-pill-pass rounded-xl flex flex-wrap items-center gap-2 px-3 py-2 text-xs">
                  <span className="font-semibold">Known Reference Length:</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.01"
                    value={calibLengthVal}
                    onChange={(e) => setCalibLengthVal(Number(e.target.value))}
                    className="sci-input w-20 text-xs font-mono"
                  />
                  <select
                    value={calibUnit}
                    onChange={(e) => setCalibUnit(e.target.value as any)}
                    className="sci-input w-16 text-xs"
                  >
                    <option value="m">m</option>
                    <option value="cm">cm</option>
                  </select>
                  <span>
                    {calibP1
                      ? `P1=(${calibP1[0]}, ${calibP1[1]}) — Click Point B on video`
                      : "Click Point A on known reference object"}
                  </span>
                </div>
              )}

              {canvasTool === "set_roi" && (
                <div className="sci-pill-info rounded-xl px-3 py-2 text-xs">
                  {roiFirstCorner
                    ? `Top-left (${roiFirstCorner[0]}, ${roiFirstCorner[1]}) locked — Click opposite corner`
                    : "Click top-left corner of Region of Interest (ROI)"}
                </div>
              )}

              {canvasTool === "manual_point" && (
                <div className="sci-pill-warn rounded-xl px-3 py-2 text-xs">
                  Click anywhere on Frame #{activeFrameIdx} to override its tracked centroid ({Object.keys(manualPoints).length} manual override(s)).
                </div>
              )}

              {/* Video Frame Canvas with Floating Real-Time Telemetry HUD */}
              <div
                onClick={handleCanvasClick}
                className={`relative w-full overflow-hidden rounded-xl border border-slate-800 bg-black flex justify-center ${
                  canvasTool !== "inspect" ? "cursor-crosshair" : ""
                }`}
              >
                <canvas
                  ref={canvasRef}
                  width={vmeta?.width_px || 640}
                  height={vmeta?.height_px || 480}
                  aria-label={`Frame ${activeFrameIdx}`}
                  data-frame={activeFrameIdx}
                  style={{ aspectRatio: `${vmeta?.width_px || 640} / ${vmeta?.height_px || 480}` }}
                  className="max-h-[400px] w-auto max-w-full object-contain select-none"
                />

                {/* Top-Left Live Coordinate HUD */}
                <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-lg bg-black/75 border border-white/15 backdrop-blur-md px-2.5 py-1 text-[10.5px] font-mono text-zinc-100 flex flex-wrap items-center gap-2.5">
                  <span>t = {Number(curTime).toFixed(2)}s</span>
                  <span className="text-cyan-300">
                    {typeof curU === "number" && typeof curV === "number"
                      ? `(${curU.toFixed(0)}, ${curV.toFixed(0)}) px`
                      : "no centroid"}
                  </span>
                  {metricOk && typeof curX === "number" && typeof curY === "number" && (
                    <span className="text-emerald-300">
                      ({curX.toFixed(2)}, {curY.toFixed(2)}) m
                    </span>
                  )}
                </div>

                {/* Top-Right Tracking Confidence HUD */}
                {typeof curConf === "number" && (
                  <div
                    className={`pointer-events-none absolute top-2.5 right-2.5 rounded-full px-2.5 py-0.5 text-[10px] font-mono backdrop-blur-md border ${
                      curConf >= 0.7
                        ? "bg-emerald-950/75 border-emerald-400/40 text-emerald-200"
                        : "bg-amber-950/80 border-amber-400/40 text-amber-200"
                    }`}
                  >
                    Conf {(curConf * 100).toFixed(0)}%
                  </div>
                )}
              </div>

              {/* Scrubber, Frame-Stepping & Speed Selector */}
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPlaying((p) => !p)}
                  aria-pressed={playing}
                  data-playing={playing ? "true" : "false"}
                  className="sci-btn-primary py-1.5 px-3 text-xs"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setFramePosIdx((i) => Math.max(0, i - 1));
                  }}
                  className="sci-btn-secondary py-1 px-2.5 text-xs"
                >
                  Prev
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setFramePosIdx((i) => Math.min(Math.max(0, frameList.length - 1), i + 1));
                  }}
                  className="sci-btn-secondary py-1 px-2.5 text-xs"
                >
                  Next
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setFramePosIdx(0);
                  }}
                  title="Reset to frame 0"
                  className="sci-btn-secondary py-1 px-2"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, frameList.length - 1)}
                  value={framePosIdx}
                  onChange={(e) => {
                    setPlaying(false);
                    setFramePosIdx(Number(e.target.value));
                  }}
                  className="flex-1 min-w-[120px]"
                />
                <div className="flex items-center gap-1.5">
                  <Gauge className="h-3.5 w-3.5" style={{ color: "var(--text-muted)" }} />
                  <select
                    value={playbackSpeed}
                    onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
                    className="sci-input min-h-0 py-0.5 px-2 text-[11px] font-mono w-16"
                  >
                    <option value={0.25}>0.25x</option>
                    <option value={0.5}>0.5x</option>
                    <option value={1}>1.0x</option>
                    <option value={2}>2.0x</option>
                  </select>
                </div>
                <span className="font-mono text-[11px] text-cyan-400">
                  #{activeFrameIdx} ({Number(curTime).toFixed(2)}s)
                </span>
              </div>
            </div>

            {/* Right Panel: Extracted Quantities & Discovery Action */}
            <div className="lg:col-span-5 space-y-4">
              <div className="sci-panel p-4 space-y-3.5">
                <div className="flex items-center justify-between">
                  <h2 style={{ color: "var(--text-primary)" }} className="font-heading text-sm font-semibold">
                    3. Extracted Physics Quantities &amp; Uncertainty
                  </h2>
                  <span className="font-mono text-[10px]" style={{ color: "var(--text-muted)" }}>
                    {frameList.length} samples
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  {Object.entries(pinf?.estimated || {}).map(([k, val]) => (
                    <div key={k} className="sci-metric">
                      <span className="sci-metric-label leading-tight">{k.replace(/_/g, " ")}</span>
                      <span className="sci-metric-value text-emerald-400">
                        {Array.isArray(val)
                          ? `[${val.map((x: number) => x.toFixed(2)).join(", ")}]`
                          : typeof val === "number"
                            ? val.toFixed(4)
                            : val === null
                              ? "Unavailable"
                              : String(val)}
                      </span>
                    </div>
                  ))}
                </div>

                {pinf?.unavailable_without_calibration?.length > 0 && (
                  <div className="sci-pill-warn rounded-xl px-3 py-2 text-[11px]">
                    Unavailable until calibrated: {pinf.unavailable_without_calibration.join(", ")}
                  </div>
                )}

                <div className="sci-subsurface p-3 text-[11.5px] space-y-1.5">
                  <div>
                    <strong style={{ color: "var(--text-primary)" }}>Method Note: </strong>
                    <span style={{ color: "var(--text-muted)" }}>{pinf?.notes}</span>
                  </div>
                  <div className="font-mono text-cyan-400">
                    Smoothing residual RMSE:{" "}
                    {pinf?.uncertainty?.position_rmse_m !== null && pinf?.uncertainty?.position_rmse_m !== undefined
                      ? `${Number(pinf.uncertainty.position_rmse_m).toFixed(4)} m (${Number(pinf.uncertainty.velocity_rmse_m_s).toFixed(3)} m/s)`
                      : `${Number(pinf?.uncertainty?.position_rmse_px || 0).toFixed(2)} px (${Number(pinf?.uncertainty?.velocity_rmse_px_s || 0).toFixed(1)} px/s)`}
                  </div>
                </div>

                <div
                  style={{ borderColor: "var(--border-subtle)" }}
                  className="pt-2.5 space-y-2.5 border-t"
                >
                  <button
                    type="button"
                    onClick={runToPhysicsPipeline}
                    disabled={physicsLoading}
                    className="sci-btn-primary w-full justify-center"
                  >
                    <Sparkles className="h-4 w-4" />
                    {physicsLoading
                      ? "Running PCAMD 2.0, SINDy & Validation..."
                      : "Discover Equations & Validate"}
                  </button>
                  <p style={{ color: "var(--text-muted)" }} className="text-[10.5px] text-center">
                    Feeds extracted trajectory directly into PCAMD 2.0, PySINDy, parameter estimation &amp; physics validation
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={exportKinematicsCsv}
                      className="sci-btn-secondary flex-1 justify-center text-xs"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Export CSV
                    </button>
                    {toPhysicsRes && (
                      <>
                        <button
                          type="button"
                          onClick={downloadMarkdownReport}
                          className="sci-btn-secondary flex-1 justify-center text-xs"
                        >
                          <FileText className="h-3.5 w-3.5 text-emerald-400" />
                          Report (.md)
                        </button>
                        <Link
                          href={`/discovery?system=${toPhysicsRes.system_id}&dataset=${toPhysicsRes.dataset_id}`}
                          className="sci-btn-secondary w-full justify-center text-xs"
                        >
                          Open Saved Dataset in Discovery Lab →
                        </Link>
                      </>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Upgraded Synchronized Graphs Studio */}
          <div className="sci-panel p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="sci-segment">
                {[
                  { id: "overview", label: "All Panels (4-Up)", icon: Layers },
                  { id: "trajectory", label: "2D Trajectory" },
                  { id: "position", label: "Position / Angle" },
                  { id: "velocity", label: "Velocity" },
                  { id: "acceleration", label: "Acceleration" },
                  ...(phaseData ? [{ id: "phase", label: "Phase Portrait" }] : []),
                  { id: "confidence", label: "Track Confidence" },
                ].map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setPlotTab(t.id as PlotTab)}
                    className={`sci-segment-btn ${plotTab === t.id ? "sci-segment-btn-active" : ""}`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
              <span className="font-mono text-[10.5px] text-cyan-400">
                Cursor Synced: Frame #{activeFrameIdx} (t = {Number(curTime).toFixed(2)}s)
              </span>
            </div>

            {plotTab === "overview" && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
                <PlotlyChart
                  title={metricOk ? "2D Physical Trajectory (meters)" : "2D Image-Plane Path (px)"}
                  subtitle="Yellow cursor = active video frame"
                  xLabel={metricOk ? "x (m)" : "u (px)"}
                  yLabel={metricOk ? "y (m)" : "v (px)"}
                  height={265}
                  aspectEqual
                  yInverted={!metricOk}
                  activeMarker={
                    metricOk
                      ? { x: Number(curX), y: Number(curY), name: "Current Frame", color: "#facc15" }
                      : { x: Number(curU), y: Number(curV), name: "Current Frame", color: "#facc15" }
                  }
                  traces={[
                    {
                      x: metricOk ? traj.x : traj.pixel_u,
                      y: metricOk ? traj.y : traj.pixel_v,
                      name: "Tracked Object 1",
                      mode: "lines+markers",
                      line: { color: "#22d3ee", width: 2 },
                      marker: { size: 3.5 },
                    },
                    ...(traj.secondary_pixel_u
                      ? [
                          {
                            x: traj.secondary_pixel_u,
                            y: traj.secondary_pixel_v,
                            name: "Tracked Object 2 (px)",
                            line: { color: "#f472b6", width: 1.8 },
                          },
                        ]
                      : []),
                  ]}
                />

                {phaseData ? (
                  <PlotlyChart
                    title={phaseData.title}
                    subtitle="Closed orbit = conservative; inward spiral = damped"
                    xLabel={phaseData.xLabel}
                    yLabel={phaseData.yLabel}
                    height={265}
                    activeMarker={{
                      x: Number(phaseData.activeX),
                      y: Number(phaseData.activeY),
                      name: "Current State",
                      color: "#facc15",
                    }}
                    traces={[
                      {
                        x: phaseData.x,
                        y: phaseData.y,
                        name: "Phase Orbit",
                        mode: "lines+markers",
                        line: { color: phaseData.color, width: 2 },
                        marker: { size: 3 },
                      },
                    ]}
                  />
                ) : (
                  <PlotlyChart
                    title="Tracking Confidence vs Time"
                    xLabel="Time (s)"
                    yLabel="Confidence"
                    height={265}
                    cursorX={curTime}
                    traces={[
                      {
                        x: traj.time,
                        y: traj.confidence,
                        name: "Detection Confidence",
                        fill: "tozeroy",
                        fillcolor: "rgba(52, 211, 153, 0.14)",
                        line: { color: "#34d399", width: 2 },
                      },
                    ]}
                  />
                )}

                <PlotlyChart
                  title={traj.theta ? "Angular Displacement θ(t)" : "Position Coordinate (Raw vs Smoothed)"}
                  xLabel="Time (s)"
                  yLabel={traj.theta ? "θ (rad)" : metricOk ? "Position (m)" : "Pixel (px)"}
                  height={255}
                  cursorX={curTime}
                  traces={
                    traj.theta
                      ? [{ x: traj.time, y: traj.theta, name: "θ (rad)", line: { color: "#22d3ee", width: 2 } }]
                      : [
                          {
                            x: traj.time,
                            y: metricOk ? traj.raw_x : traj.raw_pixel_u,
                            name: "Raw Horizontal",
                            mode: "markers",
                            marker: { color: "#64748b", size: 4 },
                          },
                          {
                            x: traj.time,
                            y: metricOk ? traj.x : traj.pixel_u,
                            name: "Smoothed Horizontal",
                            line: { color: "#22d3ee", width: 2 },
                          },
                          {
                            x: traj.time,
                            y: metricOk ? traj.y : traj.pixel_v,
                            name: "Vertical",
                            line: { color: "#34d399", width: 2 },
                          },
                        ]
                  }
                />

                <PlotlyChart
                  title={traj.omega ? "Angular Velocity ω(t)" : "Smoothed vs Raw Velocity"}
                  xLabel="Time (s)"
                  yLabel={traj.omega ? "ω (rad/s)" : metricOk ? "m/s" : "px/s"}
                  height={255}
                  cursorX={curTime}
                  traces={
                    traj.omega
                      ? [
                          {
                            x: traj.time,
                            y: traj.omega,
                            name: "ω (rad/s)",
                            fill: "tozeroy",
                            fillcolor: "rgba(52, 211, 153, 0.12)",
                            line: { color: "#34d399", width: 2 },
                          },
                        ]
                      : [
                          {
                            x: traj.time,
                            y: metricOk ? traj.raw_vx : traj.raw_vx_px_s,
                            name: "Raw vx",
                            line: { color: "#64748b", width: 1.2, dash: "dot" },
                          },
                          {
                            x: traj.time,
                            y: metricOk ? traj.vx : traj.vx_px_s,
                            name: "Smoothed vx",
                            line: { color: "#22d3ee", width: 2 },
                          },
                          {
                            x: traj.time,
                            y: metricOk ? traj.vy : traj.vy_px_s,
                            name: "Smoothed vy",
                            line: { color: "#34d399", width: 2 },
                          },
                        ]
                  }
                />
              </div>
            )}

            {plotTab === "trajectory" && (
              <PlotlyChart
                title={metricOk ? "Calibrated Physical 2D Trajectory (meters)" : "Uncalibrated Image-Plane Trajectory (pixels)"}
                subtitle="1:1 true spatial aspect ratio with active playback marker"
                xLabel={metricOk ? "x (m)" : "u (px)"}
                yLabel={metricOk ? "y (m)" : "v (px)"}
                height={340}
                aspectEqual
                yInverted={!metricOk}
                activeMarker={
                  metricOk
                    ? { x: Number(curX), y: Number(curY), name: "Current Frame", color: "#facc15" }
                    : { x: Number(curU), y: Number(curV), name: "Current Frame", color: "#facc15" }
                }
                traces={[
                  {
                    x: metricOk ? traj.x : traj.pixel_u,
                    y: metricOk ? traj.y : traj.pixel_v,
                    name: "Tracked Object 1",
                    mode: "lines+markers",
                    line: { color: "#22d3ee", width: 2.2 },
                    marker: { size: 4 },
                  },
                  ...(traj.secondary_pixel_u
                    ? [
                        {
                          x: traj.secondary_pixel_u,
                          y: traj.secondary_pixel_v,
                          name: "Tracked Object 2 (px)",
                          line: { color: "#f472b6", width: 2 },
                        },
                      ]
                    : []),
                ]}
              />
            )}

            {plotTab === "position" && (
              <PlotlyChart
                title="Raw Tracked Points vs Smoothed State"
                xLabel="Time (s)"
                yLabel={traj.theta ? "θ (rad)" : metricOk ? "m" : "px"}
                height={330}
                cursorX={curTime}
                traces={
                  traj.theta
                    ? [{ x: traj.time, y: traj.theta, name: "θ (rad)", line: { color: "#22d3ee", width: 2.2 } }]
                    : [
                        {
                          x: traj.time,
                          y: metricOk ? traj.raw_x : traj.raw_pixel_u,
                          name: "Raw Horizontal",
                          mode: "markers",
                          marker: { color: "#64748b", size: 4.5 },
                        },
                        {
                          x: traj.time,
                          y: metricOk ? traj.x : traj.pixel_u,
                          name: "Smoothed Horizontal",
                          line: { color: "#22d3ee", width: 2.2 },
                        },
                        {
                          x: traj.time,
                          y: metricOk ? traj.y : traj.pixel_v,
                          name: "Vertical",
                          line: { color: "#34d399", width: 2.2 },
                        },
                      ]
                }
              />
            )}

            {plotTab === "velocity" && (
              <PlotlyChart
                title="Raw Finite-Difference vs Savitzky-Golay Smoothed Velocity"
                xLabel="Time (s)"
                yLabel={traj.omega ? "rad/s" : metricOk ? "m/s" : "px/s"}
                height={330}
                cursorX={curTime}
                traces={
                  traj.omega
                    ? [
                        {
                          x: traj.time,
                          y: traj.omega,
                          name: "ω (rad/s)",
                          fill: "tozeroy",
                          fillcolor: "rgba(52, 211, 153, 0.14)",
                          line: { color: "#34d399", width: 2.2 },
                        },
                      ]
                    : [
                        {
                          x: traj.time,
                          y: metricOk ? traj.raw_vx : traj.raw_vx_px_s,
                          name: "Raw vx",
                          line: { color: "#64748b", width: 1.3, dash: "dot" },
                        },
                        {
                          x: traj.time,
                          y: metricOk ? traj.vx : traj.vx_px_s,
                          name: "Smoothed vx",
                          line: { color: "#22d3ee", width: 2.2 },
                        },
                        {
                          x: traj.time,
                          y: metricOk ? traj.vy : traj.vy_px_s,
                          name: "Smoothed vy",
                          line: { color: "#34d399", width: 2.2 },
                        },
                      ]
                }
              />
            )}

            {plotTab === "acceleration" && (
              <PlotlyChart
                title="Smoothed Acceleration Extraction"
                xLabel="Time (s)"
                yLabel={traj.alpha ? "rad/s^2" : metricOk ? "m/s^2" : "px/s^2"}
                height={330}
                cursorX={curTime}
                traces={
                  traj.alpha
                    ? [{ x: traj.time, y: traj.alpha, name: "α (rad/s^2)", line: { color: "#a78bfa", width: 2.2 } }]
                    : [
                        { x: traj.time, y: metricOk ? traj.ax : traj.ax_px_s2, name: "ax", line: { color: "#22d3ee", width: 2 } },
                        { x: traj.time, y: metricOk ? traj.ay : traj.ay_px_s2, name: "ay", line: { color: "#a78bfa", width: 2.2 } },
                      ]
                }
              />
            )}

            {plotTab === "phase" && phaseData && (
              <PlotlyChart
                title={phaseData.title}
                subtitle="Gold marker tracks instantaneous state along the dynamical phase orbit"
                xLabel={phaseData.xLabel}
                yLabel={phaseData.yLabel}
                height={340}
                activeMarker={{
                  x: Number(phaseData.activeX),
                  y: Number(phaseData.activeY),
                  name: "Current State",
                  color: "#facc15",
                }}
                traces={[
                  {
                    x: phaseData.x,
                    y: phaseData.y,
                    name: "Phase Orbit",
                    mode: "lines+markers",
                    line: { color: phaseData.color, width: 2.2 },
                    marker: { size: 3.5 },
                  },
                ]}
              />
            )}

            {plotTab === "confidence" && (
              <PlotlyChart
                title="Per-Frame Detection & Occlusion Confidence"
                subtitle="Drops below 0.7 indicate occlusion interpolation or missed foreground masks"
                xLabel="Time (s)"
                yLabel="Confidence (0–1)"
                height={310}
                cursorX={curTime}
                traces={[
                  {
                    x: traj.time,
                    y: traj.confidence,
                    name: "Tracking Confidence",
                    fill: "tozeroy",
                    fillcolor: "rgba(52, 211, 153, 0.14)",
                    line: { color: "#34d399", width: 2.2 },
                  },
                ]}
              />
            )}
          </div>

          {/* Upgraded Structured Findings, Equation Verification & Report Card */}
          {toPhysicsRes && (
            <div className="sci-answer-surface p-5 sm:p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="sci-eyebrow mb-0.5">Verified AI Law Discovery &amp; Validation Answer</div>
                  <h2
                    style={{ color: "var(--text-primary)" }}
                    className="font-heading text-lg font-semibold flex items-center gap-2"
                  >
                    <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                    Discovered Physical Law &amp; Scorecard (Dataset #{toPhysicsRes.dataset_id})
                  </h2>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-mono ${
                      toPhysicsRes.validation?.overall_status === "pass"
                        ? "sci-pill-pass"
                        : "sci-pill-warn"
                    }`}
                  >
                    Validation: {toPhysicsRes.validation?.overall_status?.toUpperCase() || "COMPLETED"}
                  </span>
                  <button
                    type="button"
                    onClick={copyMarkdownReport}
                    className="sci-btn-secondary py-1 px-2.5 text-xs"
                  >
                    {copiedReport ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                    {copiedReport ? "Copied" : "Copy Report"}
                  </button>
                  <button
                    type="button"
                    onClick={downloadMarkdownReport}
                    className="sci-btn-secondary py-1 px-2.5 text-xs"
                  >
                    <Download className="h-3.5 w-3.5" />
                    .md
                  </button>
                </div>
              </div>

              {/* High-Level Metric Scorecard */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="sci-metric">
                  <span className="sci-metric-label">Resolved Model</span>
                  <span className="sci-metric-value text-cyan-400">{toPhysicsRes.system_id}</span>
                </div>
                <div className="sci-metric">
                  <span className="sci-metric-label">Active ODE Terms</span>
                  <span className="sci-metric-value">
                    {toPhysicsRes.pcamd_v2?.selected_summary?.active_terms ?? "—"}
                  </span>
                </div>
                <div className="sci-metric">
                  <span className="sci-metric-label">Consistency Score</span>
                  <span className="sci-metric-value text-emerald-400">
                    {toPhysicsRes.pcamd_v2?.selected_summary?.physical_consistency_score ?? "—"}
                  </span>
                </div>
                <div className="sci-metric">
                  <span className="sci-metric-label">Rollout RMSE</span>
                  <span className="sci-metric-value">
                    {discoveryResiduals
                      ? discoveryResiduals.rmse.toExponential(2)
                      : toPhysicsRes.pcamd_v2?.selected_summary?.train_rollout_rmse?.toExponential?.(2) ?? "—"}
                  </span>
                </div>
              </div>

              {/* Discovered Equations + Observed-vs-Simulated Overlay + Residuals */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                <div className="lg:col-span-5 space-y-3 min-w-0">
                  <div className="sci-eyebrow text-emerald-400">PCAMD 2.0 Discovered Equation(s)</div>
                  {toPhysicsRes.pcamd_v2?.equations?.map((eq: any, i: number) => (
                    <div key={i} className="sci-subsurface px-3.5 py-2.5 border-emerald-500/35 min-w-0">
                      <MathBlock latex={eq.latex} display />
                    </div>
                  ))}
                  {toPhysicsRes.sindy?.discovered_equations && (
                    <>
                      <div className="sci-eyebrow pt-1">PySINDy Baseline on Video Track</div>
                      {toPhysicsRes.sindy.discovered_equations.map((eq: any, i: number) => (
                        <div key={i} className="sci-subsurface px-3.5 py-2.5 min-w-0">
                          <MathBlock latex={eq.latex} display />
                        </div>
                      ))}
                    </>
                  )}
                </div>

                <div className="lg:col-span-7 space-y-3 min-w-0">
                  {toPhysicsRes.pcamd_v2?.stage_data && (
                    <PlotlyChart
                      title="Observed Video Track vs Discovered PCAMD 2.0 Rollout"
                      xLabel="Time (s)"
                      yLabel={toPhysicsRes.pcamd_v2.coord_names[0]}
                      height={230}
                      cursorX={curTime}
                      traces={[
                        {
                          x: toPhysicsRes.pcamd_v2.stage_data.time,
                          y: toPhysicsRes.pcamd_v2.stage_data.smooth_q[toPhysicsRes.pcamd_v2.coord_names[0]],
                          name: "Observed Video Track",
                          line: { color: "#22d3ee", width: 2.2 },
                        },
                        ...(toPhysicsRes.pcamd_v2.stage_data.rollout_q?.[toPhysicsRes.pcamd_v2.coord_names[0]]
                          ? [
                              {
                                x: toPhysicsRes.pcamd_v2.stage_data.time,
                                y: toPhysicsRes.pcamd_v2.stage_data.rollout_q[toPhysicsRes.pcamd_v2.coord_names[0]],
                                name: "PCAMD 2.0 Simulation",
                                line: { color: "#34d399", width: 2.2, dash: "dash" as const },
                              },
                            ]
                          : []),
                      ]}
                    />
                  )}

                  {discoveryResiduals && (
                    <PlotlyChart
                      title={`Model Trajectory Residual Error (RMSE = ${discoveryResiduals.rmse.toExponential(2)})`}
                      xLabel="Time (s)"
                      yLabel={`e = ${discoveryResiduals.coord0}_obs - ${discoveryResiduals.coord0}_pred`}
                      height={190}
                      cursorX={curTime}
                      traces={[
                        {
                          x: discoveryResiduals.tArr,
                          y: discoveryResiduals.errArr,
                          name: "Trajectory Residual",
                          fill: "tozeroy",
                          fillcolor: "rgba(167, 139, 250, 0.14)",
                          line: { color: "#a78bfa", width: 1.8 },
                        },
                      ]}
                    />
                  )}
                </div>
              </div>

              {/* Full Structured Markdown Report with Tables & KaTeX */}
              <div className="sci-subsurface p-4 sm:p-5 max-h-[28rem] overflow-y-auto">
                <MarkdownProse text={toPhysicsRes.markdown_report} />
              </div>
            </div>
          )}

          {/* Transparent Camera & Perspective Limitations */}
          <div className="sci-panel p-4 space-y-2.5">
            <h3 className="sci-eyebrow text-amber-400">
              Documented Computer Vision Limitations &amp; Physical Assumptions
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs">
              {(analysis.limitations || []).map((lim: any) => (
                <div key={lim.factor} className="sci-subsurface p-3">
                  <div style={{ color: "var(--text-primary)" }} className="font-semibold">
                    {lim.factor}
                  </div>
                  <div style={{ color: "var(--text-muted)" }} className="text-[11px] mt-1 leading-relaxed">
                    {lim.impact}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
