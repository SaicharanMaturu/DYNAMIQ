"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Download,
  FileText,
  Pause,
  Play,
  RotateCcw,
  Ruler,
  Sparkles,
  SquareDashed,
  Upload,
  Video,
} from "lucide-react";
import { API_BASE_URL, apiRequest, visionCsvUrl, visionFrameUrl } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { MarkdownProse } from "@/components/MarkdownProse";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

type CanvasTool = "inspect" | "calibrate_2pt" | "set_roi" | "manual_point";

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
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [plotTab, setPlotTab] = useState<"trajectory" | "position" | "velocity" | "acceleration">("trajectory");
  const [loading, setLoading] = useState<boolean>(false);
  const [physicsLoading, setPhysicsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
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
          let sampleCount = Math.min(115, Math.max(20, Math.round(dur * 20)));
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

          // Keep payload strictly below Vercel's 4.5 MB limit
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

  // Load a calibration sample scenario cleanly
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

  // Upload user's real physics video (MP4, AVI, MOV) with automatic cloud compression for >3.5MB files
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
        // Fallback: if edge rejected payload (413/CORS/fetch) try client-side frame extraction
        setUploadNotice(`Direct upload interrupted (${directErr?.message || "network"}); trying browser frame extraction...`);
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

      // Hydrate browser playback cache directly from returned JPEGs (zero 404s across containers)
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
    const lengthMeters = calibUnit === "cm" ? calibLengthVal / 100.0 : calibLengthVal;

    const payload = {
      tracker_method: trackerMethod,
      motion_model: effModel,
      is_calibrated: effCal || Boolean(effP1 && effP2),
      pixels_per_meter: ppmInput ? Number(ppmInput) : null,
      calib_point1: effP1,
      calib_point2: effP2,
      calib_length_m: effP1 && effP2 ? lengthMeters : null,
      camera_tilt_deg: cameraTilt,
      origin_mode: originMode,
      use_kalman: useKalman,
      hsv_lower: hsv.lo,
      hsv_upper: hsv.hi,
      roi: effRoi,
      manual_points: Object.fromEntries(
        Object.entries(effManual).map(([k, v]) => [String(k), v])
      ),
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
    } catch (e: any) {
      setError(e.message);
    } finally {
      setPhysicsLoading(false);
    }
  };

  const frameList: number[] = analysis?.trajectory?.frame_indices || [];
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
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      const cx = pu[posIdx];
      const cy = pv[posIdx];
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - 9, cy);
      ctx.lineTo(cx + 9, cy);
      ctx.moveTo(cx, cy - 9);
      ctx.lineTo(cx, cy + 9);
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
    // Prefetch adjacent frames for zero-stutter scrubbing & playback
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
    const frameIntervalMs = Math.max(16, Math.round(1000 / fpsUsed));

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
  }, [playing, videoId, frameList, analysis?.video_metadata?.fps_used]);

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

  const vmeta = analysis?.video_metadata;
  const mc = analysis?.motion_classification;
  const traj = analysis?.trajectory;
  const pinf = analysis?.parameter_inference;
  const metricOk = Boolean(traj?.metric_units_available);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Video className="h-5 w-5 text-cyan-400" />
            Intelligent Video-to-Physics Analysis Lab
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Upload physics experiment videos (MP4/AVI/MOV), inspect frames, calibrate spatial scale, extract raw/smoothed kinematics, and discover governing ODEs via PCAMD 2.0.
          </p>
        </div>
        {analysis && (
          <ExplainWithAssistantButton
            systemId={toPhysicsRes?.system_id || undefined}
            question={`Summarize the tracked video motion classification, calibration state, uncertainties, estimated parameters, and discovered physical equations.`}
            contextPayload={{
              vision: analysis,
              pcamd_v2: toPhysicsRes?.pcamd_v2,
              validation: toPhysicsRes?.validation,
            }}
          />
        )}
      </div>

      {/* Upload + Calibration Sample Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 sci-panel p-4 space-y-3">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            1. Upload Experiment Video (MP4, AVI, MOV)
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="file"
              accept=".mp4,.avi,.mov,.mkv,.webm"
              onChange={(e) => {
                const f = e.target.files?.[0] || null;
                setSelectedFile(f);
                if (f) handleFileUpload(f);
              }}
              className="sci-input flex-1 text-xs"
            />
            {selectedFile && (
              <button onClick={() => handleFileUpload(selectedFile)} disabled={loading} className="sci-btn-primary">
                <Upload className="h-3.5 w-3.5" />
                Upload
              </button>
            )}
          </div>
          {uploadNotice && (
            <div className="rounded-lg border border-white/15 bg-white/[0.04] px-3 py-2 text-[11px] font-mono text-zinc-200">
              {uploadNotice}
            </div>
          )}
          <div className="text-[11px] text-slate-400">
            Or test OpenCV tracking on synthetic calibration videos rendered from ground-truth ODE simulations:
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: "pendulum", label: "Pendulum Sample" },
              { id: "projectile", label: "Projectile Sample" },
              { id: "spring_mass", label: "Spring-Mass Sample" },
              { id: "double_pendulum", label: "Double Pendulum (Dual Bob)" },
              { id: "rotational", label: "Rotational Rotor" },
            ].map((sc) => (
              <button
                key={sc.id}
                onClick={() => loadSampleScenario(sc.id, true)}
                disabled={loading}
                className="sci-btn-secondary py-1 px-2.5 text-[11px]"
              >
                {sc.label}
              </button>
            ))}
          </div>
        </div>

        {/* Tracking, Motion Confirmation & Spatial Calibration Controls */}
        <div className="lg:col-span-7 sci-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              2. Tracker & Motion Model Settings
            </div>
            <button onClick={() => reanalyzeVideo()} disabled={!videoId || loading} className="sci-btn-primary py-1 px-3 text-xs">
              {loading ? "Processing..." : "Re-Analyze Track"}
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">Tracking Algorithm</label>
              <select value={trackerMethod} onChange={(e) => setTrackerMethod(e.target.value)} className="sci-input w-full text-xs">
                <option value="color_hsv">HSV Color Tracker</option>
                <option value="dual_color">Dual-Bob Color (2x)</option>
                <option value="motion_mog2">Background Sub. (MOG2)</option>
                <option value="optical_flow">Lucas-Kanade Optical Flow</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">Motion Category</label>
              <select value={motionModel} onChange={(e) => setMotionModel(e.target.value)} className="sci-input w-full text-xs">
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
              <label className="block text-[10px] text-slate-400 mb-1">Origin Convention</label>
              <select value={originMode} onChange={(e) => setOriginMode(e.target.value)} className="sci-input w-full text-xs">
                <option value="bottom_left">Bottom-Left</option>
                <option value="top_center">Top-Center Pivot</option>
                <option value="first_frame">First Frame</option>
              </select>
            </div>
            <div>
              <label className="block text-[10px] text-slate-400 mb-1">HSV Color Preset</label>
              <select value={hsvPreset} onChange={(e) => setHsvPreset(e.target.value as any)} className="sci-input w-full text-xs">
                <option value="orange">Amber / Orange Marker</option>
                <option value="cyan">Cyan / Blue Marker</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 pt-1 border-t border-slate-800 text-xs">
            <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
              <input type="checkbox" checked={useKalman} onChange={(e) => setUseKalman(e.target.checked)} className="accent-cyan-400" />
              Kalman Filter Smoothing
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
              <input
                type="checkbox"
                checked={isCalibrated}
                onChange={(e) => setIsCalibrated(e.target.checked)}
                className="accent-emerald-400"
              />
              Calibrated Scale Active
            </label>
            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">px/m:</span>
              <input
                type="number"
                step="0.5"
                placeholder="Uncalibrated"
                value={ppmInput}
                onChange={(e) => {
                  setPpmInput(e.target.value);
                  if (Number(e.target.value) > 0) setIsCalibrated(true);
                }}
                className="sci-input w-24 text-xs font-mono"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <span className="text-slate-400">Tilt (deg):</span>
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

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {analysis && videoId && (
        <>
          {/* Classification + Strict Calibration Honesty Status Banner */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-6 sci-panel p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                  Automatic Motion Classification
                </h2>
                <span className="rounded bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 text-[11px] font-mono text-cyan-200">
                  Confidence: {(Number(mc?.confidence || 0) * 100).toFixed(0)}%
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-base font-bold text-white capitalize">
                  {(mc?.predicted_category || "unknown").replace(/_/g, " ")}
                </span>
                {mc?.requires_confirmation && (
                  <span className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] text-amber-200">
                    <AlertTriangle className="h-3 w-3" /> Manual Confirmation Recommended
                  </span>
                )}
              </div>
              <ul className="text-xs text-slate-300 space-y-1">
                {(mc?.supporting_evidence || []).map((ev: string, i: number) => (
                  <li key={i}>• {ev}</li>
                ))}
              </ul>
              <div className="flex flex-wrap gap-2 pt-1 text-[11px] font-mono text-slate-400">
                {(mc?.alternatives || []).map((alt: any) => (
                  <span key={alt.category} className="rounded bg-slate-950 border border-slate-800 px-2 py-0.5">
                    {alt.category}: {(Number(alt.score) * 100).toFixed(0)}%
                  </span>
                ))}
              </div>
            </div>

            <div className="lg:col-span-6 sci-panel p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Video Inspection & Spatial Calibration Audit
                </h2>
                <span
                  className={`rounded px-2 py-0.5 text-[10px] font-mono border ${
                    metricOk
                      ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                      : "bg-amber-500/15 border-amber-500/40 text-amber-200"
                  }`}
                >
                  {metricOk ? `CALIBRATED (${Number(vmeta.pixels_per_meter).toFixed(1)} px/m)` : "UNCALIBRATED (PIXEL UNITS ONLY)"}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                <div className="rounded bg-slate-950 border border-slate-800 p-2">
                  <span className="block text-[10px] text-slate-500">Resolution / FPS</span>
                  <span className="text-slate-100">{vmeta.width_px}x{vmeta.height_px} @ {Number(vmeta.fps_used).toFixed(1)}fps</span>
                </div>
                <div className="rounded bg-slate-950 border border-slate-800 p-2">
                  <span className="block text-[10px] text-slate-500">Tracked Frames</span>
                  <span className="text-emerald-300">{vmeta.tracked_frames}/{vmeta.total_frames_read}</span>
                </div>
                <div className="rounded bg-slate-950 border border-slate-800 p-2">
                  <span className="block text-[10px] text-slate-500">Occlusion Bridges</span>
                  <span className="text-amber-300">{vmeta.recovered_occlusion_frames}</span>
                </div>
                <div className="rounded bg-slate-950 border border-slate-800 p-2">
                  <span className="block text-[10px] text-slate-500">Quality</span>
                  <span className="text-cyan-300">{vmeta.quality?.label || "ok"}</span>
                </div>
              </div>
              {!metricOk && (
                <div className="rounded border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                  Pixel velocities (<code className="font-mono">px/s</code>) cannot be reported as meters/sec or gravity <em>g</em> until you click the 2-Point Ruler tool below and enter a known reference length.
                </div>
              )}
            </div>
          </div>

          {/* Interactive Frame-by-Frame Inspector + Calibration / ROI / Manual Point Tools */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 sci-panel p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1.5">
                  {[
                    { id: "inspect", label: "Inspect", icon: Video },
                    { id: "calibrate_2pt", label: "2-Point Calib Ruler", icon: Ruler },
                    { id: "set_roi", label: "Set ROI Box", icon: SquareDashed },
                    { id: "manual_point", label: "Manual Point Fix", icon: Crosshair },
                  ].map((tool) => {
                    const Icon = tool.icon;
                    return (
                      <button
                        key={tool.id}
                        onClick={() => setCanvasTool(tool.id as CanvasTool)}
                        className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs border ${
                          canvasTool === tool.id
                            ? "bg-cyan-500/25 border-cyan-400 text-cyan-200"
                            : "bg-slate-900 border-slate-800 text-slate-400 hover:text-white"
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        {tool.label}
                      </button>
                    );
                  })}
                </div>
                <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                  <input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} className="accent-cyan-400" />
                  Overlay Trail
                </label>
              </div>

              {canvasTool === "calibrate_2pt" && (
                <div className="flex flex-wrap items-center gap-2 rounded bg-emerald-950/30 border border-emerald-500/30 px-3 py-2 text-xs">
                  <span className="text-emerald-200 font-semibold">Known Reference Length:</span>
                  <input type="number" step="0.05" min="0.01" value={calibLengthVal} onChange={(e) => setCalibLengthVal(Number(e.target.value))} className="sci-input w-20 text-xs font-mono" />
                  <select value={calibUnit} onChange={(e) => setCalibUnit(e.target.value as any)} className="sci-input w-16 text-xs">
                    <option value="m">m</option>
                    <option value="cm">cm</option>
                  </select>
                  <span className="text-slate-300">
                    {calibP1 ? `P1=(${calibP1[0]}, ${calibP1[1]}) — Click P2 on image` : "Click Point A on known reference object"}
                  </span>
                </div>
              )}

              {canvasTool === "set_roi" && (
                <div className="rounded bg-violet-950/30 border border-violet-500/30 px-3 py-1.5 text-xs text-violet-200">
                  {roiFirstCorner ? `Top-left corner (${roiFirstCorner[0]}, ${roiFirstCorner[1]}) set — Click opposite corner` : "Click top-left corner of ROI box"}
                </div>
              )}

              {canvasTool === "manual_point" && (
                <div className="rounded bg-amber-950/30 border border-amber-500/30 px-3 py-1.5 text-xs text-amber-200">
                  Click anywhere on Frame #{activeFrameIdx} to override its tracked object centroid. ({Object.keys(manualPoints).length} manual override(s) active)
                </div>
              )}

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
                  className="max-h-[380px] w-auto max-w-full object-contain select-none"
                />
              </div>

              {/* Frame-by-frame Playback & Scrubber */}
              <div className="flex flex-wrap items-center gap-2.5">
                <button onClick={() => setPlaying((p) => !p)} className="sci-btn-primary py-1 px-2.5">
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setFramePosIdx((i) => Math.max(0, i - 1));
                  }}
                  className="sci-btn-secondary py-1 px-2 text-xs"
                >
                  Prev
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setFramePosIdx((i) => Math.min(Math.max(0, frameList.length - 1), i + 1));
                  }}
                  className="sci-btn-secondary py-1 px-2 text-xs"
                >
                  Next
                </button>
                <button
                  onClick={() => {
                    setPlaying(false);
                    setFramePosIdx(0);
                  }}
                  className="sci-btn-secondary py-1 px-2"
                >
                  <RotateCcw className="h-3 w-3" />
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
                  className="flex-1 accent-cyan-400"
                />
                <span className="text-xs font-mono text-cyan-300">
                  Frame {activeFrameIdx} (t={Number(traj?.time?.[framePosIdx] || 0).toFixed(2)}s)
                </span>
              </div>
            </div>

            {/* Right Panel: Extracted Parameters, Uncertainties & Actions to PCAMD 2.0 */}
            <div className="lg:col-span-5 space-y-4">
              <div className="sci-panel p-4 space-y-3">
                <h2 className="text-sm font-bold text-white">3. Extracted Physics Quantities & Uncertainty</h2>
                <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                  {Object.entries(pinf?.estimated || {}).map(([k, val]) => (
                    <div key={k} className="rounded bg-slate-950 border border-slate-800 p-2">
                      <span className="block text-[10px] text-slate-500">{k}</span>
                      <span className="text-emerald-300">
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
                  <div className="text-[11px] text-amber-300">
                    Unavailable until calibrated: {pinf.unavailable_without_calibration.join(", ")}
                  </div>
                )}
                <div className="rounded bg-slate-950/90 border border-slate-800 p-2.5 text-[11px] text-slate-400 space-y-1">
                  <div>
                    <strong className="text-slate-200">Method Note: </strong>
                    {pinf?.notes}
                  </div>
                  <div className="font-mono text-cyan-300">
                    Smoothing residual RMSE:{" "}
                    {pinf?.uncertainty?.position_rmse_m !== null && pinf?.uncertainty?.position_rmse_m !== undefined
                      ? `${Number(pinf.uncertainty.position_rmse_m).toFixed(4)} m (${Number(pinf.uncertainty.velocity_rmse_m_s).toFixed(3)} m/s)`
                      : `${Number(pinf?.uncertainty?.position_rmse_px || 0).toFixed(2)} px (${Number(pinf?.uncertainty?.velocity_rmse_px_s || 0).toFixed(1)} px/s)`}
                  </div>
                </div>

                {/* Actions Connecting to Core DYNAMIQ Engines */}
                <div className="pt-2 space-y-2.5 border-t border-slate-800">
                  <button
                    onClick={runToPhysicsPipeline}
                    disabled={physicsLoading}
                    className="sci-btn-primary w-full justify-center"
                  >
                    <Sparkles className="h-4 w-4" />
                    {physicsLoading
                      ? "Running PCAMD 2.0 & Validation..."
                      : "Discover Equations & Validate"}
                  </button>
                  <p className="text-[10px] text-slate-500 text-center">
                    Connects video track directly to PCAMD 2.0, PySINDy, parameter estimation &amp; validation
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <a
                      href={visionCsvUrl(videoId)}
                      download
                      className="sci-btn-secondary flex-1 justify-center"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Export Kinematics CSV
                    </a>
                    {toPhysicsRes && (
                      <>
                        <button onClick={downloadMarkdownReport} className="sci-btn-secondary flex-1 justify-center">
                          <FileText className="h-3.5 w-3.5 text-emerald-400" />
                          Download Report (.md)
                        </button>
                        <Link
                          href={`/discovery?system=${toPhysicsRes.system_id}&dataset=${toPhysicsRes.dataset_id}`}
                          className="sci-btn-secondary w-full justify-center"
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

          {/* Interactive Position / Velocity / Acceleration / Trajectory Graphs (Raw vs Smoothed) */}
          <div className="sci-panel p-4 space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: "trajectory", label: "2D Trajectory & Fit" },
                { id: "position", label: "Position / Angle (Raw vs Smoothed)" },
                { id: "velocity", label: "Velocity (Raw vs Smoothed)" },
                { id: "acceleration", label: "Acceleration (Raw vs Smoothed)" },
              ].map((t) => (
                <button
                  key={t.id}
                  onClick={() => setPlotTab(t.id as any)}
                  className={`px-2.5 py-1 rounded text-xs border ${
                    plotTab === t.id ? "bg-cyan-500/20 border-cyan-400 text-cyan-200" : "bg-slate-900 border-slate-800 text-slate-400"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {plotTab === "trajectory" && (
              <PlotlyChart
                title={metricOk ? "Calibrated Physical 2D Trajectory (meters)" : "Uncalibrated Image-Plane Trajectory (pixels)"}
                xLabel={metricOk ? "x (m)" : "u (px)"}
                yLabel={metricOk ? "y (m)" : "v (px)"}
                height={280}
                traces={[
                  {
                    x: metricOk ? traj.x : traj.pixel_u,
                    y: metricOk ? traj.y : traj.pixel_v,
                    name: "Tracked Object 1",
                    mode: "lines+markers",
                    line: { color: "#22d3ee", width: 2 },
                    marker: { size: 4 },
                  },
                  ...(traj.secondary_pixel_u
                    ? [{
                        x: traj.secondary_pixel_u,
                        y: traj.secondary_pixel_v,
                        name: "Tracked Object 2 (px)",
                        line: { color: "#f472b6", width: 1.8 },
                      }]
                    : []),
                ]}
              />
            )}

            {plotTab === "position" && (
              <PlotlyChart
                title="Raw Tracked Points vs Smoothed State"
                xLabel="Time (s)"
                yLabel={traj.theta ? "theta (rad)" : metricOk ? "m" : "px"}
                height={280}
                traces={
                  traj.theta
                    ? [{ x: traj.time, y: traj.theta, name: "theta (rad)", line: { color: "#22d3ee", width: 2 } }]
                    : [
                        { x: traj.time, y: metricOk ? traj.raw_x : traj.raw_pixel_u, name: "Raw Horizontal", mode: "markers", marker: { color: "#64748b", size: 4 } },
                        { x: traj.time, y: metricOk ? traj.x : traj.pixel_u, name: "Smoothed Horizontal", line: { color: "#22d3ee", width: 2 } },
                        { x: traj.time, y: metricOk ? traj.y : traj.pixel_v, name: "Vertical", line: { color: "#10b981", width: 2 } },
                      ]
                }
              />
            )}

            {plotTab === "velocity" && (
              <PlotlyChart
                title="Raw Finite-Difference vs Savitzky-Golay Smoothed Velocity"
                xLabel="Time (s)"
                yLabel={traj.omega ? "rad/s" : metricOk ? "m/s" : "px/s"}
                height={280}
                traces={
                  traj.omega
                    ? [{ x: traj.time, y: traj.omega, name: "omega (rad/s)", line: { color: "#10b981", width: 2 } }]
                    : [
                        { x: traj.time, y: metricOk ? traj.raw_vx : traj.raw_vx_px_s, name: "Raw vx", line: { color: "#475569", width: 1.2, dash: "dot" } },
                        { x: traj.time, y: metricOk ? traj.vx : traj.vx_px_s, name: "Smoothed vx", line: { color: "#22d3ee", width: 2 } },
                        { x: traj.time, y: metricOk ? traj.vy : traj.vy_px_s, name: "Smoothed vy", line: { color: "#10b981", width: 2 } },
                      ]
                }
              />
            )}

            {plotTab === "acceleration" && (
              <PlotlyChart
                title="Smoothed Acceleration Extraction"
                xLabel="Time (s)"
                yLabel={traj.alpha ? "rad/s^2" : metricOk ? "m/s^2" : "px/s^2"}
                height={280}
                traces={
                  traj.alpha
                    ? [{ x: traj.time, y: traj.alpha, name: "alpha (rad/s^2)", line: { color: "#a78bfa", width: 2 } }]
                    : [
                        { x: traj.time, y: metricOk ? traj.ax : traj.ax_px_s2, name: "ax", line: { color: "#22d3ee", width: 1.8 } },
                        { x: traj.time, y: metricOk ? traj.ay : traj.ay_px_s2, name: "ay", line: { color: "#a78bfa", width: 2 } },
                      ]
                }
              />
            )}
          </div>

          {/* Connected PCAMD 2.0 + PySINDy + Validation + Report Output */}
          {toPhysicsRes && (
            <div className="sci-panel p-5 border-emerald-500/40 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-bold text-white flex items-center gap-2">
                  <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                  Video-to-Physics Discovery & Validation Results (Dataset ID: {toPhysicsRes.dataset_id})
                </h2>
                <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-mono text-emerald-300">
                  Validation: {toPhysicsRes.validation?.overall_status?.toUpperCase() || "COMPLETED"}
                </span>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="space-y-2 min-w-0">
                  <div className="text-xs font-semibold text-emerald-300">PCAMD 2.0 Discovered Equation(s) from Video</div>
                  {toPhysicsRes.pcamd_v2?.equations?.map((eq: any, i: number) => (
                    <div key={i} className="rounded bg-slate-950 border border-emerald-500/40 px-3 py-2 min-w-0">
                      <MathBlock latex={eq.latex} display />
                    </div>
                  ))}
                  {toPhysicsRes.sindy?.discovered_equations && (
                    <>
                      <div className="text-xs font-semibold text-cyan-300 pt-1">PySINDy Baseline on Video Track</div>
                      {toPhysicsRes.sindy.discovered_equations.map((eq: any, i: number) => (
                        <div key={i} className="rounded bg-slate-950 border border-slate-800 px-3 py-2 min-w-0">
                          <MathBlock latex={eq.latex} display />
                        </div>
                      ))}
                    </>
                  )}
                </div>

                <div className="min-w-0">
                  {toPhysicsRes.pcamd_v2?.stage_data && (
                    <PlotlyChart
                      title="Observed Video Trajectory vs Discovered PCAMD 2.0 Rollout"
                      xLabel="Time (s)"
                      yLabel={toPhysicsRes.pcamd_v2.coord_names[0]}
                      height={240}
                      traces={[
                        {
                          x: toPhysicsRes.pcamd_v2.stage_data.time,
                          y: toPhysicsRes.pcamd_v2.stage_data.smooth_q[toPhysicsRes.pcamd_v2.coord_names[0]],
                          name: "Observed Video Track",
                          line: { color: "#22d3ee", width: 2 },
                        },
                        ...(toPhysicsRes.pcamd_v2.stage_data.rollout_q?.[toPhysicsRes.pcamd_v2.coord_names[0]]
                          ? [{
                              x: toPhysicsRes.pcamd_v2.stage_data.time,
                              y: toPhysicsRes.pcamd_v2.stage_data.rollout_q[toPhysicsRes.pcamd_v2.coord_names[0]],
                              name: "Discovered PCAMD 2.0 Simulation",
                              line: { color: "#10b981", width: 2, dash: "dash" as const },
                            }]
                          : []),
                      ]}
                    />
                  )}
                </div>
              </div>

              <div className="rounded-md bg-slate-950/90 border border-slate-800 p-4 max-h-80 overflow-y-auto">
                <MarkdownProse text={toPhysicsRes.markdown_report} />
              </div>
            </div>
          )}

          {/* Transparent Camera & Perspective Limitations */}
          <div className="sci-panel p-4 space-y-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
              Documented Computer Vision Limitations & Physical Assumptions
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs">
              {(analysis.limitations || []).map((lim: any) => (
                <div key={lim.factor} className="rounded bg-slate-950 border border-slate-800 p-2.5">
                  <div className="font-semibold text-slate-200">{lim.factor}</div>
                  <div className="text-[11px] text-slate-400 mt-1">{lim.impact}</div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
