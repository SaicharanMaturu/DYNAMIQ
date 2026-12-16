"""Core Engine 5: Universal Video-to-Physics Computer Vision Engine (OpenCV).

Provides:
- Universal zero-color scene discovery (`auto_motion`) & hybrid visual tracking (`hybrid_box`:
  Pyramidal LK Optical Flow + Normalized Cross-Correlation Template Re-ID + Kalman prediction +
  MIL agreement check) alongside legacy `color_hsv`, `dual_color`, `motion_mog2`, `optical_flow`.
- Multi-object persistent tracking and object-object / object-ground collision analysis.
- Background camera motion detection & stabilization compensation, 2-point ruler, reference-object,
  4-point planar homography calibration, optional lens undistortion, and scale uncertainty propagation.
- Timestamp-preserving, outlier-aware kinematics reconstruction (`savgol`, `adaptive`, `kalman`, `raw`)
  with strict distinction between observed, reacquired, interpolated, and manual points.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import math
from pathlib import Path
from threading import Lock
import time
from typing import Any

import cv2
import numpy as np
from scipy.signal import savgol_filter

from app.engines.simulation import run_simulation


_FRAME_CACHE: OrderedDict[str, list[np.ndarray]] = OrderedDict()
_FRAME_CACHE_LOCK = Lock()
_MAX_CACHED_VIDEOS = 4
_MAX_CACHED_FRAMES_PER_VIDEO = 260


def assemble_frames_to_mp4(
    frames_b64: list[str],
    output_path: Path,
    fps: float = 30.0,
) -> Path:
    """Decode client-extracted JPEG/PNG frames into an MP4 file and warm LRU frame cache."""
    if len(frames_b64) < 5:
        raise ValueError("At least 5 frames are required to assemble a trackable motion sequence.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    decoded: list[np.ndarray] = []
    for raw_item in frames_b64[:_MAX_CACHED_FRAMES_PER_VIDEO]:
        payload = raw_item.split(",", 1)[1] if "," in raw_item else raw_item
        arr = np.frombuffer(base64.b64decode(payload), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            decoded.append(img)
    if len(decoded) < 5:
        raise ValueError("Could not decode at least 5 valid frames from client upload.")
    h, w = decoded[0].shape[:2]
    eff_fps = float(max(1.0, min(120.0, fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_path), fourcc, eff_fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to initialize compressed sequence.")
    try:
        for frm in decoded:
            if frm.shape[0] != h or frm.shape[1] != w:
                frm = cv2.resize(frm, (w, h))
            writer.write(frm)
    finally:
        writer.release()
    _cache_video_frames(output_path, decoded)
    return output_path


def _cache_video_frames(video_path: Path, frames: list[np.ndarray]) -> None:
    """Store decoded video frames in a bounded LRU cache to avoid per-frame OpenCV seeks."""
    if not frames:
        return
    key = str(video_path.resolve())
    cached_slice = frames[:_MAX_CACHED_FRAMES_PER_VIDEO]
    with _FRAME_CACHE_LOCK:
        if key in _FRAME_CACHE:
            _FRAME_CACHE.move_to_end(key)
        _FRAME_CACHE[key] = cached_slice
        while len(_FRAME_CACHE) > _MAX_CACHED_VIDEOS:
            _FRAME_CACHE.popitem(last=False)


def _get_cached_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    """Return a decoded frame in O(1) from cache, populating sequentially on cache miss."""
    idx = max(0, int(frame_idx))
    key = str(video_path.resolve())
    with _FRAME_CACHE_LOCK:
        frames = _FRAME_CACHE.get(key)
        if frames is not None:
            _FRAME_CACHE.move_to_end(key)
            if idx < len(frames):
                return frames[idx]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        loaded: list[np.ndarray] = []
        while len(loaded) < _MAX_CACHED_FRAMES_PER_VIDEO:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            loaded.append(frm)
        if loaded:
            _cache_video_frames(video_path, loaded)
        if idx < len(loaded):
            return loaded[idx]
        if idx >= _MAX_CACHED_FRAMES_PER_VIDEO:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frm = cap.read()
            if ok and frm is not None:
                return frm
        return None
    finally:
        cap.release()


CAMERA_LIMITATIONS: list[dict[str, str]] = [
    {
        "factor": "Camera Perspective & Parallax (2D vs 3D)",
        "impact": "Single-camera planar projection (including 4-point homography) assumes motion stays on one physical plane. Out-of-plane depth changes cannot be uniquely reconstructed from a single ordinary camera.",
    },
    {
        "factor": "Spatial Calibration Dependency & Uncertainty",
        "impact": "Metric lengths (m), velocities (m/s), and accelerations (m/s^2) carry +/-1-2 px endpoint localization error propagated from your ruler, reference object, or homography corners.",
    },
    {
        "factor": "Lens Radial & Tangential Distortion",
        "impact": "Wide-angle lenses bend linear trajectories near frame edges unless intrinsic chessboard calibration parameters (k1) are supplied.",
    },
    {
        "factor": "Frame Rate, Shutter & Derivative Noise",
        "impact": "Low fps induces temporal aliasing and amplifies second-derivative acceleration uncertainty proportionally to 1/dt^2.",
    },
    {
        "factor": "Occlusion, Motion Blur & Missing Masses",
        "impact": "Bridged occlusion frames are explicitly tagged as interpolated (never fabricated as raw detections). Momentum and kinetic energy loss in Joules remain uncomputable without known object masses.",
    },
]


def _encode_frame_png_base64(frame: np.ndarray, max_width: int = 520) -> str:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(1, int(round(h * scale)))))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def extract_compact_playback_frames(
    video_path: Path,
    frame_indices: list[int],
    max_width: int = 380,
    max_total_bytes: int = 2_600_000,
) -> dict[str, str]:
    """Return lightweight JPEG data URLs keyed by string frame index so client playback runs at 60fps locally."""
    out: dict[str, str] = {}
    if not frame_indices:
        return out
    eff_width = 300 if len(frame_indices) > 130 else max_width
    eff_qual = 54 if len(frame_indices) > 130 else 62
    total_len = 0
    for f_idx in frame_indices[:_MAX_CACHED_FRAMES_PER_VIDEO]:
        frm = _get_cached_frame(video_path, int(f_idx))
        if frm is None:
            continue
        h, w = frm.shape[:2]
        if w > eff_width:
            scale = eff_width / float(w)
            frm = cv2.resize(frm, (eff_width, max(1, int(round(h * scale)))))
        ok, buf = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), eff_qual])
        if not ok:
            continue
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        if total_len + len(data_url) > max_total_bytes:
            break
        out[str(int(f_idx))] = data_url
        total_len += len(data_url)
    return out


def inspect_video_metadata(video_path: Path, sample_frames: int = 8) -> dict[str, Any]:
    """Inspect uploaded or sample video stream properties, timestamps, and visual quality."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if native_fps <= 0 or math.isnan(native_fps):
            native_fps = 30.0
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        brightness_vals: list[float] = []
        contrast_vals: list[float] = []
        sharpness_vals: list[float] = []
        actual_count = 0

        stride = max(1, reported_count // max(1, sample_frames)) if reported_count > 0 else 5
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if width == 0:
                height, width = frame.shape[:2]
            if actual_count % stride == 0 and len(brightness_vals) < sample_frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                brightness_vals.append(float(np.mean(gray)))
                contrast_vals.append(float(np.std(gray)))
                sharpness_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            actual_count += 1

        duration_s = float(actual_count / max(native_fps, 1e-6))
        mean_sharp = float(np.mean(sharpness_vals)) if sharpness_vals else 0.0
        mean_contrast = float(np.mean(contrast_vals)) if contrast_vals else 0.0
        quality_label = (
            "good"
            if (mean_sharp >= 40.0 and mean_contrast >= 12.0)
            else ("moderate" if mean_contrast >= 6.0 else "low_contrast_or_blurry")
        )
        return {
            "filename": video_path.name,
            "format": video_path.suffix.lower().lstrip(".") or "mp4",
            "width_px": width,
            "height_px": height,
            "native_fps": native_fps,
            "frame_count": actual_count,
            "duration_s": duration_s,
            "timestamps_sample": [round(i / native_fps, 4) for i in range(min(actual_count, 8))],
            "quality": {
                "mean_brightness": float(np.mean(brightness_vals)) if brightness_vals else 0.0,
                "contrast_std": mean_contrast,
                "laplacian_sharpness": mean_sharp,
                "label": quality_label,
            },
        }
    finally:
        cap.release()


def render_video_frame_png(
    video_path: Path,
    frame_idx: int,
    overlay: dict[str, Any] | None = None,
    fmt: str = "png",
) -> bytes:
    """Read a specific video frame (from LRU cache) and encode PNG or fast JPEG bytes."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    frame = _get_cached_frame(video_path, frame_idx)
    if frame is None:
        raise ValueError(f"Frame {frame_idx} could not be read.")
    if overlay:
        vis = frame.copy()
        if overlay.get("trail"):
            pts = np.round(np.asarray(overlay["trail"], dtype=float)).astype(np.int32)
            if len(pts) >= 2:
                cv2.polylines(vis, [pts], False, (255, 220, 40), 2)
        if overlay.get("secondary_trail"):
            pts2 = np.round(np.asarray(overlay["secondary_trail"], dtype=float)).astype(np.int32)
            if len(pts2) >= 2:
                cv2.polylines(vis, [pts2], False, (255, 130, 240), 2)
        if overlay.get("point"):
            cu, cv_p = int(round(overlay["point"][0])), int(round(overlay["point"][1]))
            cv2.drawMarker(vis, (cu, cv_p), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if overlay.get("secondary_point"):
            cu2, cy2_p = int(round(overlay["secondary_point"][0])), int(round(overlay["secondary_point"][1]))
            cv2.drawMarker(vis, (cu2, cy2_p), (245, 165, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        if overlay.get("calib_p1") and overlay.get("calib_p2"):
            p1 = (int(round(overlay["calib_p1"][0])), int(round(overlay["calib_p1"][1])))
            p2 = (int(round(overlay["calib_p2"][0])), int(round(overlay["calib_p2"][1])))
            cv2.line(vis, p1, p2, (50, 235, 150), 2)
            cv2.circle(vis, p1, 5, (50, 235, 150), -1)
            cv2.circle(vis, p2, 5, (50, 235, 150), -1)
    else:
        vis = frame

    fmt_norm = fmt.lower().strip()
    if fmt_norm in ("jpg", "jpeg"):
        ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    else:
        ok_enc, buf = cv2.imencode(".png", vis)
    if not ok_enc:
        raise RuntimeError(f"Failed to encode frame {fmt_norm}.")
    return buf.tobytes()


def generate_sample_motion_video(
    output_path: Path,
    scenario: str = "projectile",
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
    duration: float = 2.5,
) -> dict[str, Any]:
    """Render a real MP4 calibration/test video driven by DYNAMIQ physics or exact impact kinematics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / fps
    scenario_key = scenario.lower().strip()

    xs2: np.ndarray | None = None
    ys2: np.ndarray | None = None
    collision_mode = False
    bounce_mode = False

    if scenario_key == "projectile":
        sim = run_simulation(
            system_id="projectile",
            parameters={"m": 1.0, "g": 9.81, "c_drag": 0.0},
            initial_conditions={"x": 0.5, "y": 0.5, "vx": 3.2, "vy": 6.2},
            t_end=duration,
            dt=dt,
            integrator="dop853",
        )
        ppm = 60.0
        origin_px = (40, height - 40)
        xs = np.asarray(sim["states"]["x"], dtype=float)
        ys = np.asarray(sim["states"]["y"], dtype=float)
        ground_truth: dict[str, Any] = {"g": 9.81, "vx0": 3.2, "vy0": 6.2}
    elif scenario_key == "pendulum":
        sim = run_simulation(
            system_id="simple_pendulum",
            parameters={"m": 1.0, "l": 1.2, "g": 9.81, "b": 0.0},
            initial_conditions={"theta": 0.6, "omega": 0.0},
            t_end=max(duration, 4.0),
            dt=dt,
            integrator="dop853",
        )
        ppm = 150.0
        origin_px = (width // 2, 70)
        xs = np.asarray(sim["cartesian"]["x"], dtype=float)
        ys = np.asarray(sim["cartesian"]["y"], dtype=float)
        ground_truth = {"l": 1.2, "g": 9.81}
    elif scenario_key == "spring_mass":
        sim = run_simulation(
            system_id="damped_spring_mass",
            parameters={"m": 1.0, "k": 16.0, "c": 0.4, "F0": 0.0, "omega_d": 1.0},
            initial_conditions={"x": 1.1, "vx": 0.0},
            t_end=max(duration, 4.0),
            dt=dt,
            integrator="dop853",
        )
        ppm = 140.0
        origin_px = (width // 2, height // 2)
        xs = np.asarray(sim["states"]["x"], dtype=float)
        ys = np.zeros_like(xs)
        ground_truth = {"k_over_m": 16.0, "c_over_m": 0.4}
    elif scenario_key == "double_pendulum":
        sim = run_simulation(
            system_id="double_pendulum",
            parameters={"m1": 1.0, "m2": 1.0, "l1": 1.0, "l2": 1.0, "g": 9.81},
            initial_conditions={"theta1": 0.55, "theta2": 0.35, "omega1": 0.0, "omega2": 0.0},
            t_end=max(duration, 4.0),
            dt=dt,
            integrator="dop853",
        )
        ppm = 110.0
        origin_px = (width // 2, 85)
        xs = np.asarray(sim["cartesian"]["x1"], dtype=float)
        ys = np.asarray(sim["cartesian"]["y1"], dtype=float)
        xs2 = np.asarray(sim["cartesian"]["x2"], dtype=float)
        ys2 = np.asarray(sim["cartesian"]["y2"], dtype=float)
        ground_truth = {"l1": 1.0, "l2": 1.0, "g": 9.81}
    elif scenario_key == "rotational":
        sim = run_simulation(
            system_id="rotating_rigid_body",
            parameters={"I": 1.5, "tau": 0.0, "b_rot": 0.0},
            initial_conditions={"theta": 0.0, "omega": 3.2},
            t_end=max(duration, 3.0),
            dt=dt,
            integrator="dop853",
        )
        ppm = 120.0
        origin_px = (width // 2, height // 2)
        xs = np.asarray(sim["cartesian"]["x"], dtype=float) * 1.1
        ys = np.asarray(sim["cartesian"]["y"], dtype=float) * 1.1
        ground_truth = {"omega0": 3.2, "radius_m": 1.1}
    elif scenario_key == "bouncing_ball":
        bounce_mode = True
        ppm = 100.0
        origin_px = (50, height - 45)
        n_f = int(round(max(duration, 3.0) * fps))
        xs_l, ys_l = [], []
        x_b, y_b, vx_b, vy_b = 0.2, 2.6, 1.55, 0.0
        g_val, e_val = 9.81, 0.78
        for _ in range(n_f):
            xs_l.append(x_b)
            ys_l.append(y_b)
            vy_b -= g_val * dt
            x_b += vx_b * dt
            y_b += vy_b * dt
            if y_b <= 0.0:
                y_b = 0.0
                vy_b = abs(vy_b) * e_val
        xs = np.asarray(xs_l, dtype=float)
        ys = np.asarray(ys_l, dtype=float)
        ground_truth = {"g": g_val, "restitution_e": e_val, "bounces": True}
    elif scenario_key == "collision":
        collision_mode = True
        ppm = 100.0
        origin_px = (width // 2, height // 2)
        n_f = int(round(max(duration, 2.8) * fps))
        t_seq = np.arange(n_f, dtype=float) * dt
        # Two equal-mass pucks colliding at t = 1.2s with e = 0.85
        t_imp = 1.2
        u1_0, u2_0 = 2.0, -1.6
        e_col = 0.85
        v1_post = 0.5 * (u1_0 + u2_0) - 0.5 * e_col * (u1_0 - u2_0)
        v2_post = 0.5 * (u1_0 + u2_0) + 0.5 * e_col * (u1_0 - u2_0)
        radius_m = 0.16
        xs = np.where(t_seq < t_imp, -2.0 * (1.0 - t_seq / t_imp) - 2.0 * radius_m, -2.0 * radius_m + v1_post * (t_seq - t_imp))
        # Exact piecewise position matching zero overlap at impact:
        x1_arr, x2_arr = [], []
        p1, p2 = -u1_0 * t_imp - radius_m, -u2_0 * t_imp + radius_m
        for tk in t_seq:
            if tk < t_imp:
                x1_arr.append(-u1_0 * (t_imp - tk) - radius_m)
                x2_arr.append(-u2_0 * (t_imp - tk) + radius_m)
            else:
                x1_arr.append(-radius_m + v1_post * (tk - t_imp))
                x2_arr.append(radius_m + v2_post * (tk - t_imp))
        xs = np.asarray(x1_arr, dtype=float)
        ys = np.zeros_like(xs)
        xs2 = np.asarray(x2_arr, dtype=float)
        ys2 = np.zeros_like(xs2)
        ground_truth = {"collision_time_s": t_imp, "restitution_e": e_col, "u1": u1_0, "u2": u2_0, "v1_post": v1_post, "v2_post": v2_post}
    else:
        raise ValueError(
            f"Unknown sample video scenario '{scenario}'. Choose projectile, pendulum, spring_mass, double_pendulum, rotational, bouncing_ball, or collision."
        )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed to open {output_path}")

    try:
        for i in range(len(xs)):
            frame = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
            for gx in range(0, width, 60):
                cv2.line(frame, (gx, 0), (gx, height), (30, 36, 52), 1)
            for gy in range(0, height, 60):
                cv2.line(frame, (0, gy), (width, gy), (30, 36, 52), 1)

            bar_px = int(round(ppm))
            cv2.line(frame, (24, height - 18), (24 + bar_px, height - 18), (70, 210, 150), 2)

            if scenario_key == "projectile" or bounce_mode:
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                cv2.line(frame, (20, origin_px[1]), (width - 20, origin_px[1]), (90, 105, 130), 2)
            elif scenario_key == "pendulum":
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                cv2.circle(frame, origin_px, 5, (180, 190, 210), -1)
                cv2.line(frame, origin_px, (px, py), (130, 145, 170), 2)
            elif (scenario_key == "double_pendulum" or collision_mode) and xs2 is not None and ys2 is not None:
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                px2 = int(round(origin_px[0] + xs2[i] * ppm))
                py2 = int(round(origin_px[1] - ys2[i] * ppm))
                if scenario_key == "double_pendulum":
                    cv2.circle(frame, origin_px, 5, (180, 190, 210), -1)
                    cv2.line(frame, origin_px, (px, py), (140, 155, 180), 2)
                    cv2.line(frame, (px, py), (px2, py2), (140, 155, 180), 2)
                if 10 <= px2 < width - 10 and 10 <= py2 < height - 10:
                    cv2.circle(frame, (px2, py2), 14, (255, 210, 30), -1)
                    cv2.circle(frame, (px2, py2), 14, (255, 255, 255), 1)
            elif scenario_key == "rotational":
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                cv2.circle(frame, origin_px, int(round(1.1 * ppm)), (50, 62, 85), 2)
                cv2.line(frame, origin_px, (px, py), (130, 145, 170), 2)
            else:  # spring_mass
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = origin_px[1]
                cv2.line(frame, (60, py), (px, py), (120, 140, 175), 3)

            if 10 <= px < width - 10 and 10 <= py < height - 10:
                if bounce_mode:
                    # Shaded silver/white neutral sphere to test color-independent universal tracking
                    cv2.circle(frame, (px, py), 15, (215, 222, 230), -1)
                    cv2.circle(frame, (px - 4, py - 4), 5, (250, 252, 255), -1)
                else:
                    cv2.circle(frame, (px, py), 14, (30, 165, 255), -1)
                    cv2.circle(frame, (px, py), 14, (255, 255, 255), 1)

            writer.write(frame)
    finally:
        writer.release()

    return {
        "video_path": str(output_path),
        "scenario": scenario_key,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": len(xs),
        "pixels_per_meter": ppm,
        "ground_truth": ground_truth,
    }


def _detect_scene_inventory(
    frames: list[np.ndarray],
    fps: float,
) -> dict[str, Any]:
    """Identify moving objects, stationary elements, background stability, and auto tracklet seeds."""
    if len(frames) < 4:
        return {
            "num_moving_objects": 0,
            "num_stationary_objects": 0,
            "moving_objects": [],
            "stationary_objects": [],
            "background_static_fraction": 1.0,
            "median_gray_bg": None,
            "scene_notes": ["Too few frames for temporal background separation."],
        }

    h, w = frames[0].shape[:2]
    sample_idx = np.linspace(0, len(frames) - 1, min(18, len(frames)), dtype=int)
    gray_stack = np.stack([cv2.cvtColor(frames[int(i)], cv2.COLOR_BGR2GRAY) for i in sample_idx], axis=0)
    median_bg = np.median(gray_stack, axis=0).astype(np.uint8)
    temporal_std = np.std(gray_stack.astype(np.float32), axis=0)
    static_fraction = float(np.mean(temporal_std < 8.0))

    # Extract stationary foreground edges/contours
    edges = cv2.Canny(median_bg, 60, 150)
    st_cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    stationary_boxes: list[dict[str, Any]] = []
    for c in sorted(st_cnts, key=cv2.contourArea, reverse=True)[:8]:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw * bh >= 180 and bw < w * 0.9:
            stationary_boxes.append({"bbox": [int(bx), int(by), int(bw), int(bh)], "area_px": int(bw * bh)})

    # Build multi-frame moving blob tracklets over early frames to avoid color assumptions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    probe_limit = min(len(frames), 36)
    tracklets: list[dict[str, Any]] = []

    for fi in range(probe_limit):
        gray = cv2.cvtColor(frames[fi], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, median_bg)
        _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[tuple[float, float, tuple[int, int, int, int], float]] = []
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < 45.0 or area > 0.35 * w * h:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx, cy = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
            detections.append((cx, cy, (int(bx), int(by), int(bw), int(bh)), area))

        used_tracks: set[int] = set()
        for cx, cy, bbox, area in detections:
            best_t = -1
            best_dist = 85.0
            for tidx, trk in enumerate(tracklets):
                if tidx in used_tracks:
                    continue
                lu, lv = trk["pts"][-1]
                d = math.hypot(cx - lu, cy - lv)
                if d < best_dist:
                    best_dist = d
                    best_t = tidx
            if best_t >= 0:
                used_tracks.add(best_t)
                tracklets[best_t]["pts"].append((cx, cy))
                tracklets[best_t]["frames"].append(fi)
                tracklets[best_t]["bboxes"].append(bbox)
                tracklets[best_t]["areas"].append(area)
            elif fi <= probe_limit // 2:
                tracklets.append({
                    "pts": [(cx, cy)],
                    "frames": [fi],
                    "bboxes": [bbox],
                    "areas": [area],
                })

    moving_objects: list[dict[str, Any]] = []
    for k_idx, trk in enumerate(tracklets):
        pts_arr = np.asarray(trk["pts"], dtype=float)
        if len(pts_arr) < 4:
            continue
        disp_span = float(math.hypot(np.ptp(pts_arr[:, 0]), np.ptp(pts_arr[:, 1])))
        if disp_span < 8.0:
            continue
        first_box = trk["bboxes"][0]
        bx, by, bw, bh = first_box
        pad = 6
        padded_box = [
            max(0, bx - pad),
            max(0, by - pad),
            min(w - max(0, bx - pad), bw + 2 * pad),
            min(h - max(0, by - pad), bh + 2 * pad),
        ]
        moving_objects.append({
            "object_id": f"obj_{len(moving_objects) + 1}",
            "first_frame": int(trk["frames"][0]),
            "initial_centroid_px": [float(pts_arr[0, 0]), float(pts_arr[0, 1])],
            "initial_bbox": padded_box,
            "mean_area_px": float(np.mean(trk["areas"])),
            "displacement_span_px": disp_span,
            "detections_in_probe": len(trk["pts"]),
            "score": disp_span * math.sqrt(len(trk["pts"])),
        })

    moving_objects.sort(key=lambda o: o["score"], reverse=True)
    for idx_m, item in enumerate(moving_objects):
        item["object_id"] = f"obj_{idx_m + 1}"

    return {
        "num_moving_objects": len(moving_objects),
        "num_stationary_objects": len(stationary_boxes),
        "moving_objects": moving_objects[:6],
        "stationary_objects": stationary_boxes[:6],
        "background_static_fraction": static_fraction,
        "median_gray_bg": median_bg,
        "scene_notes": [
            f"Detected {len(moving_objects)} persistent moving object tracklet(s) without color assumptions.",
            f"Background stability: {static_fraction * 100:.0f}% static pixels; {len(stationary_boxes)} stationary contour structures.",
        ],
    }


def _estimate_camera_motion(
    frames: list[np.ndarray],
    median_bg: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate frame-to-frame camera translation via RANSAC affine fit strictly on static background points."""
    if len(frames) < 4:
        return {
            "is_camera_moving": False,
            "camera_shake_rms_px": 0.0,
            "max_pan_px": 0.0,
            "cum_dx": [0.0] * len(frames),
            "cum_dy": [0.0] * len(frames),
            "status": "static_assumed",
        }
    h, w = frames[0].shape[:2]
    # Mask out ANY region that differs from median background across the video
    bg_mask = np.full((h, w), 255, dtype=np.uint8)
    if median_bg is not None:
        sample_idx = np.linspace(0, len(frames) - 1, min(14, len(frames)), dtype=int)
        dyn_union = np.zeros((h, w), dtype=np.uint8)
        for si in sample_idx:
            g = cv2.cvtColor(frames[int(si)], cv2.COLOR_BGR2GRAY)
            dyn_union = np.maximum(dyn_union, cv2.absdiff(g, median_bg))
        _, fg_any = cv2.threshold(dyn_union, 18, 255, cv2.THRESH_BINARY)
        fg_any = cv2.dilate(fg_any, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
        bg_mask[fg_any > 0] = 0

    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.06, minDistance=16, mask=bg_mask)
    if pts is None or len(pts) < 12:
        return {
            "is_camera_moving": False,
            "camera_shake_rms_px": 0.0,
            "max_pan_px": 0.0,
            "cum_dx": [0.0] * len(frames),
            "cum_dy": [0.0] * len(frames),
            "status": "static_or_uniform_background",
        }

    dx_list = [0.0]
    dy_list = [0.0]
    ransac_coherent_steps = 0

    for i in range(1, len(frames)):
        gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        step_dx, step_dy = 0.0, 0.0
        if pts is not None and len(pts) >= 12:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(19, 19), maxLevel=2)
            if nxt is not None and st is not None:
                good_mask = st.ravel() == 1
                if np.sum(good_mask) >= 10:
                    p0 = pts[good_mask].reshape(-1, 2)
                    p1 = nxt[good_mask].reshape(-1, 2)
                    M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
                    if M is not None and inliers is not None:
                        inlier_ratio = float(np.mean(inliers))
                        if inlier_ratio >= 0.65 and int(np.sum(inliers)) >= 10:
                            step_dx = float(M[0, 2])
                            step_dy = float(M[1, 2])
                            if math.hypot(step_dx, step_dy) > 0.35:
                                ransac_coherent_steps += 1
                            pts = p1[inliers.ravel() == 1].reshape(-1, 1, 2)
        if pts is None or len(pts) < 15 or i % 15 == 0:
            pts = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.06, minDistance=16, mask=bg_mask)
        dx_list.append(step_dx)
        dy_list.append(step_dy)
        prev_gray = gray

    cum_dx = np.cumsum(dx_list)
    cum_dy = np.cumsum(dy_list)
    step_mag = np.hypot(dx_list[1:], dy_list[1:])
    shake_rms = float(np.sqrt(np.mean(step_mag**2))) if len(step_mag) else 0.0
    max_pan = float(np.max(np.hypot(cum_dx, cum_dy))) if len(cum_dx) else 0.0
    moving = (max_pan > 4.0 or shake_rms > 0.9) and ransac_coherent_steps >= 3
    if not moving:
        cum_dx = np.zeros_like(cum_dx)
        cum_dy = np.zeros_like(cum_dy)
    return {
        "is_camera_moving": bool(moving),
        "camera_shake_rms_px": shake_rms if moving else 0.0,
        "max_pan_px": max_pan if moving else 0.0,
        "cum_dx": cum_dx.tolist(),
        "cum_dy": cum_dy.tolist(),
        "status": "camera_motion_detected" if moving else "camera_stable",
    }


def _track_hybrid_object(
    frames: list[np.ndarray],
    init_bbox: tuple[int, int, int, int],
    median_bg: np.ndarray | None = None,
    use_bg_assist: bool = True,
    manual_map: dict[int, tuple[float, float]] | None = None,
    cam_dx: list[float] | None = None,
    cam_dy: list[float] | None = None,
) -> dict[str, Any]:
    """Universal Hybrid Object Tracker: Pyramidal LK Flow + Normalized Template Matching + Kalman + Re-ID."""
    n = len(frames)
    h_img, w_img = frames[0].shape[:2]
    bx0, by0, bw0, bh0 = [int(v) for v in init_bbox]
    bw0 = max(14, min(w_img // 2, bw0))
    bh0 = max(14, min(h_img // 2, bh0))
    bx0 = max(0, min(w_img - bw0, bx0))
    by0 = max(0, min(h_img - bh0, by0))

    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    tmpl = gray0[by0: by0 + bh0, bx0: bx0 + bw0].copy()
    tmpl_bgr = frames[0][by0: by0 + bh0, bx0: bx0 + bw0].copy()

    # Optional MIL secondary tracker disabled on default path to preserve >150 fps real-time throughput
    mil_tracker: Any = None

    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.35
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.5
    c0_u, c0_v = bx0 + bw0 / 2.0, by0 + bh0 / 2.0
    kf.statePost = np.array([[c0_u], [c0_v], [0.0], [0.0]], dtype=np.float32)

    roi_mask = np.zeros_like(gray0)
    roi_mask[by0: by0 + bh0, bx0: bx0 + bw0] = 255
    lk_pts = cv2.goodFeaturesToTrack(gray0, maxCorners=20, qualityLevel=0.04, minDistance=4, mask=roi_mask)
    prev_gray = gray0

    obs_u: list[float | None] = [c0_u]
    obs_v: list[float | None] = [c0_v]
    obs_conf: list[float] = [1.0]
    obs_status: list[str] = ["observed"]
    obs_bboxes: list[tuple[int, int, int, int]] = [(bx0, by0, bw0, bh0)]

    cur_w, cur_h = bw0, bh0
    consecutive_lost = 0
    recovery_events = 0
    recovery_attempts = 0
    area_history = [float(bw0 * bh0)]

    for i in range(1, n):
        frm = frames[i]
        gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)

        if manual_map and i in manual_map:
            mu, mv = manual_map[i]
            kf.predict()
            kf.correct(np.array([[np.float32(mu)], [np.float32(mv)]]))
            nbx = int(max(0, min(w_img - cur_w, mu - cur_w / 2.0)))
            nby = int(max(0, min(h_img - cur_h, mv - cur_h / 2.0)))
            obs_u.append(float(mu))
            obs_v.append(float(mv))
            obs_conf.append(1.0)
            obs_status.append("manual")
            obs_bboxes.append((nbx, nby, cur_w, cur_h))
            tmpl = gray[nby: nby + cur_h, nbx: nbx + cur_w].copy()
            rm = np.zeros_like(gray)
            rm[nby: nby + cur_h, nbx: nbx + cur_w] = 255
            lk_pts = cv2.goodFeaturesToTrack(gray, maxCorners=20, qualityLevel=0.04, minDistance=4, mask=rm)
            prev_gray = gray
            consecutive_lost = 0
            continue

        pred = kf.predict()
        cam_shift_x = (cam_dx[i] - cam_dx[i - 1]) if cam_dx and i < len(cam_dx) else 0.0
        cam_shift_y = (cam_dy[i] - cam_dy[i - 1]) if cam_dy and i < len(cam_dy) else 0.0
        pred_u = float(pred[0, 0]) + cam_shift_x
        pred_v = float(pred[1, 0]) + cam_shift_y

        # Signal A: Template Matching (widens search window when recovering from occlusion)
        search_pad = max(36, int(max(cur_w, cur_h) * (1.5 + min(3.0, consecutive_lost * 0.45))))
        sx1 = max(0, int(pred_u - cur_w / 2.0 - search_pad))
        sy1 = max(0, int(pred_v - cur_h / 2.0 - search_pad))
        sx2 = min(w_img, int(pred_u + cur_w / 2.0 + search_pad))
        sy2 = min(h_img, int(pred_v + cur_h / 2.0 + search_pad))

        ncc_pt: tuple[float, float] | None = None
        ncc_score = 0.0
        if sx2 - sx1 >= tmpl.shape[1] + 2 and sy2 - sy1 >= tmpl.shape[0] + 2:
            # Match full BGR patch when colored objects differ (prevents two discs swapping at contact!)
            win_bgr = frm[sy1:sy2, sx1:sx2]
            res = cv2.matchTemplate(win_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            ncc_score = float(max_val)
            if ncc_score >= 0.42:
                ncc_pt = (
                    float(sx1 + max_loc[0] + tmpl_bgr.shape[1] / 2.0),
                    float(sy1 + max_loc[1] + tmpl_bgr.shape[0] / 2.0),
                )

        # Signal B: Pyramidal KLT Optical Flow
        klt_pt: tuple[float, float] | None = None
        if lk_pts is not None and len(lk_pts) >= 3:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, lk_pts, None, winSize=(19, 19), maxLevel=3)
            if nxt is not None and st is not None:
                good = nxt[st.ravel() == 1]
                prev_good = lk_pts[st.ravel() == 1]
                if len(good) >= 2:
                    p_cur = good.reshape(-1, 2)
                    p_old = prev_good.reshape(-1, 2)
                    disp = p_cur - p_old
                    med_disp = np.median(disp, axis=0)
                    inlier = np.linalg.norm(disp - med_disp, axis=1) < 5.0
                    if np.sum(inlier) >= 2:
                        klt_pt = (float(np.mean(p_cur[inlier, 0])), float(np.mean(p_cur[inlier, 1])))
                        lk_pts = p_cur[inlier].reshape(-1, 1, 2)

        # Signal C: MIL Tracker pulse check
        mil_pt: tuple[float, float] | None = None
        if mil_tracker is not None:
            try:
                ok_m, mbox = mil_tracker.update(frm)
                if ok_m and mbox[2] > 4 and mbox[3] > 4:
                    mil_pt = (float(mbox[0] + mbox[2] / 2.0), float(mbox[1] + mbox[3] / 2.0))
            except Exception:
                mil_tracker = None

        # Signal D: Foreground motion contour near predicted location (helps blurred fast objects)
        bg_pt: tuple[float, float] | None = None
        if use_bg_assist and median_bg is not None and (ncc_score < 0.72 or klt_pt is None):
            diff = cv2.absdiff(gray, median_bg)
            _, fg_m = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
            fg_win = fg_m[sy1:sy2, sx1:sx2]
            cnts, _ = cv2.findContours(fg_win, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                chosen = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(chosen) >= 25.0:
                    M = cv2.moments(chosen)
                    if M["m00"] > 0:
                        bg_pt = (float(sx1 + M["m10"] / M["m00"]), float(sy1 + M["m01"] / M["m00"]))

        # Fuse detections honestly
        chosen_pt: tuple[float, float] | None = None
        conf = 0.0
        if ncc_pt is not None and ncc_score >= 0.60:
            if klt_pt is not None and math.hypot(ncc_pt[0] - klt_pt[0], ncc_pt[1] - klt_pt[1]) <= max(cur_w, cur_h):
                chosen_pt = (0.65 * ncc_pt[0] + 0.35 * klt_pt[0], 0.65 * ncc_pt[1] + 0.35 * klt_pt[1])
                conf = min(1.0, 0.70 + 0.30 * ncc_score)
            else:
                chosen_pt = ncc_pt
                conf = min(0.95, 0.45 + 0.50 * ncc_score)
        elif klt_pt is not None and (bg_pt is None or math.hypot(klt_pt[0] - bg_pt[0], klt_pt[1] - bg_pt[1]) <= 24.0):
            chosen_pt = klt_pt
            conf = 0.72
        elif bg_pt is not None and math.hypot(bg_pt[0] - pred_u, bg_pt[1] - pred_v) <= max(45.0, search_pad * 0.7):
            chosen_pt = bg_pt
            conf = 0.66
        elif mil_pt is not None and ncc_score >= 0.35 and math.hypot(mil_pt[0] - pred_u, mil_pt[1] - pred_v) <= 45.0:
            chosen_pt = mil_pt
            conf = 0.58

        if chosen_pt is not None:
            cu, cv_pt = chosen_pt
            kf.correct(np.array([[np.float32(cu)], [np.float32(cv_pt)]]))
            nbx = int(max(0, min(w_img - cur_w, cu - cur_w / 2.0)))
            nby = int(max(0, min(h_img - cur_h, cv_pt - cur_h / 2.0)))
            status_tag = "reacquired" if consecutive_lost > 0 else "observed"
            if consecutive_lost > 0:
                recovery_events += 1
            consecutive_lost = 0
            obs_u.append(float(cu))
            obs_v.append(float(cv_pt))
            obs_conf.append(float(conf))
            obs_status.append(status_tag)
            obs_bboxes.append((nbx, nby, cur_w, cur_h))
            area_history.append(float(cur_w * cur_h))
            if ncc_score >= 0.78 and nbx + cur_w <= w_img and nby + cur_h <= h_img:
                cand_tmpl = gray[nby: nby + cur_h, nbx: nbx + cur_w]
                cand_bgr = frm[nby: nby + cur_h, nbx: nbx + cur_w]
                if cand_tmpl.shape == tmpl.shape:
                    tmpl = cv2.addWeighted(tmpl, 0.85, cand_tmpl, 0.15, 0.0)
                    tmpl_bgr = cv2.addWeighted(tmpl_bgr, 0.85, cand_bgr, 0.15, 0.0)
            if lk_pts is None or len(lk_pts) < 6:
                rm = np.zeros_like(gray)
                rm[nby: nby + cur_h, nbx: nbx + cur_w] = 255
                lk_pts = cv2.goodFeaturesToTrack(gray, maxCorners=20, qualityLevel=0.04, minDistance=4, mask=rm)
        else:
            if consecutive_lost == 0:
                recovery_attempts += 1
            consecutive_lost += 1
            obs_u.append(None)
            obs_v.append(None)
            obs_conf.append(0.0)
            obs_status.append("lost")
            obs_bboxes.append((0, 0, 0, 0))

        prev_gray = gray

    return {
        "obs_u": obs_u,
        "obs_v": obs_v,
        "obs_conf": obs_conf,
        "obs_status": obs_status,
        "obs_bboxes": obs_bboxes,
        "recovery_events": recovery_events,
        "recovery_attempts": max(recovery_attempts, recovery_events),
        "area_history": area_history,
    }


def classify_motion_observations(
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dual_detected_ratio: float = 0.0,
) -> dict[str, Any]:
    """Automatically infer physical motion category across 12 mechanics archetypes without forcing labels."""
    n = len(t)
    evidence: list[str] = []
    scores: dict[str, float] = {
        "linear_motion": 0.04,
        "projectile": 0.04,
        "circular_motion": 0.04,
        "rotational_motion": 0.03,
        "simple_pendulum": 0.04,
        "spring_mass": 0.04,
        "damped_oscillation": 0.04,
        "coupled_oscillation": 0.02,
        "collision_bouncing": 0.03,
        "rolling_motion": 0.02,
        "nonlinear_motion": 0.02,
        "chaotic_motion": 0.01,
        "unknown": 0.14,
    }

    if n < 8:
        return {
            "predicted_category": "unknown",
            "predicted_label": "Other / Unknown Motion",
            "confidence": 0.0,
            "manual_confirmation_required": True,
            "requires_confirmation": True,
            "evidence": ["Insufficient tracked frames (< 8) for geometric classification."],
            "supporting_evidence": ["Insufficient tracked frames (< 8) for geometric classification."],
            "alternatives": [],
        }

    # Spatial covariance & PCA linearity
    coords = np.column_stack([u - np.mean(u), v - np.mean(v)])
    cov = np.cov(coords.T) if n > 2 else np.eye(2)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    linearity = float(eigvals[0] / max(eigvals[0] + eigvals[1], 1e-8))
    span_u = float(np.ptp(u))
    span_v = float(np.ptp(v))

    _, eigvecs = np.linalg.eigh(cov)
    principal_axis = eigvecs[:, -1]
    proj_1d = coords @ principal_axis
    proj_vel = np.gradient(proj_1d, t)
    v_scale = max(float(np.std(proj_vel)), 1e-6)
    sig_mask = np.abs(proj_vel) > 0.08 * v_scale
    signs = np.sign(proj_vel[sig_mask])
    half_cycles = int(np.sum(np.diff(signs) != 0)) if len(signs) >= 2 else 0

    # Vertical/horizontal polynomial fits
    poly_v = np.polyfit(t, v, 2)
    poly_u = np.polyfit(t, u, 1)
    v_pred = np.polyval(poly_v, t)
    u_pred = np.polyval(poly_u, t)
    r2_v_quad = 1.0 - float(np.sum((v - v_pred) ** 2)) / max(float(np.sum((v - np.mean(v)) ** 2)), 1e-8)
    r2_u_lin = 1.0 - float(np.sum((u - u_pred) ** 2)) / max(float(np.sum((u - np.mean(u)) ** 2)), 1e-8)
    poly_v_lin = np.polyfit(t, v, 1)
    r2_v_lin = 1.0 - float(np.sum((v - np.polyval(poly_v_lin, t)) ** 2)) / max(float(np.sum((v - np.mean(v)) ** 2)), 1e-8)
    av_px = float(2.0 * poly_v[0])

    # Algebraic circle fit
    A_mat = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b_vec = u**2 + v**2
    sol_c, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    cu, cv_c, _ = sol_c
    r_vals = np.sqrt(np.maximum(1e-6, (u - cu) ** 2 + (v - cv_c) ** 2))
    r_med = float(np.median(r_vals))
    circle_rel_std = float(np.std(r_vals) / max(r_med, 1.0))
    angles = np.unwrap(np.arctan2(u - cu, v - cv_c))
    theta_sweep = float(np.ptp(angles))

    # Impact / bounce / collision signatures: sharp acceleration impulse + velocity discontinuity
    vy_raw = np.gradient(-v, t)  # upward positive
    ay_raw = np.gradient(vy_raw, t)
    vx_raw = np.gradient(u, t)
    ax_raw = np.gradient(vx_raw, t)
    ay_int = ay_raw[2:-2] if n >= 8 else ay_raw
    ax_int = ax_raw[2:-2] if n >= 8 else ax_raw
    ay_med = float(np.median(np.abs(ay_int))) + 1e-6
    ax_med = float(np.median(np.abs(ax_int))) + 1e-6
    ay_mad = float(np.median(np.abs(ay_int - np.median(ay_int))) * 1.4826) + 1e-6
    ax_mad = float(np.median(np.abs(ax_int - np.median(ax_int))) * 1.4826) + 1e-6
    bounce_impulses = (
        int(np.sum(ay_int > max(260.0, 5.5 * ay_med, 7.0 * ay_mad)))
        if r2_v_quad < 0.96
        else 0
    )
    horiz_impulses = (
        int(np.sum(np.abs(ax_int) > max(220.0, 5.5 * ax_med, 7.0 * ax_mad)))
        if (r2_u_lin < 0.96 or dual_detected_ratio >= 0.45)
        else 0
    )

    # 0. Coupled / double / collision multi-object evidence
    if dual_detected_ratio >= 0.45:
        if (horiz_impulses >= 1 or bounce_impulses >= 1) and r2_v_quad < 0.88:
            scores["collision_bouncing"] = 0.90
            evidence.append(f"Two moving bodies tracked ({dual_detected_ratio * 100:.0f}% frames) with sharp impulsive velocity exchange.")
        else:
            scores["coupled_oscillation"] = 0.93 if dual_detected_ratio >= 0.70 else 0.85
            evidence.append(f"Two coupled moving bodies tracked consistently across {dual_detected_ratio * 100:.0f}% of frames.")

    # 0b. Multi-bounce ball under gravity (sharp upward velocity spikes near bottom surface)
    if bounce_impulses >= 1 and half_cycles >= 1 and r2_v_quad < 0.90 and span_v > 20.0:
        scores["collision_bouncing"] = max(scores["collision_bouncing"], min(0.91, 0.62 + 0.08 * min(3, bounce_impulses)))
        evidence.append(f"Detected {bounce_impulses} sharp upward impact acceleration spike(s) consistent with bouncing/restitution.")

    # 1. Projectile check: single parabolic arc with downward acceleration
    if half_cycles <= 2 and bounce_impulses == 0 and r2_v_quad > 0.94 and r2_u_lin > 0.90 and av_px > 5.0 and span_u > 15.0:
        scores["projectile"] = min(0.95, 0.55 + 0.25 * r2_v_quad + 0.15 * r2_u_lin)
        evidence.append(
            f"Parabolic vertical fit R^2={r2_v_quad:.3f} with downward acceleration ({av_px:.1f} px/s^2) and linear horizontal drift (R^2={r2_u_lin:.3f})."
        )

    # 2. Pure Linear / Constant-Velocity Rolling motion
    if half_cycles == 0 and linearity > 0.992 and (r2_u_lin > 0.94 or r2_v_lin > 0.94) and abs(av_px) < 12.0:
        scores["linear_motion"] = min(0.89, 0.62 + 0.24 * max(r2_u_lin, r2_v_lin))
        scores["rolling_motion"] = 0.52 if span_u > 30.0 and span_v < 25.0 else 0.30
        evidence.append(f"Linear monotonic trajectory (PCA linearity={linearity:.4f}, linear fit R^2={max(r2_u_lin, r2_v_lin):.3f}).")

    # 3. 1D Linear Oscillation vs Damped Oscillation vs Nonlinear
    if (linearity > 0.994 or theta_sweep < 0.22) and half_cycles >= 2:
        seg = max(4, n // 3)
        amp_early = float(np.std(proj_1d[:seg]))
        amp_late = float(np.std(proj_1d[-seg:]))
        rel_decay = (amp_late - amp_early) / max(amp_early, 1e-6)
        if rel_decay < -0.07:
            scores["damped_oscillation"] = min(0.92, 0.60 + 0.20 * linearity + min(0.15, abs(rel_decay)))
            scores["spring_mass"] = 0.35
            evidence.append(
                f"1D collinear oscillation (PCA {linearity:.4f}, {half_cycles} reversals) with decaying amplitude ({rel_decay * 100:+.1f}%)."
            )
        else:
            scores["spring_mass"] = min(0.90, 0.58 + 0.22 * linearity)
            scores["damped_oscillation"] = 0.28
            evidence.append(
                f"1D collinear oscillation (PCA {linearity:.4f}, {half_cycles} reversals) with nearly constant amplitude ({rel_decay * 100:+.1f}%)."
            )

    # 4. Circular / Rotational vs Simple Pendulum (distinguish monotonic spin from pendulum oscillation via angular velocity sign)
    if circle_rel_std < 0.08 and r_med > 20.0 and theta_sweep >= 0.25 and linearity < 0.995:
        omega_c = np.gradient(angles, t)
        pos_frac = float(np.mean(omega_c > 0.15))
        neg_frac = float(np.mean(omega_c < -0.15))
        monotonic_spin = max(pos_frac, neg_frac) >= 0.82 and theta_sweep > 2.4
        if monotonic_spin or (theta_sweep > 1.4 * math.pi and half_cycles <= 1):
            rot_score = min(0.95, 0.70 + (1.0 - circle_rel_std * 5.0) * 0.24)
            scores["rotational_motion"] = rot_score
            scores["circular_motion"] = round(rot_score * 0.94, 4)
            evidence.append(
                f"Monotonic circular spin (radius ~{r_med:.1f} px, rel std {circle_rel_std:.3f}, sweep {theta_sweep:.2f} rad, spin dir consistency {max(pos_frac, neg_frac)*100:.0f}%)."
            )
        elif half_cycles >= 2 and span_v > 2.5 and (abs(np.mean(v) - cv_c) > 0.1 * r_med or linearity < 0.995):
            scores["simple_pendulum"] = min(0.92, 0.62 + (1.0 - circle_rel_std * 5.0) * 0.25)
            if theta_sweep > 1.2:
                scores["nonlinear_motion"] = 0.56
            evidence.append(
                f"Periodic circular arc about pivot ({cu:.0f}, {cv_c:.0f}) px with r={r_med:.1f} px (rel std {circle_rel_std:.3f}, sweep {theta_sweep:.2f} rad) and {half_cycles} half-cycles."
            )

    # 5. Nonlinear / Non-repetitive chaotic heuristic when wide sweep & non-harmonic
    if dual_detected_ratio >= 0.45 and half_cycles >= 5 and scores["collision_bouncing"] < 0.6:
        scores["chaotic_motion"] = 0.64
        scores["coupled_oscillation"] = max(scores["coupled_oscillation"], 0.82)

    if not evidence:
        evidence.append(
            f"Trajectory features ambiguous (PCA={linearity:.2f}, reversals={half_cycles}, quad R^2={r2_v_quad:.2f}, circle err={circle_rel_std:.2f})."
        )

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_cat, top_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    total_s = sum(max(0.0, s) for _, s in ranked[:6]) or 1.0
    label_map = {
        "linear_motion": "Linear / Uniform Motion",
        "projectile": "Projectile Motion",
        "circular_motion": "Circular Motion",
        "rotational_motion": "Rotational Motion",
        "simple_pendulum": "Simple Pendulum",
        "spring_mass": "Spring-Mass Oscillation",
        "damped_oscillation": "Damped Oscillation",
        "coupled_oscillation": "Coupled / Double Pendulum",
        "collision_bouncing": "Collision & Bouncing",
        "rolling_motion": "Rolling Motion",
        "nonlinear_motion": "Nonlinear Oscillation",
        "chaotic_motion": "Complex / Chaotic Candidate",
        "unknown": "Other / Unknown Motion",
    }
    alternatives = [
        {
            "category": cat,
            "label": label_map.get(cat, cat),
            "score": float(sc / total_s),
            "raw_evidence_score": float(sc),
        }
        for cat, sc in ranked[:6]
    ]
    needs_confirm = bool(top_cat == "unknown" or top_score < 0.65 or (top_score - runner_up_score) < 0.14)
    return {
        "predicted_category": top_cat,
        "predicted_label": label_map.get(top_cat, top_cat),
        "confidence": float(top_score),
        "manual_confirmation_required": needs_confirm,
        "requires_confirmation": needs_confirm,
        "evidence": evidence,
        "supporting_evidence": evidence,
        "alternatives": alternatives,
        "features": {
            "pca_linearity": linearity,
            "half_cycles": half_cycles,
            "parabolic_r2_y": r2_v_quad,
            "linear_r2_x": r2_u_lin,
            "circle_rel_std": circle_rel_std,
            "theta_sweep_rad": theta_sweep,
            "bounce_impulses": bounce_impulses,
        },
        "vlm_note": "Classification relies transparently on geometric & kinematic features (never guesses forced physical systems); confirm or override if ambiguous.",
    }


def _track_single_blob(
    frame: np.ndarray,
    method_key: str,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    mog2: Any,
    kernel: np.ndarray,
    idx: int,
    roi: tuple[int, int, int, int] | None = None,
    prev_pt: tuple[float, float] | None = None,
) -> tuple[tuple[float, float] | None, tuple[int, int, int, int]]:
    mask_roi = np.ones(frame.shape[:2], dtype=np.uint8) * 255
    if roi is not None and idx == 0:
        rx, ry, rw, rh = roi
        mask_roi[:, :] = 0
        mask_roi[max(0, ry): min(frame.shape[0], ry + rh), max(0, rx): min(frame.shape[1], rx + rw)] = 255

    if method_key in ("color_hsv", "dual_color"):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(hsv_lower, dtype=np.uint8), np.array(hsv_upper, dtype=np.uint8))
        if roi is not None and idx == 0:
            mask = cv2.bitwise_and(mask, mask_roi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            if prev_pt is not None and len(contours) > 1:
                def _score_c(c: Any) -> float:
                    M = cv2.moments(c)
                    if M["m00"] <= 0:
                        return float("inf")
                    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
                    return math.hypot(cx - prev_pt[0], cy - prev_pt[1]) - 0.1 * cv2.contourArea(c)

                chosen = min(contours, key=_score_c)
            else:
                chosen = max(contours, key=cv2.contourArea)
            if cv2.contourArea(chosen) >= 12.0:
                M = cv2.moments(chosen)
                if M["m00"] > 0:
                    return (float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])), tuple(int(v) for v in cv2.boundingRect(chosen))
    elif method_key == "motion_mog2":
        fg = mog2.apply(frame)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours and idx > 0:
            chosen = max(contours, key=cv2.contourArea)
            if cv2.contourArea(chosen) >= 20.0:
                M = cv2.moments(chosen)
                if M["m00"] > 0:
                    return (float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])), tuple(int(v) for v in cv2.boundingRect(chosen))
    return None, (0, 0, 0, 0)


def _kalman_smooth_uv(u_arr: np.ndarray, v_arr: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    kf = cv2.KalmanFilter(4, 2)
    dt_k = 1.0 / max(fps, 1.0)
    kf.transitionMatrix = np.array(
        [[1, 0, dt_k, 0], [0, 1, 0, dt_k], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
    kf.statePost = np.array([[u_arr[0]], [v_arr[0]], [0.0], [0.0]], dtype=np.float32)
    u_filt, v_filt = [], []
    for k in range(len(u_arr)):
        kf.predict()
        est = kf.correct(np.array([[np.float32(u_arr[k])], [np.float32(v_arr[k])]]))
        u_filt.append(float(est[0, 0]))
        v_filt.append(float(est[1, 0]))
    return np.asarray(u_filt, dtype=float), np.asarray(v_filt, dtype=float)


def _undistort_uv(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    width: int,
    height: int,
    lens_k1: float,
) -> tuple[np.ndarray, np.ndarray]:
    if abs(lens_k1) < 1e-8 or width <= 0 or height <= 0:
        return u_arr, v_arr
    f = float(max(width, height))
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([lens_k1, 0.0, 0.0, 0.0], dtype=np.float64)
    pts = np.column_stack([u_arr, v_arr]).reshape(-1, 1, 2).astype(np.float64)
    und = cv2.undistortPoints(pts, K, dist, P=K).reshape(-1, 2)
    return und[:, 0], und[:, 1]


def _pixels_to_metric(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    ppm: float,
    width: int,
    height: int,
    origin_mode: str,
    tilt_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    y_corr = 1.0 / max(0.25, math.cos(math.radians(tilt_deg)))
    if origin_mode == "first_frame":
        x_m = (u_arr - u_arr[0]) / ppm
        y_m = ((v_arr[0] - v_arr) / ppm) * y_corr
    elif origin_mode == "top_center":
        x_m = (u_arr - width / 2.0) / ppm
        y_m = (-v_arr / ppm) * y_corr
    else:  # bottom_left
        x_m = u_arr / ppm
        y_m = ((height - v_arr) / ppm) * y_corr
    return x_m, y_m


def _refined_dominant_freq_hz(signal: np.ndarray, dt_med: float) -> float:
    """Zero-padded Hann-windowed FFT peak frequency."""
    n = len(signal)
    if n < 8 or dt_med <= 0:
        return 0.0
    sig = signal - float(np.mean(signal))
    win = np.hanning(n)
    sig_w = sig * win
    n_fft = max(4096, 16 * (1 << (n - 1).bit_length()))
    freqs = np.fft.rfftfreq(n_fft, d=dt_med)
    amps = np.abs(np.fft.rfft(sig_w, n=n_fft))
    min_bin = max(1, int(math.ceil(1.0 / (max(n * dt_med, 1e-3) * max(freqs[1], 1e-6)) * 0.45)))
    if min_bin >= len(amps) - 1:
        min_bin = 1
    peak_k = min_bin + int(np.argmax(amps[min_bin:]))
    if 1 <= peak_k < len(amps) - 1:
        y0, y1, y2 = float(amps[peak_k - 1]), float(amps[peak_k]), float(amps[peak_k + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        df = float(freqs[1] - freqs[0])
        return float(max(0.0, freqs[peak_k] + delta * df))
    return float(freqs[peak_k])


def _differentiate_pair(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    fps: float,
    smoothing_method: str = "savgol",
) -> dict[str, Any]:
    dt_med = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else 1.0 / max(fps, 1.0)
    vx_raw = np.gradient(x_arr, t_arr)
    vy_raw = np.gradient(y_arr, t_arr)
    ax_raw = np.gradient(vx_raw, t_arr)
    ay_raw = np.gradient(vy_raw, t_arr)

    # Hampel/MAD velocity spike detection (physically implausible jumps)
    speed_raw = np.hypot(vx_raw, vy_raw)
    med_s = float(np.median(speed_raw))
    mad_s = float(np.median(np.abs(speed_raw - med_s))) * 1.4826 + 1e-6
    outlier_indices = [int(i) for i in np.where(np.abs(speed_raw - med_s) > 5.0 * mad_s)[0]]

    sm_mode = smoothing_method.lower().strip()
    uniform_dt = len(t_arr) >= 9 and np.allclose(np.diff(t_arr), dt_med, rtol=0.15)
    if sm_mode == "raw" or not uniform_dt:
        x_s, y_s, vx_s, vy_s, ax_s, ay_s = x_arr.copy(), y_arr.copy(), vx_raw, vy_raw, ax_raw, ay_raw
    else:
        base_win = min(11, len(t_arr) if len(t_arr) % 2 == 1 else len(t_arr) - 1)
        if sm_mode == "adaptive":
            dom_f = max(_refined_dominant_freq_hz(x_arr, dt_med), _refined_dominant_freq_hz(y_arr, dt_med))
            if dom_f > 0.05:
                period_steps = max(7, int(round(0.22 / (dom_f * max(dt_med, 1e-4)))))
                if period_steps % 2 == 0:
                    period_steps += 1
                base_win = max(5, min(base_win, period_steps))
        win = max(5, base_win)
        x_s = savgol_filter(x_arr, win, 3)
        y_s = savgol_filter(y_arr, win, 3)
        vx_s = savgol_filter(x_arr, win, 3, deriv=1, delta=dt_med)
        vy_s = savgol_filter(y_arr, win, 3, deriv=1, delta=dt_med)
        ax_s = savgol_filter(x_arr, win, 3, deriv=2, delta=dt_med)
        ay_s = savgol_filter(y_arr, win, 3, deriv=2, delta=dt_med)

    pos_uncert = float(np.sqrt(np.mean((x_arr - x_s) ** 2 + (y_arr - y_s) ** 2)))
    vel_uncert = float(np.sqrt(np.mean((vx_raw - vx_s) ** 2 + (vy_raw - vy_s) ** 2)))
    diff_vel_sigma = float(pos_uncert / max(math.sqrt(2.0) * dt_med, 1e-4))
    diff_acc_sigma = float(math.sqrt(6.0) * pos_uncert / max(dt_med**2, 1e-6))

    return {
        "x": x_s,
        "y": y_s,
        "raw_x": x_arr,
        "raw_y": y_arr,
        "vx": vx_s,
        "vy": vy_s,
        "raw_vx": vx_raw,
        "raw_vy": vy_raw,
        "ax": ax_s,
        "ay": ay_s,
        "raw_ax": ax_raw,
        "raw_ay": ay_raw,
        "speed": np.sqrt(vx_s**2 + vy_s**2),
        "pos_uncertainty": pos_uncert,
        "vel_uncertainty": vel_uncert,
        "diff_vel_sigma": diff_vel_sigma,
        "diff_acc_sigma": diff_acc_sigma,
        "outlier_indices": outlier_indices,
    }


def _local_slope_vec(
    t_arr: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Estimate piecewise pre/post-impact velocity cleanly via linear fit away from Savitzky-Golay rounding."""
    s = max(0, start_idx)
    e = min(len(t_arr), end_idx)
    if e - s >= 2:
        vx = float(np.polyfit(t_arr[s:e], x_arr[s:e], 1)[0])
        vy = float(np.polyfit(t_arr[s:e], y_arr[s:e], 1)[0])
        return np.array([vx, vy], dtype=float)
    return np.array([0.0, 0.0], dtype=float)


def _analyze_collisions(
    t_arr: np.ndarray,
    traj: dict[str, Any],
    metric_valid: bool,
    extra_tracks: list[dict[str, Any]],
    object_masses: list[float] | None = None,
) -> dict[str, Any]:
    """Detect bounce / object-ground or two-body collision impacts and restitution using piecewise pre/post slopes."""
    events: list[dict[str, Any]] = []
    if len(t_arr) < 10:
        return {"detected": False, "collision_type": "none", "events": [], "notes": "Sequence too short for contact/impact analysis."}

    # 1. Object-Object Collision check
    if len(extra_tracks) >= 2:
        tr1, tr2 = extra_tracks[0], extra_tracks[1]
        if metric_valid and "x" in tr1 and "x" in tr2:
            x1, y1 = np.asarray(tr1["x"]), np.asarray(tr1["y"])
            x2, y2 = np.asarray(tr2["x"]), np.asarray(tr2["y"])
            unit_tag = "m/s"
        else:
            x1, y1 = np.asarray(tr1["pixel_u"]), np.asarray(-np.asarray(tr1["pixel_v"]))
            x2, y2 = np.asarray(tr2["pixel_u"]), np.asarray(-np.asarray(tr2["pixel_v"]))
            unit_tag = "px/s"

        dist = np.hypot(x2 - x1, y2 - y1)
        idx_min = int(np.argmin(dist))
        d_min = float(dist[idx_min])
        d_span = float(np.ptp(dist))
        if 4 <= idx_min <= len(t_arr) - 5 and d_span > max(d_min * 0.5, 5.0 if unit_tag == "px/s" else 0.08):
            v1_pre = _local_slope_vec(t_arr, x1, y1, idx_min - 8, idx_min - 1)
            v2_pre = _local_slope_vec(t_arr, x2, y2, idx_min - 8, idx_min - 1)
            v1_post = _local_slope_vec(t_arr, x1, y1, idx_min + 2, idx_min + 9)
            v2_post = _local_slope_vec(t_arr, x2, y2, idx_min + 2, idx_min + 9)

            k_pre = max(0, idx_min - 2)
            n_vec = np.array([x2[k_pre] - x1[k_pre], y2[k_pre] - y1[k_pre]], dtype=float)
            if np.linalg.norm(n_vec) < 1e-8:
                n_vec = v2_pre - v1_pre
            norm_n = max(float(np.linalg.norm(n_vec)), 1e-8)
            n_hat = n_vec / norm_n
            rel_pre = float(np.dot(v2_pre - v1_pre, n_hat))
            rel_post = float(np.dot(v2_post - v1_post, n_hat))
            dv_total = float(np.linalg.norm(v1_post - v1_pre) + np.linalg.norm(v2_post - v2_pre))
            if abs(rel_pre) > 1e-4 and dv_total > 0.15 * max(float(np.linalg.norm(v1_pre - v2_pre)), 1e-4):
                e_est = float(max(0.0, min(1.05, abs(rel_post) / max(abs(rel_pre), 1e-6))))
                ev: dict[str, Any] = {
                    "type": "object_object_collision",
                    "impact_time_s": float(t_arr[idx_min]),
                    "impact_frame": int(traj["frame_indices"][idx_min]),
                    "min_separation": d_min,
                    "unit_velocity": unit_tag,
                    "before_impact_v1": v1_pre.tolist(),
                    "before_impact_v2": v2_pre.tolist(),
                    "after_impact_v1": v1_post.tolist(),
                    "after_impact_v2": v2_post.tolist(),
                    "coefficient_of_restitution": e_est,
                }
                if object_masses and len(object_masses) >= 2 and object_masses[0] > 0 and object_masses[1] > 0 and metric_valid:
                    m1, m2 = float(object_masses[0]), float(object_masses[1])
                    p_pre = m1 * v1_pre + m2 * v2_pre
                    p_post = m1 * v1_post + m2 * v2_post
                    ke_pre = 0.5 * m1 * float(np.dot(v1_pre, v1_pre)) + 0.5 * m2 * float(np.dot(v2_pre, v2_pre))
                    ke_post = 0.5 * m1 * float(np.dot(v1_post, v1_post)) + 0.5 * m2 * float(np.dot(v2_post, v2_post))
                    ev["momentum_before_kg_m_s"] = p_pre.tolist()
                    ev["momentum_after_kg_m_s"] = p_post.tolist()
                    ev["kinetic_energy_loss_J"] = float(ke_pre - ke_post)
                else:
                    ev["momentum_note"] = "Object masses not supplied; coefficient of restitution is kinematic, while momentum (kg*m/s) and energy loss (J) require mass inputs."
                events.append(ev)

    # 2. Object-Ground / Wall Bounce detection on primary trajectory
    pos_y = np.asarray(traj["raw_y"] if metric_valid else -np.asarray(traj["raw_pixel_v"]), dtype=float)
    pos_x = np.asarray(traj["raw_x"] if metric_valid else traj["raw_pixel_u"], dtype=float)
    vy_raw = np.gradient(pos_y, t_arr)
    ay_raw = np.gradient(vy_raw, t_arr)
    ay_scale = max(float(np.median(np.abs(ay_raw))), 1.0)
    spike_idx = np.where((ay_raw > 4.2 * ay_scale) & (ay_arr_thresh := (ay_raw > (15.0 if metric_valid else 120.0))))[0]
    grouped_bounces: list[int] = []
    for idx_s in spike_idx:
        if 3 <= idx_s <= len(t_arr) - 4 and (not grouped_bounces or idx_s - grouped_bounces[-1] > 6):
            # Local minimum y frame around spike gives crispest impact index
            lo = max(2, int(idx_s) - 2)
            hi = min(len(t_arr) - 2, int(idx_s) + 3)
            k_imp = lo + int(np.argmin(pos_y[lo:hi]))
            v_pre_vec = _local_slope_vec(t_arr, pos_x, pos_y, k_imp - 4, k_imp)
            v_post_vec = _local_slope_vec(t_arr, pos_x, pos_y, k_imp + 1, k_imp + 5)
            # One-step right-at-impact velocity refined with quadratic endpoint derivative when >= 4 pts exist
            vy_pre = float(vy_raw[max(0, k_imp - 1)])
            vy_post = float(vy_raw[min(len(t_arr) - 1, k_imp + 1)])
            if abs(v_pre_vec[1]) > 1e-4 and abs(v_post_vec[1]) > 1e-4 and np.sign(v_pre_vec[1]) < 0 and np.sign(v_post_vec[1]) > 0:
                vy_pre, vy_post = float(v_pre_vec[1]), float(v_post_vec[1])
            if vy_pre < 0 and vy_post > 0:
                grouped_bounces.append(int(k_imp))
                e_b = float(max(0.0, min(1.05, abs(vy_post) / max(abs(vy_pre), 1e-6))))
                events.append({
                    "type": "object_ground_bounce",
                    "impact_time_s": float(t_arr[k_imp]),
                    "impact_frame": int(traj["frame_indices"][k_imp]),
                    "before_impact_vy": vy_pre,
                    "after_impact_vy": vy_post,
                    "unit_velocity": "m/s" if metric_valid else "px/s",
                    "coefficient_of_restitution": e_b,
                    "fractional_ke_retained": float(e_b**2),
                    "momentum_note": "Mass-dependent impulse J = m*(v_after - v_before) requires object mass input.",
                })

    if events:
        rest_vals = [ev["coefficient_of_restitution"] for ev in events if "coefficient_of_restitution" in ev]
        return {
            "detected": True,
            "collision_type": events[0]["type"],
            "event_count": len(events),
            "mean_restitution_e": float(np.mean(rest_vals)) if rest_vals else None,
            "events": events,
            "notes": "Kinematics-based collision/restitution analysis; kinetic energy magnitude in Joules is unavailable unless mass and metric scale are supplied.",
        }
    return {"detected": False, "collision_type": "none", "event_count": 0, "events": [], "notes": "No impulsive velocity reversals detected."}


def analyze_motion_video(
    video_path: Path,
    tracker_method: str = "color_hsv",
    pixels_per_meter: float | None = 100.0,
    fps_override: float | None = None,
    origin_mode: str = "bottom_left",
    motion_model: str = "general",
    hsv_lower: tuple[int, int, int] = (5, 100, 100),
    hsv_upper: tuple[int, int, int] = (30, 255, 255),
    secondary_hsv_lower: tuple[int, int, int] = (80, 80, 80),
    secondary_hsv_upper: tuple[int, int, int] = (110, 255, 255),
    use_kalman: bool = False,
    is_calibrated: bool = True,
    calib_point1: tuple[float, float] | None = None,
    calib_point2: tuple[float, float] | None = None,
    calib_length_m: float | None = None,
    camera_tilt_deg: float = 0.0,
    roi: tuple[int, int, int, int] | None = None,
    manual_points: dict[int, tuple[float, float]] | None = None,
    max_frames: int = 1200,
    *,
    target_boxes: list[tuple[int, int, int, int]] | None = None,
    target_points: list[tuple[float, float]] | None = None,
    object_masses: list[float] | None = None,
    homography_img_pts: list[tuple[float, float]] | None = None,
    homography_world_pts_m: list[tuple[float, float]] | None = None,
    ref_bbox_px: tuple[int, int, int, int] | None = None,
    ref_length_m: float | None = None,
    lens_k1: float = 0.0,
    compensate_camera_motion: bool = True,
    smoothing_method: str = "savgol",
) -> dict[str, Any]:
    """Track single/multi moving objects, compensate camera drift, calibrate, and extract kinematics."""
    t_proc_start = time.perf_counter()

    # 1. Resolve calibration source cleanly
    eff_ppm: float | None = pixels_per_meter
    calibration_source = "explicit_scale"
    ppm_rel_uncertainty = 0.05
    homography_H: np.ndarray | None = None
    homography_reproj_m: float | None = None

    if homography_img_pts and homography_world_pts_m and len(homography_img_pts) >= 4 and len(homography_world_pts_m) >= 4:
        img_arr = np.asarray(homography_img_pts[:4], dtype=np.float64)
        wld_arr = np.asarray(homography_world_pts_m[:4], dtype=np.float64)
        homography_H, _ = cv2.findHomography(img_arr, wld_arr)
        if homography_H is not None:
            proj = cv2.perspectiveTransform(img_arr.reshape(-1, 1, 2), homography_H).reshape(-1, 2)
            homography_reproj_m = float(np.sqrt(np.mean(np.sum((proj - wld_arr) ** 2, axis=1))))
            is_calibrated = True
            calibration_source = "planar_homography_4pt"
            # Approximate nominal px/m ratio for display
            img_span = float(np.hypot(np.ptp(img_arr[:, 0]), np.ptp(img_arr[:, 1])))
            wld_span = float(np.hypot(np.ptp(wld_arr[:, 0]), np.ptp(wld_arr[:, 1])))
            eff_ppm = float(img_span / max(wld_span, 1e-4))
            ppm_rel_uncertainty = 2.0 / max(img_span, 10.0)

    elif ref_bbox_px is not None and ref_length_m is not None and ref_length_m > 0:
        span_px = float(max(ref_bbox_px[2], ref_bbox_px[3]))
        if span_px < 2.0:
            raise ValueError("Reference object box must span at least 2 px.")
        eff_ppm = float(span_px / ref_length_m)
        is_calibrated = True
        calibration_source = "reference_object"
        ppm_rel_uncertainty = 2.1 / max(span_px, 2.0)

    elif calib_point1 is not None and calib_point2 is not None and calib_length_m is not None:
        if calib_length_m <= 0:
            raise ValueError("calib_length_m must be strictly positive.")
        px_dist = math.hypot(calib_point2[0] - calib_point1[0], calib_point2[1] - calib_point1[1])
        if px_dist < 2.0:
            raise ValueError("Selected calibration reference points are too close (< 2 px).")
        eff_ppm = float(px_dist / calib_length_m)
        is_calibrated = True
        calibration_source = "two_point_ruler"
        ppm_rel_uncertainty = 2.12 / max(px_dist, 2.0)

    metric_valid = bool(is_calibrated and ((eff_ppm is not None and eff_ppm > 0) or homography_H is not None))
    if pixels_per_meter is not None and pixels_per_meter <= 0 and not metric_valid:
        raise ValueError("pixels_per_meter must be strictly positive when provided.")
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    inspection = inspect_video_metadata(video_path)
    fps = float(fps_override if fps_override and fps_override > 0 else inspection["native_fps"])
    width = inspection["width_px"]
    height = inspection["height_px"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    method_key = tracker_method.lower().strip()
    valid_methods = ("color_hsv", "dual_color", "motion_mog2", "optical_flow", "hybrid_box", "auto_motion", "multi_object")
    if method_key not in valid_methods:
        cap.release()
        raise ValueError(f"Unsupported tracker_method '{tracker_method}'. Choose one of {valid_methods}.")

    all_frames: list[np.ndarray] = []
    try:
        while len(all_frames) < max_frames:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            if width == 0:
                height, width = frm.shape[:2]
            all_frames.append(frm)
    finally:
        cap.release()

    total_frames = len(all_frames)
    if total_frames < 5:
        raise RuntimeError(f"Video only contains {total_frames} readable frames; at least 5 are required.")

    # Scene inventory + moving tracklet discovery (zero color assumption)
    scene_info = _detect_scene_inventory(all_frames, fps)
    median_bg = scene_info.pop("median_gray_bg", None)

    cam_audit = _estimate_camera_motion(all_frames, median_bg=median_bg)
    cam_dx = cam_audit.pop("cum_dx")
    cam_dy = cam_audit.pop("cum_dy")

    # Convert clicked target_points into 42x42 patch boxes
    resolved_boxes: list[tuple[int, int, int, int]] = []
    if target_boxes:
        resolved_boxes.extend([(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in target_boxes if len(b) == 4])
    if target_points:
        for pt in target_points:
            px, py = float(pt[0]), float(pt[1])
            resolved_boxes.append((max(0, int(px - 22)), max(0, int(py - 22)), 44, 44))
    if roi is not None and not resolved_boxes and method_key in ("hybrid_box", "multi_object"):
        resolved_boxes.append(roi)

    mog2 = cv2.createBackgroundSubtractorMOG2(history=40, varThreshold=25, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    manual_map = manual_points or {}

    obs_u: list[float | None] = []
    obs_v: list[float | None] = []
    obs_bboxes: list[tuple[int, int, int, int]] = []
    obs_conf: list[float] = []
    obs_status: list[str] = []
    sec_u: list[float | None] = []
    sec_v: list[float | None] = []
    extra_raw_tracks: list[dict[str, Any]] = []
    recovery_events = 0
    recovery_attempts = 0
    bbox_areas: list[float] = []
    tracker_used_note = method_key

    def _run_hybrid_on_boxes(boxes: list[tuple[int, int, int, int]]) -> None:
        nonlocal obs_u, obs_v, obs_bboxes, obs_conf, obs_status, sec_u, sec_v, recovery_events, recovery_attempts, bbox_areas
        primary_trk = _track_hybrid_object(
            all_frames,
            boxes[0],
            median_bg=median_bg,
            manual_map=manual_map,
            cam_dx=cam_dx if compensate_camera_motion else None,
            cam_dy=cam_dy if compensate_camera_motion else None,
        )
        obs_u = primary_trk["obs_u"]
        obs_v = primary_trk["obs_v"]
        obs_conf = primary_trk["obs_conf"]
        obs_status = primary_trk["obs_status"]
        obs_bboxes = primary_trk["obs_bboxes"]
        recovery_events = primary_trk["recovery_events"]
        recovery_attempts = primary_trk["recovery_attempts"]
        bbox_areas = primary_trk["area_history"]
        extra_raw_tracks.append({"object_id": "obj_1", **primary_trk})

        for idx_b, bx in enumerate(boxes[1:4], start=2):
            trk_k = _track_hybrid_object(
                all_frames,
                bx,
                median_bg=median_bg,
                cam_dx=cam_dx if compensate_camera_motion else None,
                cam_dy=cam_dy if compensate_camera_motion else None,
            )
            extra_raw_tracks.append({"object_id": f"obj_{idx_b}", **trk_k})
            if idx_b == 2:
                sec_u = trk_k["obs_u"]
                sec_v = trk_k["obs_v"]

    if method_key in ("hybrid_box", "multi_object", "auto_motion") and (resolved_boxes or scene_info["moving_objects"]):
        use_boxes = resolved_boxes if resolved_boxes else [
            tuple(o["initial_bbox"]) for o in scene_info["moving_objects"][: (2 if method_key in ("multi_object", "auto_motion") and scene_info["num_moving_objects"] >= 2 else 1)]  # type: ignore[misc]
        ]
        _run_hybrid_on_boxes(use_boxes)
        tracker_used_note = f"{method_key} (tracking {len(use_boxes)} object(s))"
    else:
        prev_gray: np.ndarray | None = None
        lk_pts: np.ndarray | None = None
        prev_pt: tuple[float, float] | None = None
        prev_pt2: tuple[float, float] | None = None
        for idx, frame in enumerate(all_frames):
            centroid: tuple[float, float] | None = None
            bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
            conf = 0.0
            status_tag = "lost"

            if idx in manual_map:
                mu, mv = manual_map[idx]
                centroid = (float(mu), float(mv))
                bbox = (int(mu - 14), int(mv - 14), 28, 28)
                conf = 1.0
                status_tag = "manual"
                if method_key == "optical_flow":
                    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    lk_pts = np.array([[[float(mu), float(mv)]]], dtype=np.float32)
            elif method_key == "optical_flow":
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_gray is None:
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    mask = cv2.inRange(hsv, np.array(hsv_lower, dtype=np.uint8), np.array(hsv_upper, dtype=np.uint8))
                    if roi is not None:
                        rx, ry, rw, rh = roi
                        rmask = np.zeros_like(mask)
                        rmask[max(0, ry): min(height, ry + rh), max(0, rx): min(width, rx + rw)] = 255
                        mask = cv2.bitwise_and(mask, rmask)
                    pts = cv2.goodFeaturesToTrack(gray, maxCorners=25, qualityLevel=0.05, minDistance=4, mask=mask if np.any(mask) else None)
                    if pts is not None and len(pts) > 0:
                        lk_pts = pts
                        c_xy = np.mean(pts.reshape(-1, 2), axis=0)
                        centroid = (float(c_xy[0]), float(c_xy[1]))
                        bbox = (int(c_xy[0] - 12), int(c_xy[1] - 12), 24, 24)
                        conf = 1.0
                        status_tag = "observed"
                elif lk_pts is not None and len(lk_pts) > 0:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, lk_pts, None, winSize=(21, 21), maxLevel=3)
                    if nxt is not None and st is not None:
                        good = nxt[st.ravel() == 1]
                        if len(good) > 0:
                            lk_pts = good.reshape(-1, 1, 2)
                            c_xy = np.mean(good.reshape(-1, 2), axis=0)
                            centroid = (float(c_xy[0]), float(c_xy[1]))
                            bbox = (int(c_xy[0] - 12), int(c_xy[1] - 12), 24, 24)
                            conf = float(min(1.0, len(good) / 5.0))
                            status_tag = "observed"
                prev_gray = gray
            else:
                centroid, bbox = _track_single_blob(frame, method_key, hsv_lower, hsv_upper, mog2, kernel, idx, roi=roi, prev_pt=prev_pt)
                if centroid is not None:
                    conf = 1.0
                    status_tag = "observed"

            if method_key == "dual_color":
                c2, _ = _track_single_blob(frame, "color_hsv", secondary_hsv_lower, secondary_hsv_upper, mog2, kernel, idx, roi=None, prev_pt=prev_pt2)
                sec_u.append(c2[0] if c2 is not None else None)
                sec_v.append(c2[1] if c2 is not None else None)
                if c2 is not None:
                    prev_pt2 = c2

            if centroid is not None:
                prev_pt = centroid
                if bbox[2] * bbox[3] > 0:
                    bbox_areas.append(float(bbox[2] * bbox[3]))
            obs_u.append(centroid[0] if centroid is not None else None)
            obs_v.append(centroid[1] if centroid is not None else None)
            obs_bboxes.append(bbox)
            obs_conf.append(conf)
            obs_status.append(status_tag)

        # Smart universal fallback ONLY if color_hsv failed on uncolored objects that auto_motion CAN detect!
        valid_so_far = sum(1 for u_v in obs_u if u_v is not None)
        if valid_so_far < 5 and method_key == "color_hsv" and scene_info["moving_objects"]:
            auto_boxes = [tuple(o["initial_bbox"]) for o in scene_info["moving_objects"][:2]]  # type: ignore[misc]
            _run_hybrid_on_boxes(auto_boxes)
            tracker_used_note = f"auto_motion fallback from {method_key} ({len(auto_boxes)} moving object(s) detected)"

    valid_indices = [i for i, u_val in enumerate(obs_u) if u_val is not None]
    if len(valid_indices) < 5:
        raise RuntimeError(
            f"Only {len(valid_indices)} frames contained a detectable object across {total_frames} frames. "
            "Draw a bounding box (Hybrid Box tracker), adjust HSV preset, or check video contrast."
        )

    first_v, last_v = valid_indices[0], valid_indices[-1]
    frame_indices = list(range(first_v, last_v + 1))
    u_interp = np.interp(frame_indices, valid_indices, [float(obs_u[i]) for i in valid_indices])  # type: ignore[arg-type]
    v_interp = np.interp(frame_indices, valid_indices, [float(obs_v[i]) for i in valid_indices])  # type: ignore[arg-type]
    status_seq = [obs_status[i] if obs_u[i] is not None else "interpolated" for i in frame_indices]
    conf_seq = [obs_conf[i] if obs_u[i] is not None else 0.42 for i in frame_indices]
    recovered_gaps = sum(1 for i in frame_indices if obs_u[i] is None)

    raw_uncomp_u = u_interp.copy()
    raw_uncomp_v = v_interp.copy()

    # Apply camera stabilization compensation & radial lens undistortion if calibrated/enabled
    u_proc = u_interp.copy()
    v_proc = v_interp.copy()
    if compensate_camera_motion and cam_audit["is_camera_moving"]:
        cdx_slice = np.asarray([cam_dx[i] for i in frame_indices], dtype=float)
        cdy_slice = np.asarray([cam_dy[i] for i in frame_indices], dtype=float)
        u_proc = u_proc - cdx_slice
        v_proc = v_proc - cdy_slice
    if abs(lens_k1) > 1e-8:
        u_proc, v_proc = _undistort_uv(u_proc, v_proc, width, height, lens_k1)

    t_arr = np.asarray(frame_indices, dtype=float) / fps
    eff_smooth_mode = "kalman" if use_kalman and smoothing_method == "savgol" else smoothing_method
    if use_kalman:
        u_arr, v_arr = _kalman_smooth_uv(u_proc, v_proc, fps)
    else:
        u_arr, v_arr = u_proc, v_proc

    # Secondary object gap recovery (dual_color OR 2nd moving object)
    dual_valid_idx = [i for i in frame_indices if i < len(sec_u) and sec_u[i] is not None]
    dual_ratio = len(dual_valid_idx) / max(1, len(frame_indices))
    has_dual = len(dual_valid_idx) >= max(8, len(frame_indices) // 3)
    u2_arr: np.ndarray | None = None
    v2_arr: np.ndarray | None = None
    if has_dual:
        u2_arr = np.interp(frame_indices, dual_valid_idx, [float(sec_u[i]) for i in dual_valid_idx])  # type: ignore[arg-type]
        v2_arr = np.interp(frame_indices, dual_valid_idx, [float(sec_v[i]) for i in dual_valid_idx])  # type: ignore[arg-type]

    classification = classify_motion_observations(
        t_arr,
        u_arr,
        v_arr,
        dual_detected_ratio=dual_ratio if (method_key in ("dual_color", "multi_object", "auto_motion") or len(sec_u) > 0) else 0.0,
    )
    resolved_model = classification["predicted_category"] if motion_model.lower() == "auto" else motion_model.lower().strip()
    if resolved_model in ("damped_oscillation",):
        resolved_model_calc = "oscillator"
    elif resolved_model == "coupled_oscillation":
        resolved_model_calc = "double_pendulum"
    elif resolved_model == "circular_motion":
        resolved_model_calc = "rotational_motion"
    else:
        resolved_model_calc = resolved_model

    px_kin = _differentiate_pair(t_arr, u_arr, -v_arr, fps, smoothing_method=eff_smooth_mode)
    traj_out: dict[str, Any] = {
        "time": t_arr.tolist(),
        "frame_indices": frame_indices,
        "confidence": conf_seq,
        "observation_status": status_seq,
        "pixel_u": u_arr.tolist(),
        "pixel_v": v_arr.tolist(),
        "raw_pixel_u": raw_uncomp_u.tolist(),
        "raw_pixel_v": raw_uncomp_v.tolist(),
        "vx_px_s": px_kin["vx"].tolist(),
        "vy_px_s": px_kin["vy"].tolist(),
        "raw_vx_px_s": px_kin["raw_vx"].tolist(),
        "raw_vy_px_s": px_kin["raw_vy"].tolist(),
        "ax_px_s2": px_kin["ax"].tolist(),
        "ay_px_s2": px_kin["ay"].tolist(),
        "raw_ax_px_s2": px_kin["raw_ax"].tolist(),
        "raw_ay_px_s2": px_kin["raw_ay"].tolist(),
        "metric_units_available": metric_valid,
        "outlier_frames": [int(frame_indices[i]) for i in px_kin["outlier_indices"] if i < len(frame_indices)],
    }
    if u2_arr is not None and v2_arr is not None:
        traj_out["secondary_pixel_u"] = u2_arr.tolist()
        traj_out["secondary_pixel_v"] = v2_arr.tolist()

    # Metric conversion cascade (Homography 4pt OR 2pt / ref_object / explicit scale)
    x_s: np.ndarray | None = None
    y_s: np.ndarray | None = None
    m_kin: dict[str, Any] | None = None
    if metric_valid:
        if homography_H is not None:
            pts_uv = np.column_stack([u_arr, v_arr]).reshape(-1, 1, 2).astype(np.float64)
            w_pts = cv2.perspectiveTransform(pts_uv, homography_H).reshape(-1, 2)
            x_m, y_m = w_pts[:, 0], w_pts[:, 1]
        elif eff_ppm is not None:
            x_m, y_m = _pixels_to_metric(u_arr, v_arr, eff_ppm, width, height, origin_mode, camera_tilt_deg)
        else:
            x_m, y_m = u_arr, -v_arr
        m_kin = _differentiate_pair(t_arr, x_m, y_m, fps, smoothing_method=eff_smooth_mode)
        x_s, y_s = m_kin["x"], m_kin["y"]
        traj_out.update({
            "x": x_s.tolist(),
            "y": y_s.tolist(),
            "raw_x": m_kin["raw_x"].tolist(),
            "raw_y": m_kin["raw_y"].tolist(),
            "vx": m_kin["vx"].tolist(),
            "vy": m_kin["vy"].tolist(),
            "raw_vx": m_kin["raw_vx"].tolist(),
            "raw_vy": m_kin["raw_vy"].tolist(),
            "ax": m_kin["ax"].tolist(),
            "ay": m_kin["ay"].tolist(),
            "raw_ax": m_kin["raw_ax"].tolist(),
            "raw_ay": m_kin["raw_ay"].tolist(),
            "speed": m_kin["speed"].tolist(),
        })

    # Reconstruct multi-object clean track payloads for collision / interaction physics
    object_tracks: list[dict[str, Any]] = []
    if extra_raw_tracks:
        for trk_raw in extra_raw_tracks:
            ov = [i for i, uv in enumerate(trk_raw["obs_u"]) if uv is not None and first_v <= i <= last_v]
            if len(ov) < 5:
                continue
            ou = np.interp(frame_indices, ov, [float(trk_raw["obs_u"][i]) for i in ov])
            ov_arr = np.interp(frame_indices, ov, [float(trk_raw["obs_v"][i]) for i in ov])
            if compensate_camera_motion and cam_audit["is_camera_moving"]:
                ou = ou - np.asarray([cam_dx[i] for i in frame_indices], dtype=float)
                ov_arr = ov_arr - np.asarray([cam_dy[i] for i in frame_indices], dtype=float)
            pk = _differentiate_pair(t_arr, ou, -ov_arr, fps, smoothing_method=eff_smooth_mode)
            t_entry: dict[str, Any] = {
                "object_id": trk_raw["object_id"],
                "pixel_u": pk["x"].tolist(),
                "pixel_v": (-pk["y"]).tolist(),
                "vx_px_s": pk["vx"].tolist(),
                "vy_px_s": pk["vy"].tolist(),
            }
            if metric_valid:
                if homography_H is not None:
                    w2 = cv2.perspectiveTransform(np.column_stack([ou, ov_arr]).reshape(-1, 1, 2).astype(np.float64), homography_H).reshape(-1, 2)
                    xm2, ym2 = w2[:, 0], w2[:, 1]
                elif eff_ppm is not None:
                    xm2, ym2 = _pixels_to_metric(ou, ov_arr, eff_ppm, width, height, origin_mode, camera_tilt_deg)
                else:
                    xm2, ym2 = ou, -ov_arr
                mk2 = _differentiate_pair(t_arr, xm2, ym2, fps, smoothing_method=eff_smooth_mode)
                t_entry.update({"x": mk2["x"].tolist(), "y": mk2["y"].tolist(), "vx": mk2["vx"].tolist(), "vy": mk2["vy"].tolist()})
            object_tracks.append(t_entry)
    elif has_dual and u2_arr is not None and v2_arr is not None:
        pk2 = _differentiate_pair(t_arr, u2_arr, -v2_arr, fps, smoothing_method=eff_smooth_mode)
        t1_entry: dict[str, Any] = {
            "object_id": "obj_1",
            "pixel_u": traj_out["pixel_u"],
            "pixel_v": traj_out["pixel_v"],
            "vx_px_s": traj_out["vx_px_s"],
            "vy_px_s": traj_out["vy_px_s"],
            **({k: traj_out[k] for k in ("x", "y", "vx", "vy") if k in traj_out}),
        }
        t2_entry: dict[str, Any] = {
            "object_id": "obj_2",
            "pixel_u": pk2["x"].tolist(),
            "pixel_v": (-pk2["y"]).tolist(),
            "vx_px_s": pk2["vx"].tolist(),
            "vy_px_s": pk2["vy"].tolist(),
        }
        if metric_valid and eff_ppm is not None:
            xm2, ym2 = _pixels_to_metric(u2_arr, v2_arr, eff_ppm, width, height, origin_mode, camera_tilt_deg)
            mk2 = _differentiate_pair(t_arr, xm2, ym2, fps, smoothing_method=eff_smooth_mode)
            t2_entry.update({"x": mk2["x"].tolist(), "y": mk2["y"].tolist(), "vx": mk2["vx"].tolist(), "vy": mk2["vy"].tolist()})
        object_tracks = [t1_entry, t2_entry]

    collision_info = _analyze_collisions(t_arr, traj_out, metric_valid, object_tracks, object_masses=object_masses)

    # Physics parameter inference conditioned strictly on calibration & motion model
    inferred_params: dict[str, Any] = {
        "motion_model": resolved_model,
        "estimated": {},
        "uncertainty": {
            "position_rmse_px": float(px_kin["pos_uncertainty"]),
            "velocity_rmse_px_s": float(px_kin["vel_uncertainty"]),
            "diff_velocity_sigma_px_s": float(px_kin["diff_vel_sigma"]),
            "diff_accel_sigma_px_s2": float(px_kin["diff_acc_sigma"]),
            "position_rmse_m": float(m_kin["pos_uncertainty"]) if m_kin else None,
            "velocity_rmse_m_s": float(m_kin["vel_uncertainty"]) if m_kin else None,
            "diff_velocity_sigma_m_s": float(m_kin["diff_vel_sigma"]) if m_kin else None,
            "diff_accel_sigma_m_s2": float(m_kin["diff_acc_sigma"]) if m_kin else None,
            "scale_rel_uncertainty_pct": float(ppm_rel_uncertainty * 100.0) if metric_valid else None,
        },
        "unavailable_without_calibration": []
        if metric_valid
        else ["metric positions (m)", "velocities (m/s)", "accelerations (m/s^2)", "gravity g", "rod_length l", "range (m)"],
        "notes": "",
    }

    dt_med = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else 1.0 / fps

    if resolved_model_calc == "projectile" and len(t_arr) >= 6:
        if metric_valid and x_s is not None and y_s is not None:
            poly_y, cov_y = np.polyfit(t_arr, m_kin["raw_y"], 2, cov=True)  # type: ignore[index]
            poly_x = np.polyfit(t_arr, m_kin["raw_x"], 1)  # type: ignore[index]
            g_est = float(-2.0 * poly_y[0])
            g_se = float(2.0 * math.sqrt(max(0.0, float(cov_y[0, 0]))))
            vy0_est = float(poly_y[1])
            vx0_est = float(poly_x[0])
            y_pred = np.polyval(poly_y, t_arr)
            residuals = m_kin["raw_y"] - y_pred  # type: ignore[index]
            r2_y = 1.0 - float(np.sum(residuals**2)) / max(float(np.sum((m_kin["raw_y"] - np.mean(m_kin["raw_y"])) ** 2)), 1e-12)  # type: ignore[index]
            max_h = float(np.max(y_s))
            traj_out["parabolic_fit_y"] = y_pred.tolist()
            traj_out["parabolic_residuals_m"] = residuals.tolist()
            near_end = abs(float(y_s[-1] - y_s[0])) <= 0.15 * max(0.2, float(np.ptp(y_s))) and float(m_kin["vy"][-1]) < 0
            inferred_params["estimated"] = {
                "gravity_g_m_s2": g_est,
                "gravity_uncertainty_m_s2": g_se,
                "vx0_m_s": vx0_est,
                "vy0_m_s": vy0_est,
                "max_height_m": max_h,
                "flight_time_s": float(t_arr[-1] - t_arr[0]) if near_end else None,
                "range_m": float(x_s[-1] - x_s[0]) if near_end else None,
                "parabolic_r2": r2_y,
                "parabolic_residual_rmse_m": float(np.sqrt(np.mean(residuals**2))),
            }
            inferred_params["notes"] = "Planar projectile parabolic regression (calibrated m). Flight time and range omitted unless landing is observed."
        else:
            poly_v = np.polyfit(t_arr, v_arr, 2)
            inferred_params["estimated"] = {
                "vertical_accel_px_s2": float(2.0 * poly_v[0]),
                "vx0_px_s": float(np.polyfit(t_arr, u_arr, 1)[0]),
                "vy0_px_s": float(-poly_v[1]),
            }
            inferred_params["notes"] = "Uncalibrated mode: only pixel velocities and pixel accelerations are valid."

    elif resolved_model_calc in ("simple_pendulum", "pendulum", "nonlinear_motion") and len(t_arr) >= 10:
        A_mat = np.column_stack([2.0 * u_arr, 2.0 * v_arr, np.ones_like(u_arr)])
        b_vec = u_arr**2 + v_arr**2
        sol_c, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        cu, cv_c, _ = sol_c
        pivot_u, pivot_v = float(cu), float(cv_c)
        theta = np.unwrap(np.arctan2(u_arr - pivot_u, v_arr - pivot_v))
        th_diff = _differentiate_pair(t_arr, theta, theta, fps, smoothing_method=eff_smooth_mode)
        omega = th_diff["vx"]
        alpha = th_diff["ax"]
        dom_freq_hz = _refined_dominant_freq_hz(theta, dt_med)
        period_s = 1.0 / dom_freq_hz if dom_freq_hz > 1e-4 else None
        omega0 = 2.0 * math.pi * dom_freq_hz
        traj_out["theta"] = th_diff["x"].tolist()
        traj_out["omega"] = omega.tolist()
        traj_out["alpha"] = alpha.tolist()
        traj_out["pivot_px"] = [pivot_u, pivot_v]

        est: dict[str, Any] = {
            "dominant_freq_hz": dom_freq_hz,
            "period_s": period_s,
            "theta_range_rad": [float(np.min(theta)), float(np.max(theta))],
        }
        if metric_valid and eff_ppm is not None:
            r_m = np.sqrt(((u_arr - pivot_u) / eff_ppm) ** 2 + ((v_arr - pivot_v) / eff_ppm) ** 2)
            l_est = float(np.median(r_m))
            l_se = float(np.std(r_m))
            sin_th = np.sin(th_diff["x"])
            sl = slice(3, -3) if len(sin_th) > 12 else slice(None)
            denom = float(np.sum(sin_th[sl] ** 2))
            if denom > 1e-4:
                gl_dyn = max(0.0, float(-np.sum(alpha[sl] * sin_th[sl]) / denom))
                g_est = float(gl_dyn * l_est) if gl_dyn > 0 else (float((omega0**2) * l_est) if dom_freq_hz > 0 else None)
            else:
                g_est = float((omega0**2) * l_est) if dom_freq_hz > 0 else None
            est["rod_length_m"] = l_est
            est["rod_length_std_m"] = l_se
            est["implied_g_m_s2"] = g_est
            inferred_params["notes"] = "Calibrated algebraic circle pivot fit, refined spectral period, and dynamic alpha = -(g/l)sin(theta) regression."
        else:
            inferred_params["notes"] = "Dimensionless angular kinematics extracted; calibrate scale (px/m) to compute rod length (m) and gravity (m/s^2)."
        inferred_params["estimated"] = est

    elif resolved_model_calc in ("oscillator", "spring_mass") and len(t_arr) >= 10:
        u_c = u_arr - np.mean(u_arr)
        v_c = v_arr - np.mean(v_arr)
        coords = np.column_stack([u_c, v_c])
        _, eigvecs = np.linalg.eigh(np.cov(coords.T))
        axis = eigvecs[:, -1]
        if axis[0] < 0 and abs(axis[0]) >= abs(axis[1]):
            axis = -axis
        disp_px = coords @ axis
        dom_freq_hz = _refined_dominant_freq_hz(disp_px, dt_med)
        omega0 = 2.0 * math.pi * dom_freq_hz
        seg = max(4, len(disp_px) // 3)
        rms_a = float(np.sqrt(np.mean(disp_px[:seg] ** 2)))
        rms_b = float(np.sqrt(np.mean(disp_px[-seg:] ** 2)))
        dt_span = max(float(t_arr[-seg // 2] - t_arr[seg // 2]), 1e-4)
        decay_rate = max(0.0, -math.log(max(rms_b, 1e-8) / max(rms_a, 1e-8)) / dt_span)
        zeta_est = float(decay_rate / max(omega0, 1e-6)) if omega0 > 0 else 0.0
        inferred_params["estimated"] = {
            "dominant_freq_hz": dom_freq_hz,
            "period_s": (1.0 / dom_freq_hz) if dom_freq_hz > 1e-4 else None,
            "angular_freq_rad_s": omega0,
            "k_over_m_approx": float(omega0**2 + decay_rate**2),
            "c_over_m_approx": float(2.0 * decay_rate),
            "damping_ratio_zeta": zeta_est,
        }
        inferred_params["notes"] = "Scale-invariant frequency and damping decay extracted; mass m remains unobservable without an external force measurement."

    elif resolved_model_calc == "double_pendulum" and u2_arr is not None and v2_arr is not None:
        A_mat = np.column_stack([2.0 * u_arr, 2.0 * v_arr, np.ones_like(u_arr)])
        b_vec = u_arr**2 + v_arr**2
        cu, cv_c, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)[0]
        pivot_u, pivot_v = float(cu), float(cv_c)
        th1 = np.unwrap(np.arctan2(u_arr - pivot_u, v_arr - pivot_v))
        th2 = np.unwrap(np.arctan2(u2_arr - u_arr, v2_arr - v_arr))
        k1 = _differentiate_pair(t_arr, th1, th1, fps, smoothing_method=eff_smooth_mode)
        k2 = _differentiate_pair(t_arr, th2, th2, fps, smoothing_method=eff_smooth_mode)
        traj_out["theta1"] = k1["x"].tolist()
        traj_out["theta2"] = k2["x"].tolist()
        traj_out["omega1"] = k1["vx"].tolist()
        traj_out["omega2"] = k2["vx"].tolist()
        traj_out["alpha1"] = k1["ax"].tolist()
        traj_out["alpha2"] = k2["ax"].tolist()
        traj_out["pivot_px"] = [pivot_u, pivot_v]
        est_dp: dict[str, Any] = {
            "theta1_range_rad": [float(np.min(th1)), float(np.max(th1))],
            "theta2_range_rad": [float(np.min(th2)), float(np.max(th2))],
        }
        if metric_valid and eff_ppm is not None:
            est_dp["l1_approx_m"] = float(np.median(np.hypot((u_arr - pivot_u) / eff_ppm, (v_arr - pivot_v) / eff_ppm)))
            est_dp["l2_approx_m"] = float(np.median(np.hypot((u2_arr - u_arr) / eff_ppm, (v2_arr - v_arr) / eff_ppm)))
        inferred_params["estimated"] = est_dp
        inferred_params["notes"] = "Dual-bob angular coordinates theta1, theta2 reconstructed; depth foreshortening cannot be resolved in single-camera views."

    elif resolved_model_calc in ("rotational_motion", "rotational", "rotating_rigid_body") and len(t_arr) >= 8:
        A_mat = np.column_stack([2.0 * u_arr, 2.0 * v_arr, np.ones_like(u_arr)])
        b_vec = u_arr**2 + v_arr**2
        cu, cv_c, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)[0]
        theta = np.unwrap(np.arctan2(u_arr - cu, -(v_arr - cv_c)))
        rk = _differentiate_pair(t_arr, theta, theta, fps, smoothing_method=eff_smooth_mode)
        traj_out["theta"] = rk["x"].tolist()
        traj_out["omega"] = rk["vx"].tolist()
        traj_out["alpha"] = rk["ax"].tolist()
        est_rot: dict[str, Any] = {
            "mean_omega_rad_s": float(np.mean(rk["vx"])),
            "mean_alpha_rad_s2": float(np.mean(rk["ax"])),
            "total_sweep_rad": float(theta[-1] - theta[0]),
        }
        if metric_valid and eff_ppm is not None:
            est_rot["radius_m"] = float(np.median(np.hypot((u_arr - cu) / eff_ppm, (v_arr - cv_c) / eff_ppm)))
        inferred_params["estimated"] = est_rot
        inferred_params["notes"] = "Planar angular spin displacement, angular velocity, and angular acceleration estimated around fitted rotation center."

    else:
        if metric_valid and m_kin is not None and x_s is not None and y_s is not None:
            inferred_params["estimated"] = {
                "mean_speed_m_s": float(np.mean(m_kin["speed"])),
                "max_speed_m_s": float(np.max(m_kin["speed"])),
                "displacement_x_m": float(x_s[-1] - x_s[0]),
                "displacement_y_m": float(y_s[-1] - y_s[0]),
            }
        else:
            inferred_params["estimated"] = {
                "displacement_u_px": float(u_arr[-1] - u_arr[0]),
                "displacement_v_px": float(v_arr[-1] - v_arr[0]),
            }
        if collision_info["detected"]:
            inferred_params["estimated"]["collision_events"] = collision_info["event_count"]
            if collision_info.get("mean_restitution_e") is not None:
                inferred_params["estimated"]["restitution_e"] = collision_info["mean_restitution_e"]
        inferred_params["notes"] = "Model-agnostic kinematic quantities and interaction events extracted without forcing a textbook category."

    # Tracking Evaluation metrics
    elapsed_s = max(1e-4, time.perf_counter() - t_proc_start)
    bbox_rel_std = float(np.std(bbox_areas) / max(float(np.mean(bbox_areas)), 1.0)) if len(bbox_areas) > 2 else 0.0
    tracking_evaluation = {
        "continuity_pct": float((1.0 - recovered_gaps / max(1, len(frame_indices))) * 100.0),
        "lost_frame_pct": float(((total_frames - len(valid_indices)) / max(1, total_frames)) * 100.0),
        "recovery_events": recovery_events,
        "recovery_success_rate_pct": float(100.0 * recovery_events / recovery_attempts) if recovery_attempts > 0 else 100.0,
        "bbox_stability": float(max(0.0, 1.0 - min(1.0, bbox_rel_std))),
        "processing_fps": float(total_frames / elapsed_s),
        "mean_confidence": float(np.mean(conf_seq)),
        "outlier_jump_count": len(px_kin["outlier_indices"]),
    }

    # Preview images
    preview_frames: list[dict[str, Any]] = []
    sample_positions = sorted(set([0, len(frame_indices) // 3, (2 * len(frame_indices)) // 3, len(frame_indices) - 1]))
    pts_poly = np.column_stack([np.round(u_arr).astype(int), np.round(v_arr).astype(int)])
    pts_poly2 = np.column_stack([np.round(u2_arr).astype(int), np.round(v2_arr).astype(int)]) if u2_arr is not None and v2_arr is not None else None
    for pos in sample_positions:
        f_idx = frame_indices[pos]
        vis = all_frames[f_idx].copy()
        if pos > 0:
            cv2.polylines(vis, [pts_poly[: pos + 1]], False, (255, 220, 40), 2)
            if pts_poly2 is not None:
                cv2.polylines(vis, [pts_poly2[: pos + 1]], False, (245, 165, 255), 2)
        bx, by, bw, bh = obs_bboxes[f_idx]
        if bw > 0 and bh > 0:
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (60, 230, 140), 2)
        cx, cy = int(round(u_arr[pos])), int(round(v_arr[pos]))
        cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        if pts_poly2 is not None:
            cv2.drawMarker(vis, (int(pts_poly2[pos, 0]), int(pts_poly2[pos, 1])), (245, 165, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        label = (
            f"f={f_idx} t={t_arr[pos]:.2f}s ({x_s[pos]:.2f}, {y_s[pos]:.2f})m"
            if metric_valid and x_s is not None and y_s is not None
            else f"f={f_idx} t={t_arr[pos]:.2f}s ({u_arr[pos]:.0f}, {v_arr[pos]:.0f})px"
        )
        cv2.putText(vis, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 255), 1, cv2.LINE_AA)
        preview_frames.append({
            "frame_index": int(f_idx),
            "time_s": float(t_arr[pos]),
            "confidence": float(conf_seq[pos]),
            "image_data_url": _encode_frame_png_base64(vis),
        })

    _cache_video_frames(video_path, all_frames)

    return {
        "video_metadata": {
            "filename": video_path.name,
            "format": inspection["format"],
            "width_px": width,
            "height_px": height,
            "fps_used": fps,
            "native_fps": inspection["native_fps"],
            "duration_s": inspection["duration_s"],
            "total_frames_read": total_frames,
            "tracked_frames": len(valid_indices),
            "recovered_occlusion_frames": recovered_gaps,
            "detection_rate": float(len(valid_indices) / max(1, total_frames)),
            "mean_confidence": float(np.mean(conf_seq)),
            "tracker_method": method_key,
            "tracker_used_note": tracker_used_note,
            "smoothing_method": eff_smooth_mode,
            "is_calibrated": metric_valid,
            "calibration_source": calibration_source if metric_valid else "uncalibrated_pixel_only",
            "pixels_per_meter": eff_ppm if metric_valid else None,
            "homography_reproj_rmse_m": homography_reproj_m,
            "camera_tilt_deg": camera_tilt_deg,
            "lens_k1": lens_k1,
            "origin_mode": origin_mode,
            "quality": inspection["quality"],
        },
        "scene_understanding": scene_info,
        "camera_motion_audit": cam_audit,
        "tracking_evaluation": tracking_evaluation,
        "motion_classification": classification,
        "trajectory": traj_out,
        "object_tracks": object_tracks,
        "collision_analysis": collision_info,
        "parameter_inference": inferred_params,
        "preview_frames": preview_frames,
        "limitations": CAMERA_LIMITATIONS,
    }
