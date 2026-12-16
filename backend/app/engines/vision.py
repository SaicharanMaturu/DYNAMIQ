"""Core Engine 5: Intelligent Video-to-Physics Computer Vision Engine (OpenCV).

Provides real OpenCV video ingestion, inspection, frame extraction,
automatic geometric/kinematic motion classification (non-binding, confirmation-aware),
multi-algorithm object tracking (HSV color, dual-bob double pendulum, MOG2, Lucas-Kanade optical flow),
manual ROI/point correction, occlusion gap recovery, 2-point pixel-to-meter calibration
with strict calibrated vs uncalibrated unit separation, raw vs smoothed kinematics,
uncertainty quantification, and direct export to SINDy / PCAMD 2.0 / Validation engines.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import math
from pathlib import Path
from threading import Lock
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
        "factor": "Camera Perspective & Parallax",
        "impact": "2D image-plane projection assumes motion occurs on a plane perpendicular to the optical axis. Out-of-plane depth motion introduces uncorrectable radial scale bias.",
    },
    {
        "factor": "Spatial Calibration Dependency",
        "impact": "Metric lengths (m), velocities (m/s), and accelerations (m/s^2) depend strictly on accurate 2-point reference scaling; uncalibrated pixel tracks cannot yield valid m/s or g estimates.",
    },
    {
        "factor": "Lens Radial & Tangential Distortion",
        "impact": "Wide-angle lenses curve linear trajectories near frame edges unless intrinsic chessboard undistortion is applied.",
    },
    {
        "factor": "Frame Rate, Shutter & Derivative Noise",
        "impact": "Low fps induces temporal aliasing and amplifies second-derivative acceleration noise proportionally to 1/dt^2.",
    },
    {
        "factor": "Occlusion & Background Clutter",
        "impact": "Temporary occlusion or lighting changes drop raw detection; bridged gaps carry lower tracking confidence until re-acquired or manually corrected.",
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
    max_width: int = 480,
    max_total_bytes: int = 1_500_000,
) -> dict[str, str]:
    """Return lightweight JPEG data URLs keyed by frame index so client playback has 0 404s."""
    out: dict[str, str] = {}
    if not frame_indices:
        return out
    total_len = 0
    for f_idx in frame_indices[:_MAX_CACHED_FRAMES_PER_VIDEO]:
        frm = _get_cached_frame(video_path, int(f_idx))
        if frm is None:
            continue
        h, w = frm.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frm = cv2.resize(frm, (max_width, max(1, int(round(h * scale)))))
        ok, buf = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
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
        quality_label = "good" if (mean_sharp >= 40.0 and mean_contrast >= 12.0) else (
            "moderate" if mean_contrast >= 6.0 else "low_contrast_or_blurry"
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
    """Render a real MP4 calibration/test video driven by DYNAMIQ's numerical physics simulation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / fps
    scenario_key = scenario.lower().strip()

    xs2: np.ndarray | None = None
    ys2: np.ndarray | None = None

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
        ground_truth = {"g": 9.81, "vx0": 3.2, "vy0": 6.2}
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
    else:
        raise ValueError(
            f"Unknown sample video scenario '{scenario}'. Choose projectile, pendulum, spring_mass, double_pendulum, or rotational."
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

            # Calibration scale bar (exact 1.0 m visual ruler in bottom-left)
            bar_px = int(round(ppm))
            cv2.line(frame, (24, height - 18), (24 + bar_px, height - 18), (70, 210, 150), 2)

            if scenario_key == "projectile":
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                cv2.line(frame, (20, origin_px[1]), (width - 20, origin_px[1]), (70, 80, 100), 2)
            elif scenario_key == "pendulum":
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                cv2.circle(frame, origin_px, 5, (180, 190, 210), -1)
                cv2.line(frame, origin_px, (px, py), (130, 145, 170), 2)
            elif scenario_key == "double_pendulum" and xs2 is not None and ys2 is not None:
                px = int(round(origin_px[0] + xs[i] * ppm))
                py = int(round(origin_px[1] - ys[i] * ppm))
                px2 = int(round(origin_px[0] + xs2[i] * ppm))
                py2 = int(round(origin_px[1] - ys2[i] * ppm))
                cv2.circle(frame, origin_px, 5, (180, 190, 210), -1)
                cv2.line(frame, origin_px, (px, py), (140, 155, 180), 2)
                cv2.line(frame, (px, py), (px2, py2), (140, 155, 180), 2)
                if 10 <= px2 < width - 10 and 10 <= py2 < height - 10:
                    # Cyan marker for outer bob 2 (Hue ~ 95 in OpenCV HSV)
                    cv2.circle(frame, (px2, py2), 13, (255, 210, 30), -1)
                    cv2.circle(frame, (px2, py2), 13, (255, 255, 255), 1)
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
                # Primary orange marker (Hue ~ 18 in OpenCV HSV)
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


def classify_motion_observations(
    t: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dual_detected_ratio: float = 0.0,
) -> dict[str, Any]:
    """Automatically infer likely physical motion category from tracked trajectory geometry and kinematics.

    Uses geometric & temporal evidence only; never presents heuristic scores as mathematical proof
    and flags ambiguous trajectories for manual user confirmation.
    """
    n = len(t)
    evidence: list[str] = []
    scores: dict[str, float] = {
        "projectile": 0.05,
        "simple_pendulum": 0.05,
        "spring_mass": 0.05,
        "damped_oscillation": 0.05,
        "double_pendulum": 0.02,
        "rotational_motion": 0.03,
        "unknown": 0.15,
    }

    if n < 8:
        return {
            "predicted_category": "unknown",
            "confidence": 0.0,
            "manual_confirmation_required": True,
            "evidence": ["Insufficient tracked frames (< 8) for geometric classification."],
            "alternatives": [],
        }

    # Check 0: Dual-object double pendulum
    if dual_detected_ratio >= 0.45:
        scores["double_pendulum"] = 0.92
        evidence.append(f"Two coupled moving bodies tracked consistently across {dual_detected_ratio*100:.0f}% of frames.")

    # Spatial covariance & PCA linearity
    coords = np.column_stack([u - np.mean(u), v - np.mean(v)])
    cov = np.cov(coords.T) if n > 2 else np.eye(2)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    linearity = float(eigvals[0] / max(eigvals[0] + eigvals[1], 1e-8))
    span_u = float(np.ptp(u))
    span_v = float(np.ptp(v))

    # Velocity sign crossings along principal axis
    _, eigvecs = np.linalg.eigh(cov)
    principal_axis = eigvecs[:, -1]
    proj_1d = coords @ principal_axis
    proj_vel = np.gradient(proj_1d, t)
    v_scale = max(float(np.std(proj_vel)), 1e-6)
    sig_mask = np.abs(proj_vel) > 0.08 * v_scale
    signs = np.sign(proj_vel[sig_mask])
    half_cycles = int(np.sum(np.diff(signs) != 0)) if len(signs) >= 2 else 0

    # Parabolic ballistic fit on pixel vertical coordinate (downward v => +a_v > 0) vs linear u(t)
    poly_v = np.polyfit(t, v, 2)
    poly_u = np.polyfit(t, u, 1)
    v_pred = np.polyval(poly_v, t)
    u_pred = np.polyval(poly_u, t)
    r2_v_quad = 1.0 - float(np.sum((v - v_pred) ** 2)) / max(float(np.sum((v - np.mean(v)) ** 2)), 1e-8)
    r2_u_lin = 1.0 - float(np.sum((u - u_pred) ** 2)) / max(float(np.sum((u - np.mean(u)) ** 2)), 1e-8)
    av_px = float(2.0 * poly_v[0])

    # Algebraic circle fit for pendulum / circular rotation
    A_mat = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b_vec = u**2 + v**2
    sol_c, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    cu, cv_c, cc = sol_c
    r_vals = np.sqrt(np.maximum(1e-6, (u - cu) ** 2 + (v - cv_c) ** 2))
    r_med = float(np.median(r_vals))
    circle_rel_std = float(np.std(r_vals) / max(r_med, 1.0))
    angles = np.unwrap(np.arctan2(u - cu, v - cv_c))
    theta_sweep = float(np.ptp(angles))

    # 1. Projectile check: parabolic v(t) with downward gravity (av_px > 10), linear monotonic u(t), <= 1 half cycle vertically
    if half_cycles <= 2 and r2_v_quad > 0.94 and r2_u_lin > 0.90 and av_px > 5.0 and span_u > 15.0:
        scores["projectile"] = min(0.95, 0.55 + 0.25 * r2_v_quad + 0.15 * r2_u_lin)
        evidence.append(f"Parabolic vertical fit R^2={r2_v_quad:.3f} with downward acceleration ({av_px:.1f} px/s^2) and linear horizontal drift (R^2={r2_u_lin:.3f}).")

    # 2. 1D Linear oscillation vs Damped oscillation (truly straight collinear path: tiny angular sweep OR >= 0.994 PCA linearity)
    if (linearity > 0.994 or theta_sweep < 0.22) and half_cycles >= 2:
        seg = max(4, n // 3)
        amp_early = float(np.std(proj_1d[:seg]))
        amp_late = float(np.std(proj_1d[-seg:]))
        rel_decay = (amp_late - amp_early) / max(amp_early, 1e-6)
        if rel_decay < -0.07:
            scores["damped_oscillation"] = min(0.92, 0.60 + 0.20 * linearity + min(0.15, abs(rel_decay)))
            scores["spring_mass"] = 0.35
            evidence.append(
                f"1D collinear oscillation (PCA ratio {linearity:.4f}, {half_cycles} reversals) with decaying envelope ({rel_decay*100:+.1f}%)."
            )
        else:
            scores["spring_mass"] = min(0.90, 0.58 + 0.22 * linearity)
            scores["damped_oscillation"] = 0.28
            evidence.append(
                f"1D collinear oscillation (PCA ratio {linearity:.4f}, {half_cycles} reversals) with nearly constant amplitude ({rel_decay*100:+.1f}%)."
            )

    # 3. Circular arc pendulum vs full circular rotation
    if circle_rel_std < 0.08 and r_med > 20.0 and theta_sweep >= 0.25 and linearity < 0.995:
        if theta_sweep > 1.4 * math.pi and half_cycles <= 1:
            scores["rotational_motion"] = min(0.93, 0.65 + (1.0 - circle_rel_std * 5.0) * 0.25)
            evidence.append(f"Circular trajectory (radius ~{r_med:.1f} px, rel std {circle_rel_std:.3f}) with monotonic sweep {theta_sweep:.2f} rad.")
        elif half_cycles >= 2 and span_v > 2.5 and (abs(np.mean(v) - cv_c) > 0.1 * r_med or linearity < 0.995):
            scores["simple_pendulum"] = min(0.92, 0.62 + (1.0 - circle_rel_std * 5.0) * 0.25)
            evidence.append(f"Periodic circular arc about pivot ({cu:.0f}, {cv_c:.0f}) px with r={r_med:.1f} px (rel std {circle_rel_std:.3f}, sweep {theta_sweep:.2f} rad) and {half_cycles} half-cycles.")

    if not evidence:
        evidence.append(
            f"Trajectory features ambiguous (PCA={linearity:.2f}, reversals={half_cycles}, quad R^2={r2_v_quad:.2f}, circle err={circle_rel_std:.2f})."
        )

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_cat, top_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    # Normalize relative soft distribution over top candidates for transparent display
    total_s = sum(max(0.0, s) for _, s in ranked[:5]) or 1.0
    label_map = {
        "projectile": "Projectile Motion",
        "simple_pendulum": "Simple Pendulum",
        "spring_mass": "Spring-Mass Oscillation",
        "damped_oscillation": "Damped Oscillation",
        "double_pendulum": "Double Pendulum",
        "rotational_motion": "Rotational Motion",
        "unknown": "Other / Unknown Motion",
    }
    alternatives = [
        {
            "category": cat,
            "label": label_map.get(cat, cat),
            "score": float(sc / total_s),
            "raw_evidence_score": float(sc),
        }
        for cat, sc in ranked[:5]
    ]
    needs_confirm = bool(top_cat == "unknown" or top_score < 0.65 or (top_score - runner_up_score) < 0.15)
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
        },
        "vlm_note": "Classification relies on geometric & kinematic computer vision features rather than VLM speculation; confirm category before physics parameter fitting if flagged ambiguous.",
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
                # Prefer contour closest to previous track (continuity against background clutter)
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
    """Zero-padded Hann-windowed FFT peak frequency (avoids coarse 1/T bin quantization on short video clips)."""
    n = len(signal)
    if n < 8 or dt_med <= 0:
        return 0.0
    sig = signal - float(np.mean(signal))
    win = np.hanning(n)
    sig_w = sig * win
    n_fft = max(4096, 16 * (1 << (n - 1).bit_length()))
    freqs = np.fft.rfftfreq(n_fft, d=dt_med)
    amps = np.abs(np.fft.rfft(sig_w, n=n_fft))
    # Ignore DC & ultra-low-frequency roll (< 0.1 Hz / sub-half-cycle)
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
) -> dict[str, Any]:
    dt_med = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else 1.0 / fps
    vx_raw = np.gradient(x_arr, t_arr)
    vy_raw = np.gradient(y_arr, t_arr)
    ax_raw = np.gradient(vx_raw, t_arr)
    ay_raw = np.gradient(vy_raw, t_arr)

    if len(t_arr) >= 9 and np.allclose(np.diff(t_arr), dt_med, rtol=0.15):
        win = min(11, len(t_arr) if len(t_arr) % 2 == 1 else len(t_arr) - 1)
        win = max(5, win)
        x_s = savgol_filter(x_arr, win, 3)
        y_s = savgol_filter(y_arr, win, 3)
        vx_s = savgol_filter(x_arr, win, 3, deriv=1, delta=dt_med)
        vy_s = savgol_filter(y_arr, win, 3, deriv=1, delta=dt_med)
        ax_s = savgol_filter(x_arr, win, 3, deriv=2, delta=dt_med)
        ay_s = savgol_filter(y_arr, win, 3, deriv=2, delta=dt_med)
    else:
        x_s, y_s, vx_s, vy_s, ax_s, ay_s = x_arr.copy(), y_arr.copy(), vx_raw, vy_raw, ax_raw, ay_raw

    pos_uncert = float(np.sqrt(np.mean((x_arr - x_s) ** 2 + (y_arr - y_s) ** 2)))
    vel_uncert = float(np.sqrt(np.mean((vx_raw - vx_s) ** 2 + (vy_raw - vy_s) ** 2)))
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
    }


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
) -> dict[str, Any]:
    """Track single or dual moving objects, classify motion, calibrate, and extract kinematics."""
    # Resolve 2-point calibration if supplied
    eff_ppm: float | None = pixels_per_meter
    calibration_source = "explicit_scale"
    if calib_point1 is not None and calib_point2 is not None and calib_length_m is not None:
        if calib_length_m <= 0:
            raise ValueError("calib_length_m must be strictly positive.")
        px_dist = math.hypot(calib_point2[0] - calib_point1[0], calib_point2[1] - calib_point1[1])
        if px_dist < 2.0:
            raise ValueError("Selected calibration reference points are too close (< 2 px).")
        eff_ppm = float(px_dist / calib_length_m)
        is_calibrated = True
        calibration_source = "two_point_ruler"

    metric_valid = bool(is_calibrated and eff_ppm is not None and eff_ppm > 0)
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
    if method_key not in ("color_hsv", "motion_mog2", "optical_flow", "dual_color"):
        cap.release()
        raise ValueError(
            f"Unsupported tracker_method '{tracker_method}'. Choose color_hsv, dual_color, motion_mog2, or optical_flow."
        )

    mog2 = cv2.createBackgroundSubtractorMOG2(history=40, varThreshold=25, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    raw_frames: list[np.ndarray] = []
    obs_u: list[float | None] = []
    obs_v: list[float | None] = []
    obs_bboxes: list[tuple[int, int, int, int]] = []
    obs_conf: list[float] = []

    sec_u: list[float | None] = []
    sec_v: list[float | None] = []

    prev_gray: np.ndarray | None = None
    lk_pts: np.ndarray | None = None
    prev_pt: tuple[float, float] | None = None
    prev_pt2: tuple[float, float] | None = None
    manual_map = manual_points or {}

    idx = 0
    try:
        while idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if width == 0:
                height, width = frame.shape[:2]

            centroid: tuple[float, float] | None = None
            bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
            conf = 0.0

            if idx in manual_map:
                mu, mv = manual_map[idx]
                centroid = (float(mu), float(mv))
                bbox = (int(mu - 14), int(mv - 14), 28, 28)
                conf = 1.0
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
                prev_gray = gray
            else:
                centroid, bbox = _track_single_blob(
                    frame, method_key, hsv_lower, hsv_upper, mog2, kernel, idx, roi=roi, prev_pt=prev_pt
                )
                conf = 1.0 if centroid is not None else 0.0

            if method_key == "dual_color":
                c2, _ = _track_single_blob(
                    frame, "color_hsv", secondary_hsv_lower, secondary_hsv_upper, mog2, kernel, idx, roi=None, prev_pt=prev_pt2
                )
                sec_u.append(c2[0] if c2 is not None else None)
                sec_v.append(c2[1] if c2 is not None else None)
                if c2 is not None:
                    prev_pt2 = c2

            if centroid is not None:
                prev_pt = centroid
            if len(raw_frames) < _MAX_CACHED_FRAMES_PER_VIDEO:
                raw_frames.append(frame)
            obs_u.append(centroid[0] if centroid is not None else None)
            obs_v.append(centroid[1] if centroid is not None else None)
            obs_bboxes.append(bbox)
            obs_conf.append(conf)
            idx += 1
    finally:
        cap.release()

    total_frames = idx
    valid_indices = [i for i, u_val in enumerate(obs_u) if u_val is not None]
    if len(valid_indices) < 5:
        raise RuntimeError(
            f"Only {len(valid_indices)} frames contained a detectable object across {total_frames} frames. "
            "Adjust HSV range, select an ROI box, or switch tracker_method."
        )

    # Occlusion gap recovery: interpolate short missed segments between valid detections
    first_v, last_v = valid_indices[0], valid_indices[-1]
    frame_indices = list(range(first_v, last_v + 1))
    u_interp = np.interp(
        frame_indices,
        valid_indices,
        [float(obs_u[i]) for i in valid_indices],  # type: ignore[arg-type]
    )
    v_interp = np.interp(
        frame_indices,
        valid_indices,
        [float(obs_v[i]) for i in valid_indices],  # type: ignore[arg-type]
    )
    conf_seq = [obs_conf[i] if obs_u[i] is not None else 0.45 for i in frame_indices]
    recovered_gaps = sum(1 for i in frame_indices if obs_u[i] is None)

    t_arr = np.asarray(frame_indices, dtype=float) / fps
    if use_kalman:
        u_arr, v_arr = _kalman_smooth_uv(u_interp, v_interp, fps)
    else:
        u_arr, v_arr = u_interp, v_interp

    # Secondary object gap recovery (for double_pendulum)
    dual_valid_idx = [i for i in frame_indices if i < len(sec_u) and sec_u[i] is not None]
    dual_ratio = len(dual_valid_idx) / max(1, len(frame_indices))
    has_dual = len(dual_valid_idx) >= max(8, len(frame_indices) // 3)
    u2_arr: np.ndarray | None = None
    v2_arr: np.ndarray | None = None
    if has_dual:
        u2_arr = np.interp(frame_indices, dual_valid_idx, [float(sec_u[i]) for i in dual_valid_idx])  # type: ignore[arg-type]
        v2_arr = np.interp(frame_indices, dual_valid_idx, [float(sec_v[i]) for i in dual_valid_idx])  # type: ignore[arg-type]

    # Automatic motion classification
    classification = classify_motion_observations(t_arr, u_arr, v_arr, dual_detected_ratio=dual_ratio if method_key == "dual_color" else 0.0)
    resolved_model = classification["predicted_category"] if motion_model.lower() == "auto" else motion_model.lower().strip()
    if resolved_model == "damped_oscillation":
        resolved_model_calc = "oscillator"
    else:
        resolved_model_calc = resolved_model

    # Pixel-space kinematics (always exact & always reported)
    px_kin = _differentiate_pair(t_arr, u_arr, -v_arr, fps)  # upward positive pixel y for vertical consistency
    traj_out: dict[str, Any] = {
        "time": t_arr.tolist(),
        "frame_indices": frame_indices,
        "confidence": conf_seq,
        "pixel_u": u_arr.tolist(),
        "pixel_v": v_arr.tolist(),
        "raw_pixel_u": u_interp.tolist(),
        "raw_pixel_v": v_interp.tolist(),
        "vx_px_s": px_kin["vx"].tolist(),
        "vy_px_s": px_kin["vy"].tolist(),
        "raw_vx_px_s": px_kin["raw_vx"].tolist(),
        "raw_vy_px_s": px_kin["raw_vy"].tolist(),
        "ax_px_s2": px_kin["ax"].tolist(),
        "ay_px_s2": px_kin["ay"].tolist(),
        "raw_ax_px_s2": px_kin["raw_ax"].tolist(),
        "raw_ay_px_s2": px_kin["raw_ay"].tolist(),
        "metric_units_available": metric_valid,
    }
    if u2_arr is not None and v2_arr is not None:
        traj_out["secondary_pixel_u"] = u2_arr.tolist()
        traj_out["secondary_pixel_v"] = v2_arr.tolist()

    # Metric conversion ONLY when calibrated!
    x_s: np.ndarray | None = None
    y_s: np.ndarray | None = None
    m_kin: dict[str, Any] | None = None
    if metric_valid and eff_ppm is not None:
        x_m, y_m = _pixels_to_metric(u_arr, v_arr, eff_ppm, width, height, origin_mode, camera_tilt_deg)
        m_kin = _differentiate_pair(t_arr, x_m, y_m, fps)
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

    # Physics-specific calculations (strictly conditioned on calibration & motion model)
    inferred_params: dict[str, Any] = {
        "motion_model": resolved_model,
        "estimated": {},
        "uncertainty": {
            "position_rmse_px": float(px_kin["pos_uncertainty"]),
            "velocity_rmse_px_s": float(px_kin["vel_uncertainty"]),
            "position_rmse_m": float(m_kin["pos_uncertainty"]) if m_kin else None,
            "velocity_rmse_m_s": float(m_kin["vel_uncertainty"]) if m_kin else None,
        },
        "unavailable_without_calibration": [] if metric_valid else [
            "metric positions (m)", "velocities (m/s)", "accelerations (m/s^2)", "gravity g", "rod_length l", "range (m)"
        ],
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
            residuals = (m_kin["raw_y"] - y_pred)  # type: ignore[index]
            r2_y = 1.0 - float(np.sum(residuals**2)) / max(float(np.sum((m_kin["raw_y"] - np.mean(m_kin["raw_y"])) ** 2)), 1e-12)  # type: ignore[index]
            max_h = float(np.max(y_s))
            traj_out["parabolic_fit_y"] = y_pred.tolist()
            traj_out["parabolic_residuals_m"] = residuals.tolist()
            # Full flight checks: y drops back near launch y[0]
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
            inferred_params["notes"] = (
                "Planar projectile parabolic regression (calibrated m). Flight time and range are omitted if the trajectory stops mid-air."
            )
        else:
            poly_v = np.polyfit(t_arr, v_arr, 2)
            inferred_params["estimated"] = {
                "vertical_accel_px_s2": float(2.0 * poly_v[0]),
                "vx0_px_s": float(np.polyfit(t_arr, u_arr, 1)[0]),
                "vy0_px_s": float(-poly_v[1]),
            }
            inferred_params["notes"] = "Uncalibrated mode: only pixel velocities and pixel accelerations are valid."

    elif resolved_model_calc in ("simple_pendulum", "pendulum") and len(t_arr) >= 10:
        # Angles theta(t) are dimensionless and scale-invariant even before metric calibration!
        A_mat = np.column_stack([2.0 * u_arr, 2.0 * v_arr, np.ones_like(u_arr)])
        b_vec = u_arr**2 + v_arr**2
        sol_c, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        cu, cv_c, cc = sol_c
        # Pivot in downward image coordinates
        pivot_u, pivot_v = float(cu), float(cv_c)
        theta = np.unwrap(np.arctan2(u_arr - pivot_u, v_arr - pivot_v))
        th_diff = _differentiate_pair(t_arr, theta, theta, fps)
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
            # Direct physical dynamic fit alpha = -(g/l)*sin(theta) on interior frames avoids small-angle bias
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
        # Project onto dominant oscillation axis
        coords = np.column_stack([u_c, v_c])
        _, eigvecs = np.linalg.eigh(np.cov(coords.T))
        axis = eigvecs[:, -1]
        if axis[0] < 0 and abs(axis[0]) >= abs(axis[1]):
            axis = -axis
        disp_px = coords @ axis
        dom_freq_hz = _refined_dominant_freq_hz(disp_px, dt_med)
        omega0 = 2.0 * math.pi * dom_freq_hz
        # Estimate exponential damping envelope decay from Hilbert/RMS thirds
        seg = max(4, len(disp_px) // 3)
        rms_a = float(np.sqrt(np.mean(disp_px[:seg] ** 2)))
        rms_b = float(np.sqrt(np.mean(disp_px[-seg:] ** 2)))
        dt_span = max(float(t_arr[-seg // 2] - t_arr[seg // 2]), 1e-4)
        decay_rate = max(0.0, -math.log(max(rms_b, 1e-8) / max(rms_a, 1e-8)) / dt_span)
        zeta_est = float(decay_rate / max(omega0, 1e-6)) if omega0 > 0 else 0.0
        est_osc: dict[str, Any] = {
            "dominant_freq_hz": dom_freq_hz,
            "period_s": (1.0 / dom_freq_hz) if dom_freq_hz > 1e-4 else None,
            "angular_freq_rad_s": omega0,
            "k_over_m_approx": float(omega0**2 + decay_rate**2),
            "c_over_m_approx": float(2.0 * decay_rate),
            "damping_ratio_zeta": zeta_est,
        }
        inferred_params["estimated"] = est_osc
        inferred_params["notes"] = (
            "Extracted oscillation frequency and logarithmic damping envelope; stiffness-to-mass k/m and damping-to-mass c/m ratios are scale-invariant in time, while mass m requires a force reference."
        )

    elif resolved_model_calc == "double_pendulum" and u2_arr is not None and v2_arr is not None:
        # Pivot heuristic: top-center above highest mean bob position or circular center of bob 1
        A_mat = np.column_stack([2.0 * u_arr, 2.0 * v_arr, np.ones_like(u_arr)])
        b_vec = u_arr**2 + v_arr**2
        cu, cv_c, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)[0]
        pivot_u, pivot_v = float(cu), float(cv_c)
        th1 = np.unwrap(np.arctan2(u_arr - pivot_u, v_arr - pivot_v))
        th2 = np.unwrap(np.arctan2(u2_arr - u_arr, v2_arr - v_arr))
        k1 = _differentiate_pair(t_arr, th1, th1, fps)
        k2 = _differentiate_pair(t_arr, th2, th2, fps)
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
        inferred_params["notes"] = (
            "Dual-bob planar angular coordinates theta1, theta2 reconstructed; depth foreshortening and pivot motion cannot be observed in single-camera 2D views."
        )

    elif resolved_model_calc in ("rotational_motion", "rotational", "rotating_rigid_body") and len(t_arr) >= 8:
        A_mat = np.column_stack([2.0 * u_arr, 2.0 * v_arr, np.ones_like(u_arr)])
        b_vec = u_arr**2 + v_arr**2
        cu, cv_c, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)[0]
        theta = np.unwrap(np.arctan2(u_arr - cu, -(v_arr - cv_c)))
        rk = _differentiate_pair(t_arr, theta, theta, fps)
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
        inferred_params["notes"] = "General 2D trajectory kinematics extracted without forced parametric physics assumptions."

    # Render annotated preview frames
    preview_frames: list[dict[str, Any]] = []
    if len(frame_indices) >= 1:
        sample_positions = sorted(set([0, len(frame_indices) // 3, (2 * len(frame_indices)) // 3, len(frame_indices) - 1]))
        pts_poly = np.column_stack([np.round(u_arr).astype(int), np.round(v_arr).astype(int)])
        pts_poly2 = (
            np.column_stack([np.round(u2_arr).astype(int), np.round(v2_arr).astype(int)])
            if u2_arr is not None and v2_arr is not None
            else None
        )
        for pos in sample_positions:
            f_idx = frame_indices[pos]
            base_frm = raw_frames[f_idx] if f_idx < len(raw_frames) else _get_cached_frame(video_path, f_idx)
            if base_frm is None:
                continue
            vis = base_frm.copy()
            if pos > 0:
                cv2.polylines(vis, [pts_poly[: pos + 1]], isClosed=False, color=(255, 220, 40), thickness=2)
                if pts_poly2 is not None:
                    cv2.polylines(vis, [pts_poly2[: pos + 1]], isClosed=False, color=(245, 165, 255), thickness=2)
            bx, by, bw, bh = obs_bboxes[f_idx]
            if bw > 0 and bh > 0:
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (60, 230, 140), 2)
            cx, cy = int(round(u_arr[pos])), int(round(v_arr[pos]))
            cv2.drawMarker(vis, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
            if pts_poly2 is not None:
                cx2, cy2 = int(pts_poly2[pos, 0]), int(pts_poly2[pos, 1])
                cv2.drawMarker(vis, (cx2, cy2), (245, 165, 255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=14, thickness=2)
            if metric_valid and x_s is not None and y_s is not None:
                label = f"f={f_idx} t={t_arr[pos]:.2f}s ({x_s[pos]:.2f}, {y_s[pos]:.2f})m"
            else:
                label = f"f={f_idx} t={t_arr[pos]:.2f}s ({u_arr[pos]:.0f}, {v_arr[pos]:.0f})px"
            cv2.putText(vis, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 255), 1, cv2.LINE_AA)
            preview_frames.append({
                "frame_index": int(f_idx),
                "time_s": float(t_arr[pos]),
                "confidence": float(conf_seq[pos]),
                "image_data_url": _encode_frame_png_base64(vis),
            })

    _cache_video_frames(video_path, raw_frames)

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
            "is_calibrated": metric_valid,
            "calibration_source": calibration_source if metric_valid else "uncalibrated_pixel_only",
            "pixels_per_meter": eff_ppm if metric_valid else None,
            "camera_tilt_deg": camera_tilt_deg,
            "origin_mode": origin_mode,
            "quality": inspection["quality"],
        },
        "motion_classification": classification,
        "trajectory": traj_out,
        "parameter_inference": inferred_params,
        "preview_frames": preview_frames,
        "limitations": CAMERA_LIMITATIONS,
    }
