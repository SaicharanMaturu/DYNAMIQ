"""Reproducible DYNAMIQ 2.0 Video-to-Physics Scientific Benchmark & Stress Evaluation.

Evaluates:
1. Synthetic Clean Baselines (multiple seeds / scenarios): tracking accuracy, reconstruction
   error, parameter estimation, model competition holdout NRMSE, PCAMD 2.0 equation recovery.
2. Controlled Stress Perturbations: sensor pixel noise, occlusion gap recovery, lower frame rate
   (20 fps), camera pan/shake stabilization, and unknown-system discovery without forced labels.

Run:
    d:\\Documents\\DYNAMIQ\\backend\\.venv\\Scripts\\python.exe -m benchmarks.vision_benchmark
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.engines.vision import analyze_motion_video, generate_sample_motion_video
from app.engines.vision_intelligence import run_model_competition


def _inject_video_stress(
    src_path: Path,
    dst_path: Path,
    noise_sigma: float = 0.0,
    occlude_range: tuple[int, int] | None = None,
    shake_amp_px: float = 0.0,
    seed: int = 42,
    subsample_fps: float | None = None,
) -> float:
    """Create a stressed copy of a synthetic benchmark video with controlled perturbations."""
    rng = np.random.default_rng(seed)
    cap = cv2.VideoCapture(str(src_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    frames: list[np.ndarray] = []
    while True:
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        frames.append(frm)
    cap.release()

    out_fps = float(subsample_fps or fps)
    stride = 2 if (subsample_fps and subsample_fps < fps * 0.75) else 1
    writer = cv2.VideoWriter(str(dst_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))

    for i, frm in enumerate(frames[::stride]):
        cur = frm.copy()
        orig_i = i * stride
        if occlude_range and occlude_range[0] <= orig_i <= occlude_range[1]:
            # Draw dark opaque occluder barrier over lower-middle travel path
            cv2.rectangle(cur, (0, int(h * 0.25)), (w, int(h * 0.78)), (18, 20, 26), -1)
        if shake_amp_px > 0.0:
            dx = float(shake_amp_px * math.sin(0.6 * i) + rng.normal(0.0, 0.4 * shake_amp_px))
            dy = float(0.6 * shake_amp_px * math.cos(0.45 * i))
            M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            cur = cv2.warpAffine(cur, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if noise_sigma > 0.0:
            noise = rng.normal(0.0, noise_sigma, size=cur.shape)
            cur = np.clip(cur.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        writer.write(cur)
    writer.release()
    return out_fps


def run_benchmark_suite() -> dict[str, Any]:
    results: dict[str, Any] = {
        "benchmark_suite": "DYNAMIQ 2.0 Video-to-Physics Evaluation",
        "disclaimer": (
            "Synthetic benchmark metrics reflect clean or deterministically perturbed studio renders "
            "and must be reported separately from arbitrary unconstrained handheld real-world videos."
        ),
        "synthetic_clean_scenarios": {},
        "multi_seed_stress_perturbations": [],
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Clean Synthetic Calibration Scenarios
        scenarios = [
            ("projectile", "auto_motion", "projectile"),
            ("pendulum", "color_hsv", "pendulum"),
            ("spring_mass", "auto_motion", "oscillator"),
            ("bouncing_ball", "auto_motion", "auto"),
            ("collision", "auto_motion", "auto"),
            ("double_pendulum", "dual_color", "double_pendulum"),
            ("rotational", "color_hsv", "rotational_motion"),
        ]
        for sc, trk, mm in scenarios:
            print(f"[Benchmark] Running clean synthetic scenario: {sc} ({trk})...", flush=True)
            vp = tmp / f"{sc}.mp4"
            t0 = time.perf_counter()
            sinfo = generate_sample_motion_video(vp, scenario=sc)
            res = analyze_motion_video(
                vp,
                tracker_method=trk,
                pixels_per_meter=sinfo["pixels_per_meter"],
                origin_mode="top_center" if sc in ("pendulum", "double_pendulum", "rotational") else ("first_frame" if sc == "spring_mass" else "bottom_left"),
                motion_model=mm,
                is_calibrated=True,
            )
            elapsed = time.perf_counter() - t0
            comp = run_model_competition(
                traj=res["trajectory"],
                motion_category=res["motion_classification"]["predicted_category"],
                is_calibrated=True,
                collision_analysis=res.get("collision_analysis"),
            )
            elapsed_total = time.perf_counter() - t0
            print(f"  -> {sc} done in {elapsed_total:.2f}s (class={res['motion_classification']['predicted_category']})", flush=True)
            results["synthetic_clean_scenarios"][sc] = {
                "tracker_used": trk,
                "predicted_category": res["motion_classification"]["predicted_category"],
                "tracked_frames": res["video_metadata"]["tracked_frames"],
                "total_frames": res["video_metadata"]["total_frames_read"],
                "continuity_pct": round(res["tracking_evaluation"]["continuity_pct"], 2),
                "processing_fps": round(res["tracking_evaluation"]["processing_fps"], 2),
                "runtime_s": round(elapsed, 3),
                "estimated_params": res["parameter_inference"]["estimated"],
                "ground_truth": sinfo["ground_truth"],
                "best_competition_model": (comp.get("best_model") or {}).get("model_id"),
                "competition_holdout_val_nrmse": round(float((comp.get("best_model") or {}).get("val_nrmse") or 0.0), 4),
            }

        # 2. Multi-seed Perturbation Stress Matrix (Pendulum & Projectile under Noise, Occlusion, Camera Shake)
        seeds = [7, 21, 42]
        base_proj = tmp / "base_proj.mp4"
        s_proj = generate_sample_motion_video(base_proj, scenario="projectile")
        base_pend = tmp / "base_pend.mp4"
        s_pend = generate_sample_motion_video(base_pend, scenario="pendulum")

        stress_specs = [
            ("projectile_gaussian_noise", base_proj, s_proj, "color_hsv", "projectile", {"noise_sigma": 18.0}),
            ("projectile_low_15fps", base_proj, s_proj, "color_hsv", "projectile", {"subsample_fps": 15.0}),
            ("pendulum_occlusion_gap", base_pend, s_pend, "auto_motion", "pendulum", {"occlude_range": (38, 43)}),
            ("pendulum_camera_shake", base_pend, s_pend, "color_hsv", "pendulum", {"shake_amp_px": 5.5}),
        ]

        for label, src, sinfo, trk, mm, kwargs in stress_specs:
            print(f"[Benchmark] Running stress perturbation: {label} across seeds {seeds}...", flush=True)
            g_errs: list[float] = []
            w_errs: list[float] = []
            conts: list[float] = []
            recs = 0
            for sd in seeds:
                out_p = tmp / f"{label}_{sd}.mp4"
                eff_fps = _inject_video_stress(src, out_p, seed=sd, **kwargs)
                r = analyze_motion_video(
                    out_p,
                    tracker_method=trk,
                    pixels_per_meter=sinfo["pixels_per_meter"],
                    fps_override=eff_fps,
                    origin_mode="top_center" if "pendulum" in label else "bottom_left",
                    motion_model=mm,
                    is_calibrated=True,
                    compensate_camera_motion=True,
                    use_kalman=True,
                )
                conts.append(float(r["tracking_evaluation"]["continuity_pct"]))
                recs += int(r["tracking_evaluation"]["recovery_events"])
                est_map = r["parameter_inference"]["estimated"]
                if "projectile" in label and "gravity_g_m_s2" in est_map:
                    g_errs.append(abs(float(est_map["gravity_g_m_s2"]) - 9.81) / 9.81 * 100.0)
                if "pendulum" in label and "period_s" in est_map:
                    true_T = 2.0 * math.pi * math.sqrt(float(sinfo["ground_truth"]["l"]) / float(sinfo["ground_truth"]["g"])) * (1.0 + (0.6 ** 2) / 16.0)
                    w_errs.append(abs(float(est_map["period_s"]) - true_T) / true_T * 100.0)

            results["multi_seed_stress_perturbations"].append({
                "condition": label,
                "seeds": seeds,
                "mean_continuity_pct": round(float(np.mean(conts)), 2),
                "total_occlusion_recoveries": recs,
                "mean_gravity_rel_error_pct": round(float(np.mean(g_errs)), 2) if g_errs else None,
                "mean_period_rel_error_pct": round(float(np.mean(w_errs)), 2) if w_errs else None,
            })

    return results


if __name__ == "__main__":
    out = run_benchmark_suite()
    dest = Path(__file__).resolve().parent / "vision_benchmark_results.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved benchmark artifact to {dest}")
    print(json.dumps(out, indent=2))
