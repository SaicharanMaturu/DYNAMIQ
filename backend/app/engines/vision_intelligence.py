"""DYNAMIQ 2.0 Experimental Mechanics Intelligence Engine.

Provides:
- Part 2: Automatic Experiment Understanding (scene, motion, measurable quantities, laws, missing info, 8 diagnostic confidences)
- Part 6: Hierarchical 5-Tier Mathematical Formulation via SymPy + observations
- Part 7: Chronological Holdout Physics Model Competition (AICc, BIC, NRMSE, physical consistency, residual autocorrelation)
- Part 11: Theory vs Experiment vs AI Equation Discovery (PCAMD 2.0 & PySINDy) validation alignment
- Part 14: 20-Section Publication-Grade Scientific Research Report generator
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from app.engines.derivation import derive_system_equations
from app.engines.systems import MECHANICAL_SYSTEMS, get_system_spec
from app.engines.vision import CAMERA_LIMITATIONS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lag1_autocorr(residuals: np.ndarray) -> float:
    r = np.asarray(residuals, dtype=float).ravel()
    if len(r) < 4:
        return 0.0
    r0 = r[:-1] - np.mean(r[:-1])
    r1 = r[1:] - np.mean(r[1:])
    denom = float(np.sqrt(np.sum(r0**2) * np.sum(r1**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(r0 * r1) / denom, -1.0, 1.0))


def _aicc_bic(n: int, rss: float, k: int) -> tuple[float, float]:
    n_eff = max(4, int(n))
    rss_safe = max(float(rss), 1e-12)
    sigma2 = rss_safe / n_eff
    aic = n_eff * math.log(sigma2) + 2.0 * k
    denom = max(1, n_eff - k - 1)
    aicc = aic + (2.0 * k * (k + 1)) / denom
    bic = n_eff * math.log(sigma2) + k * math.log(n_eff)
    return float(aicc), float(bic)


def _param_std_errors(jac: np.ndarray, residuals: np.ndarray, k: int) -> list[float | None]:
    n = len(residuals)
    if jac.size == 0 or n <= max(1, k):
        return [None] * k
    dof = max(1, n - k)
    s2 = float(np.sum(residuals**2)) / dof
    try:
        cov = s2 * np.linalg.pinv(jac.T @ jac)
        diag = np.maximum(np.diag(cov), 0.0)
        return [float(math.sqrt(v)) if math.isfinite(v) else None for v in diag]
    except Exception:
        return [None] * k


def _safe_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Part 2: Automatic Experiment Understanding
# ---------------------------------------------------------------------------


_LAW_CATALOG: dict[str, list[dict[str, str]]] = {
    "projectile": [
        {"law": "Newton's Second Law (Uniform Gravity)", "applicability": "Candidate primary law when vertical downward acceleration g > 0 and minimal horizontal acceleration hold."},
        {"law": "Linear / Quadratic Aerodynamic Drag", "applicability": "Candidate refinement if horizontal speed decays or ascent/descent asymmetry is statistically significant."},
        {"law": "Conservation of Mechanical Energy (Ideal Limit)", "applicability": "Valid only if aerodynamic dissipation is negligible and mass normalization is used."},
    ],
    "simple_pendulum": [
        {"law": "Euler-Lagrange Planar Pendulum Dynamics", "applicability": "Candidate primary law for constant-radius circular arc around a fixed pivot under gravity."},
        {"law": "Small-Angle Simple Harmonic Approximation", "applicability": "Valid when |theta| <= ~0.26 rad (~15 deg); diverges as sin(theta) nonlinearity grows."},
        {"law": "Angular Energy / Period-Length Relation", "applicability": "Links T = 2*pi*sqrt(l/g) when metric calibration yields rod length l."},
    ],
    "spring_mass": [
        {"law": "Hooke's Law & Newton's Second Law", "applicability": "Candidate primary law when acceleration opposes displacement from equilibrium (a proportional to -x)."},
        {"law": "Conservation of Elastic-Kinetic Energy", "applicability": "Applies when amplitude envelope remains stationary over captured cycles."},
    ],
    "damped_oscillation": [
        {"law": "Damped Harmonic Oscillator (Viscous Damping)", "applicability": "Candidate primary law when oscillation amplitude exhibits exponential envelope decay."},
        {"law": "Work-Energy Dissipation Balance", "applicability": "Total mechanical energy decays monotonically; conservative assumptions are invalid here."},
    ],
    "double_pendulum": [
        {"law": "Coupled 2-DoF Lagrangian Mechanics", "applicability": "Requires two tracked coordinates (theta1, theta2) linked by rigid or semi-rigid arms."},
        {"law": "Deterministic Chaos / Sensitive Dependence", "applicability": "Exponential divergence of nearby trajectories occurs at high energy; out-of-plane twist limits 2D accuracy."},
    ],
    "rotational_motion": [
        {"law": "Newton-Euler Rotational Dynamics (tau = I * alpha)", "applicability": "Links angular acceleration alpha to net torque divided by moment of inertia I."},
        {"law": "Angular Momentum Evolution", "applicability": "Conserved only when net external friction/torque is zero."},
    ],
    "circular_motion": [
        {"law": "Centripetal Acceleration (a_c = v^2 / r)", "applicability": "Governs curved constant-radius paths around a fitted geometric center."},
    ],
    "collision_bouncing": [
        {"law": "Impulse-Momentum Theorem & Coefficient of Restitution", "applicability": "Applies across instantaneous impact discontinuities where velocity reverses."},
        {"law": "Piecewise Inelastic Energy Dissipation", "applicability": "Kinetic energy drops across bounce events; global smooth ODEs cannot capture impulses."},
    ],
    "linear_motion": [
        {"law": "1D Kinematics / Constant-Acceleration Motion", "applicability": "Candidate law for collinear motion without significant curvature or periodicity."},
    ],
    "coupled_oscillation": [
        {"law": "Multi-Body Coupled Normal Modes", "applicability": "Energy transfers back and forth between distinct tracked objects."},
    ],
    "rolling_motion": [
        {"law": "Planar Translation + Rolling Without Slipping", "applicability": "Relates translational acceleration to incline / friction torque if object radius is known."},
    ],
    "nonlinear_motion": [
        {"law": "Nonlinear Restoring or Coupled Dynamics", "applicability": "Detected when spectral harmonics or amplitude-dependent period deviate from linear SHO."},
    ],
    "chaotic_motion": [
        {"law": "Nonlinear Aperiodic Dynamics", "applicability": "Provisional label only; long capture horizon required before claiming true Lyapunov chaos."},
    ],
    "unknown": [
        {"law": "Data-Driven General Differential Equation Discovery", "applicability": "No textbook template matched with high margin; inspect directly via SINDy / PCAMD 2.0."},
    ],
}

_MODEL_CANDIDATE_MAP: dict[str, list[str]] = {
    "projectile": ["Ideal Projectile (Fixed g=9.81 prior)", "Ideal Projectile (Fitted g)", "Linear Aerodynamic Drag", "Quadratic Aerodynamic Drag"],
    "simple_pendulum": ["Nonlinear Pendulum (sin theta + damping)", "Linear Simple Harmonic Oscillator", "Viscous Damped Oscillator"],
    "spring_mass": ["Simple Harmonic Oscillator", "Damped Harmonic Oscillator", "Duffing Nonlinear Oscillator"],
    "damped_oscillation": ["Damped Harmonic Oscillator", "Simple Harmonic Oscillator", "Duffing Nonlinear Oscillator"],
    "collision_bouncing": ["Piecewise Ballistic + Coefficient of Restitution", "Global Smooth Baseline (Control)"],
    "rotational_motion": ["Constant Angular Acceleration Torque", "Linearly Damped Rotation", "Uniform Angular Velocity"],
    "circular_motion": ["Uniform Angular Velocity", "Constant Angular Acceleration Torque", "Linearly Damped Rotation"],
}


def build_experiment_understanding(
    analysis: dict[str, Any],
    competition_res: dict[str, Any] | None = None,
    discovery_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Part 2 Automatic Experiment Understanding Report strictly from observed telemetry."""
    vmeta = analysis.get("video_metadata", {})
    scene = analysis.get("scene_understanding", {})
    cam = analysis.get("camera_motion_audit", {})
    trk_eval = analysis.get("tracking_evaluation", {})
    mc = analysis.get("motion_classification", {})
    traj = analysis.get("trajectory", {})
    pinf = analysis.get("parameter_inference", {})
    coll = analysis.get("collision_analysis", {})

    pred_cat = str(mc.get("predicted_category") or "unknown")
    cat_scores = mc.get("category_scores") or (
        {str(a["category"]): float(a["score"]) for a in mc.get("alternatives", [])}
        if mc.get("alternatives")
        else {pred_cat: float(mc.get("confidence") or 0.5)}
    )
    sorted_scores = sorted(cat_scores.items(), key=lambda kv: -float(kv[1]))
    top_cat, top_score = sorted_scores[0] if sorted_scores else ("unknown", 0.0)
    second_cat, second_score = sorted_scores[1] if len(sorted_scores) > 1 else ("unknown", 0.0)
    ambiguous = bool(
        mc.get("manual_confirmation_required")
        or mc.get("requires_confirmation")
        or mc.get("requires_manual_confirmation")
        or ((float(top_score) - float(second_score)) < 0.14)
    )

    metric_ok = bool(vmeta.get("is_calibrated")) and bool(traj.get("metric_units_available"))
    has_angular = "theta" in traj or ("theta1" in traj and "theta2" in traj)
    has_dual = "theta1" in traj and "theta2" in traj

    # Measurable vs Inferred vs Unavailable quantities
    directly_measured = ["frame_timestamps_s", "pixel_u_px", "pixel_v_px", "bounding_boxes_px"]
    if metric_ok:
        directly_measured.extend(["calibrated_x_m", "calibrated_y_m"])
    if len(analysis.get("object_tracks", [])) >= 2:
        directly_measured.append("multi_object_separation_px" if not metric_ok else "multi_object_separation_m")

    numerically_differentiated = ["vx_px_s", "vy_px_s", "ax_px_s2", "ay_px_s2"]
    if metric_ok:
        numerically_differentiated.extend(["vx_m_s", "vy_m_s", "ax_m_s2", "ay_m_s2"])
    if "theta" in traj:
        numerically_differentiated.extend(["theta_rad", "omega_rad_s", "alpha_rad_s2"])
    if has_dual:
        numerically_differentiated.extend(["theta1_rad", "theta2_rad", "omega1_rad_s", "omega2_rad_s"])

    estimated_inferred = list((pinf.get("estimated") or {}).keys())
    if coll.get("detected"):
        estimated_inferred.append("collision_impact_frames_and_restitution_e")

    unavailable: list[str] = ["out_of_plane_depth_z_m", "absolute_kinetic_potential_energy_J (mass m unmeasured)", "force_newtons (mass m unmeasured)"]
    if not metric_ok:
        unavailable.extend(["metric_positions_m", "metric_velocities_m_s", "gravity_g_m_s2", "spring_length_scale_m"])
    unavailable.extend(pinf.get("unavailable_without_calibration") or pinf.get("unavailable_until_calibrated") or [])

    # Missing information checklist
    missing_info: list[dict[str, str]] = []
    if not metric_ok:
        missing_info.append({
            "item": "Spatial Calibration (px/m, Reference Object, or 4-pt Homography)",
            "impact": "Blocks metric velocities (m/s), accelerations (m/s^2), gravity g, and rod length estimation.",
            "can_still_compute": "Pixel trajectories, angular theta(t)/omega(t), period, damping ratio, and dimensionless restitution e.",
        })
    missing_info.append({
        "item": "Object Mass (kg) & Rigid-Body Geometry",
        "impact": "Prevents converting stiffness-to-mass k/m into Newton/meter k, momentum into kg*m/s, or kinetic energy into Joules.",
        "can_still_compute": "Mass-normalized acceleration equations (ODEs per unit mass), natural frequency omega_n, and damping rate c/m.",
    })
    mov_count = int(scene.get("num_moving_objects") or len(analysis.get("object_tracks") or []) or (1 if vmeta.get("tracked_frames", 0) > 0 else 0))
    stat_count = int(scene.get("num_stationary_objects") or 0)
    cam_moving = bool(cam.get("is_camera_moving"))
    cam_rms = float(cam.get("camera_shake_rms_px") or 0.0)

    if cam_moving:
        missing_info.append({
            "item": "Stationary Camera / Tripod Lock",
            "impact": f"Camera motion detected ({cam_rms:.2f} px/frame RMS shift); background compensation enabled.",
            "can_still_compute": "Affine stabilization mitigates drift up to planar rotation/translation limits.",
        })
    if vmeta.get("fps_used", 30.0) < 25.0:
        missing_info.append({
            "item": "Higher Frame Rate (>= 30 fps)",
            "impact": "Low FPS increases finite-difference truncation error (O(dt^2)) during rapid accelerations or bounces.",
            "can_still_compute": "Position tracking and smoothed first derivatives remain interpretable with wider error bounds.",
        })
    if vmeta.get("lens_k1", 0.0) == 0.0:
        missing_info.append({
            "item": "Camera Intrinsic Distortion Coefficient (k1)",
            "impact": "Wide-angle barrel/pincushion distortion slightly curves straight trajectories near frame margins.",
            "can_still_compute": "Central-FOV tracks retain reliable first-order dynamics; k1 slider available in Calibration.",
        })

    # 8 Separate Diagnostic Confidence Scores (0..1 non-probabilistic diagnostics)
    det_rate = float(vmeta.get("detection_rate") or 0.0)
    mean_conf = float(vmeta.get("mean_confidence") or 0.0)
    cont_pct = float(trk_eval.get("continuity_pct") or 100.0) / 100.0
    bbox_stab = float(trk_eval.get("bbox_stability") or 0.8)
    outliers = int(trk_eval.get("outlier_jump_count") or 0)
    n_pts = int(vmeta.get("tracked_frames") or 0)

    cal_score = 0.0
    cal_evidence = "Uncalibrated pixel space only."
    cal_limit = "Requires 2-point ruler, reference object, or 4-pt planar homography."
    cal_src = str(vmeta.get("calibration_source") or "")
    if metric_ok:
        if "homography" in cal_src:
            h_err = float(vmeta.get("homography_reproj_rmse_m") or 0.01)
            cal_score = max(0.35, min(0.95, 0.92 - h_err * 2.0))
            cal_evidence = f"4-point planar homography active (reprojection RMSE {h_err:.4f} m)."
            cal_limit = "Assumes motion lies strictly on the calibrated plane (z=0)."
        elif "2-point" in cal_src or "reference_object" in cal_src:
            cal_score = 0.78
            cal_evidence = f"{cal_src}: {float(vmeta.get('pixels_per_meter') or 0):.2f} px/m."
            cal_limit = "Single isotropic scale assumes zero perspective tilt outside calibrated depth plane."
        else:
            cal_score = 0.65
            cal_evidence = f"Scale factor supplied ({float(vmeta.get('pixels_per_meter') or 0):.2f} px/m)."
            cal_limit = "Verify pixels/meter against an in-plane physical reference."

    px_unc = (pinf.get("uncertainty") or {}).get("position_rmse_px")
    smooth_penalty = min(0.35, float(px_unc or 0.5) * 0.04) + min(0.25, outliers * 0.03)
    recon_score = round(max(0.2, min(0.96, 0.92 - smooth_penalty)), 3)

    param_ok = bool(estimated_inferred) and (metric_ok or has_angular or pred_cat == "collision_bouncing")
    param_score = round(0.76 if (metric_ok and estimated_inferred) else (0.58 if param_ok else 0.18), 3)

    eq_score: float | None = None
    eq_status = "pending_discovery"
    eq_evidence = "Run Stage 5 (AI Equation Discovery & Model Competition) to evaluate governing equations."
    eq_limit = "Sparse regression sensitive to derivative noise and frame count."
    if discovery_res and discovery_res.get("pcamd_v2"):
        p_sum = discovery_res["pcamd_v2"].get("selected_summary", {})
        val_nrmse = _safe_float(p_sum.get("val_rollout_nrmse")) or _safe_float(p_sum.get("train_rollout_rmse")) or 0.2
        eq_score = round(max(0.15, min(0.95, 1.0 / (1.0 + val_nrmse))), 3)
        eq_status = "evaluated"
        eq_evidence = f"PCAMD 2.0 discovered {p_sum.get('active_terms')} active terms (cons={p_sum.get('physical_consistency_score')})."
    elif competition_res and competition_res.get("best_model"):
        bnrmse = float(competition_res["best_model"].get("val_nrmse") or 0.3)
        eq_score = round(max(0.15, min(0.95, 1.0 / (1.0 + bnrmse))), 3)
        eq_status = "evaluated"
        eq_evidence = f"Best competition model '{competition_res['best_model'].get('label')}' achieved Val NRMSE={bnrmse:.3f}."

    val_score: float | None = None
    val_status = "pending_discovery"
    val_evidence = "Pending numerical replay & independent conservation/residual audit."
    if discovery_res and discovery_res.get("validation"):
        vres = discovery_res["validation"]
        ost = str(vres.get("overall_status") or "warning").lower()
        val_score = 0.90 if ost == "pass" else (0.62 if ost == "warning" else 0.25)
        val_status = "evaluated"
        val_evidence = f"Validation status: {ost.upper()} across {len(vres.get('checks', []))} physics checks."
    elif competition_res and competition_res.get("best_model"):
        pcons = float(competition_res["best_model"].get("physical_consistency") or 0.8)
        val_score = round(pcons, 3)
        val_status = "evaluated"
        val_evidence = f"Chronological 30% holdout consistency score={pcons:.2f}."

    diagnostics = [
        {
            "stage": "object_detection",
            "label": "Scene & Object Detection",
            "diagnostic_score": round(min(0.96, 0.55 + 0.35 * min(1.0, float(mov_count > 0)) * mean_conf), 3),
            "status": "evaluated",
            "evidence": f"Detected {mov_count} moving object(s) and {stat_count} stationary zone(s).",
            "limitation": "Heuristic foreground/optical-flow segmentation; textureless or rapid motion-blur frames lower precision.",
        },
        {
            "stage": "object_tracking",
            "label": "Temporal Object Tracking",
            "diagnostic_score": round(max(0.1, min(0.98, 0.45 * det_rate + 0.35 * mean_conf + 0.20 * min(cont_pct, bbox_stab))), 3),
            "status": "evaluated",
            "evidence": f"{vmeta.get('tracked_frames')}/{vmeta.get('total_frames_read')} frames tracked (continuity {cont_pct:.0%}, bbox stability {bbox_stab:.2f}).",
            "limitation": "2D image-plane tracking; heavy occlusion or scale change >2x relies on Kalman coasting / template re-ID.",
        },
        {
            "stage": "motion_classification",
            "label": "Motion Identification",
            "diagnostic_score": round(float(mc.get("confidence") or 0.0), 3),
            "status": "evaluated",
            "evidence": f"Predicted '{pred_cat}' (2nd: '{second_cat}' at {float(second_score):.0%})." + (f" Reason: {(mc.get('evidence') or [''])[0]}"),
            "limitation": "Diagnostic geometric/spectral score, NOT a statistically calibrated probability. Confirm visually if ambiguous.",
        },
        {
            "stage": "calibration",
            "label": "Spatial Calibration",
            "diagnostic_score": round(cal_score, 3),
            "status": "evaluated" if metric_ok else "warning",
            "evidence": cal_evidence,
            "limitation": cal_limit,
        },
        {
            "stage": "motion_reconstruction",
            "label": "Kinematics Reconstruction",
            "diagnostic_score": recon_score,
            "status": "evaluated" if n_pts >= 15 else "warning",
            "evidence": f"Reconstructed {n_pts} samples via {vmeta.get('smoothing_method', 'savgol')}; {outliers} MAD velocity outlier(s) flagged.",
            "limitation": "Numerical second derivatives amplify quantization noise proportionally to 1/dt^2.",
        },
        {
            "stage": "parameter_estimation",
            "label": "Physical Parameter Inference",
            "diagnostic_score": param_score,
            "status": "evaluated" if param_ok else "warning",
            "evidence": f"Estimated {len(estimated_inferred)} quantity key(s): {', '.join(estimated_inferred[:5]) or 'none'}.",
            "limitation": "Parameters reflect mass-normalized quantities unless object mass & calibration scale are provided.",
        },
        {
            "stage": "equation_identification",
            "label": "Equation Identification",
            "diagnostic_score": eq_score,
            "status": eq_status,
            "evidence": eq_evidence,
            "limitation": eq_limit,
        },
        {
            "stage": "model_validation",
            "label": "Physical Model Validation",
            "diagnostic_score": val_score,
            "status": val_status,
            "evidence": val_evidence,
            "limitation": "Cannot test energy/momentum conservation in absolute Joules without known mass m.",
        },
    ]

    return {
        "understanding_summary": (
            f"Observed {mov_count} moving object(s) over {vmeta.get('duration_s', 0):.2f}s "
            f"({n_pts} tracked frames). Primary hypothesis: '{pred_cat.replace('_', ' ')}' "
            f"(diagnostic index {float(top_score):.0%}"
            + (f", runner-up '{second_cat.replace('_', ' ')}' {float(second_score):.0%}" if second_score > 0.08 else "")
            + ")."
        ),
        "scene": {
            "moving_object_count": mov_count,
            "stationary_region_count": stat_count,
            "moving_objects": scene.get("moving_objects", []),
            "stationary_elements": scene.get("stationary_objects", []),
            "camera_motion": cam,
            "collision_detected": bool(coll.get("detected")),
        },
        "motion_hypotheses": [
            {
                "category": cat,
                "label": cat.replace("_", " ").title(),
                "diagnostic_score": round(float(sc), 4),
            }
            for cat, sc in sorted_scores[:5]
        ],
        "predicted_category": pred_cat,
        "requires_manual_confirmation": ambiguous,
        "quantities": {
            "directly_measured": directly_measured,
            "numerically_differentiated": numerically_differentiated,
            "estimated_or_inferred": estimated_inferred,
            "unavailable": unavailable,
        },
        "candidate_physical_laws": _LAW_CATALOG.get(pred_cat, _LAW_CATALOG["unknown"]),
        "candidate_mathematical_models": _MODEL_CANDIDATE_MAP.get(
            pred_cat,
            ["General Kinematic Acceleration Model", "Data-Driven SINDy / PCAMD 2.0 Sparse ODE"],
        ),
        "missing_information": missing_info,
        "diagnostic_confidences": diagnostics,
        "confidence_disclaimer": (
            "All confidence indices are heuristic diagnostic metrics (0.00-1.00) derived from visual continuity, "
            "SNR, calibration geometry, and holdout residuals; they are NOT calibrated Bayesian probabilities."
        ),
        "proposed_strategy": {
            "recommended_tracker": vmeta.get("tracker_method"),
            "calibration_state": "metric_calibrated" if metric_ok else "pixel_or_angular_only",
            "recommended_smoothing": vmeta.get("smoothing_method", "savgol"),
            "recommended_action": (
                "Proceed to Stage 5 (Model Competition & PCAMD 2.0 Discovery)."
                if (metric_ok or has_angular or pred_cat == "collision_bouncing")
                else "Apply 2-Point Ruler, Reference Object, or 4-Point Homography calibration in Stage 3 before extracting metric ODEs."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Part 7: Intelligent Physics Model Competition (Chronological 70/30 Holdout)
# ---------------------------------------------------------------------------


def _eval_candidate(
    model_id: str,
    label: str,
    eq_text: str,
    eq_latex: str,
    k_params: int,
    y_train_true: np.ndarray,
    y_train_pred: np.ndarray,
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    params_dict: dict[str, float],
    std_errs: list[float | None],
    phys_consistent: bool,
    phys_note: str,
) -> dict[str, Any]:
    tr_err = np.asarray(y_train_pred - y_train_true, dtype=float)
    va_err = np.asarray(y_val_pred - y_val_true, dtype=float)
    train_rmse = float(np.sqrt(np.mean(tr_err**2)))
    val_rmse = float(np.sqrt(np.mean(va_err**2)))
    val_mae = float(np.mean(np.abs(va_err)))
    scale = max(float(np.std(y_val_true)), 1e-4)
    val_nrmse = float(val_rmse / scale)
    rss_val = float(np.sum(va_err**2))
    aicc, bic = _aicc_bic(va_err.size, rss_val, k_params)
    autocorr = _lag1_autocorr(va_err.mean(axis=1) if va_err.ndim == 2 else va_err)
    return {
        "model_id": model_id,
        "label": label,
        "equation_text": eq_text,
        "equation_latex": eq_latex,
        "num_params": k_params,
        "estimated_params": {pk: float(pv) for pk, pv in params_dict.items()},
        "param_std_errors": {pk: se for pk, se in zip(params_dict.keys(), std_errs)},
        "train_rmse": train_rmse,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "val_nrmse": val_nrmse,
        "aicc": aicc,
        "bic": bic,
        "residual_autocorr": autocorr,
        "physical_consistency": 1.0 if phys_consistent else 0.25,
        "physical_note": phys_note,
        "verdict": "candidate",
        "reason": "",
    }


def _score_and_select(models: list[dict[str, Any]], units: str) -> dict[str, Any]:
    if not models:
        return {"models": [], "best_model": None, "summary": "Insufficient samples for model competition."}
    for m in models:
        # Composite evidence score: unseen validation NRMSE + complexity regularization + physical penalty
        phys_pen = 0.0 if m["physical_consistency"] >= 0.8 else 5.0
        m["_rank_score"] = m["val_nrmse"] + 0.015 * m["num_params"] + 0.08 * max(0.0, abs(m["residual_autocorr"]) - 0.5) + phys_pen
    models.sort(key=lambda x: x["_rank_score"])
    best = models[0]
    best["verdict"] = "accepted"
    best["reason"] = (
        f"Accepted: Lowest unseen chronological holdout error (Val RMSE={best['val_rmse']:.4g} {units}, "
        f"Val NRMSE={best['val_nrmse']:.3f}, AICc={best['aicc']:.1f}) with physically consistent parameters."
    )
    for m in models[1:]:
        m["verdict"] = "rejected"
        if m["physical_consistency"] < 0.8:
            m["reason"] = f"Rejected: Physical consistency violation ({m['physical_note']})."
        elif m["val_rmse"] > best["val_rmse"] * 1.05:
            m["reason"] = f"Rejected: Higher unseen-data error (Val RMSE={m['val_rmse']:.4g} vs {best['val_rmse']:.4g} {units})."
        elif m["aicc"] > best["aicc"]:
            m["reason"] = f"Rejected by Occam/AICc (AICc={m['aicc']:.1f} vs {best['aicc']:.1f}): extra terms did not improve holdout generalization."
        else:
            m["reason"] = f"Rejected: Narrowly outperformed on composite holdout NRMSE + complexity ({m['val_nrmse']:.3f} vs {best['val_nrmse']:.3f})."
    for m in models:
        m.pop("_rank_score", None)
    return {
        "models": models,
        "best_model": best,
        "units": units,
        "split_protocol": "Chronological 70% parameter fitting / 30% strictly unseen holdout evaluation",
        "summary": (
            f"Evaluated {len(models)} competing models on unseen 30% holdout; selected '{best['label']}' "
            f"(Val RMSE={best['val_rmse']:.4g} {units}, AICc={best['aicc']:.1f})."
        ),
    }


def run_model_competition(
    traj: dict[str, Any],
    motion_category: str,
    is_calibrated: bool,
    collision_analysis: dict[str, Any] | None = None,
    system_id_hint: str | None = None,
) -> dict[str, Any]:
    """Compete multiple physically plausible ODE models on a chronological 70/30 split."""
    t_arr = np.asarray(traj.get("time") or [], dtype=float)
    n = len(t_arr)
    if n < 18:
        return {"models": [], "best_model": None, "summary": "At least 18 frames needed for 70/30 chronological competition."}

    n_tr = max(12, int(round(0.70 * n)))
    if n - n_tr < 5:
        n_tr = n - 5
    t_tr, t_va = t_arr[:n_tr], t_arr[n_tr:]
    cat = (system_id_hint or motion_category or "unknown").lower().strip()
    candidates: list[dict[str, Any]] = []

    # 1. Projectile competition
    if cat == "projectile" and is_calibrated and "x" in traj and "y" in traj:
        x_all = np.asarray(traj["x"], dtype=float)
        y_all = np.asarray(traj["y"], dtype=float)
        y_tr = np.column_stack([x_all[:n_tr], y_all[:n_tr]])
        y_va = np.column_stack([x_all[n_tr:], y_all[n_tr:]])
        t0 = float(t_arr[0])
        tau_tr = t_tr - t0
        tau_va = t_va - t0
        vx_est0 = float((x_all[min(3, n_tr - 1)] - x_all[0]) / max(float(t_arr[min(3, n_tr - 1)] - t_arr[0]), 1e-3))
        vy_est0 = float((y_all[min(3, n_tr - 1)] - y_all[0]) / max(float(t_arr[min(3, n_tr - 1)] - t_arr[0]), 1e-3))

        # Model A: Ideal projectile (g = 9.81 fixed)
        def _res_ideal_981(p: np.ndarray) -> np.ndarray:
            xp = p[0] + p[2] * tau_tr
            yp = p[1] + p[3] * tau_tr - 0.5 * 9.81 * (tau_tr**2)
            return np.concatenate([xp - x_all[:n_tr], yp - y_all[:n_tr]])

        r1 = least_squares(_res_ideal_981, np.array([x_all[0], y_all[0], vx_est0, vy_est0]))
        p1 = r1.x
        tr1 = np.column_stack([p1[0] + p1[2] * tau_tr, p1[1] + p1[3] * tau_tr - 0.5 * 9.81 * tau_tr**2])
        va1 = np.column_stack([p1[0] + p1[2] * tau_va, p1[1] + p1[3] * tau_va - 0.5 * 9.81 * tau_va**2])
        se1 = _param_std_errors(r1.jac, r1.fun, 4)
        c1_e = _eval_candidate(
            "ideal_projectile_g981", "Ideal Projectile (Fixed g = 9.81 m/s^2)",
            "x_ddot = 0,  y_ddot = -9.81", r"\ddot{x} = 0, \quad \ddot{y} = -9.81\,\mathrm{m/s^2}",
            4, y_tr, tr1, y_va, va1,
            {"x0": p1[0], "y0": p1[1], "vx0": p1[2], "vy0": p1[3]}, se1,
            True, "Standard Earth gravity prior applied (no drag).",
        )
        c1_e["pred_y_series"] = np.concatenate([tr1[:, 1], va1[:, 1]]).tolist()
        candidates.append(c1_e)

        # Model B: Ideal projectile (free fitted g)
        def _res_ideal_free(p: np.ndarray) -> np.ndarray:
            xp = p[0] + p[2] * tau_tr
            yp = p[1] + p[3] * tau_tr - 0.5 * p[4] * (tau_tr**2)
            return np.concatenate([xp - x_all[:n_tr], yp - y_all[:n_tr]])

        r2 = least_squares(_res_ideal_free, np.array([x_all[0], y_all[0], vx_est0, vy_est0, 9.81]), bounds=([-np.inf, -np.inf, -np.inf, -np.inf, 0.1], [np.inf, np.inf, np.inf, np.inf, 30.0]))
        p2 = r2.x
        tr2 = np.column_stack([p2[0] + p2[2] * tau_tr, p2[1] + p2[3] * tau_tr - 0.5 * p2[4] * tau_tr**2])
        va2 = np.column_stack([p2[0] + p2[2] * tau_va, p2[1] + p2[3] * tau_va - 0.5 * p2[4] * tau_va**2])
        se2 = _param_std_errors(r2.jac, r2.fun, 5)
        c2_e = _eval_candidate(
            "ideal_projectile_fitted_g", "Ideal Projectile (Fitted g)",
            f"x_ddot = 0,  y_ddot = -{p2[4]:.4f}", rf"\ddot{{x}} = 0, \quad \ddot{{y}} = -{p2[4]:.3f}\,\mathrm{{m/s^2}}",
            5, y_tr, tr2, y_va, va2,
            {"x0": p2[0], "y0": p2[1], "vx0": p2[2], "vy0": p2[3], "g": p2[4]}, se2,
            0.5 <= p2[4] <= 25.0, f"Fitted g={p2[4]:.3f} m/s^2 (calibration-dependent).",
        )
        c2_e["pred_y_series"] = np.concatenate([tr2[:, 1], va2[:, 1]]).tolist()
        candidates.append(c2_e)

        # Model C: Linear aerodynamic drag (closed-form integration)
        def _lin_drag_xy(p: np.ndarray, tau: np.ndarray) -> np.ndarray:
            x0, y0, vx0, vy0, g_v, gam = p
            if gam < 1e-4:
                return np.column_stack([x0 + vx0 * tau, y0 + vy0 * tau - 0.5 * g_v * tau**2])
            e = 1.0 - np.exp(-gam * tau)
            xp = x0 + (vx0 / gam) * e
            yp = y0 + ((vy0 + g_v / gam) / gam) * e - (g_v / gam) * tau
            return np.column_stack([xp, yp])

        r3 = least_squares(
            lambda p: (_lin_drag_xy(p, tau_tr) - y_tr).ravel(),
            np.array([p2[0], p2[1], p2[2], p2[3], p2[4], 0.05]),
            bounds=([-np.inf, -np.inf, -np.inf, -np.inf, 0.1, 0.0], [np.inf, np.inf, np.inf, np.inf, 30.0, 10.0]),
        )
        p3 = r3.x
        tr3, va3 = _lin_drag_xy(p3, tau_tr), _lin_drag_xy(p3, tau_va)
        c3_e = _eval_candidate(
            "projectile_linear_drag", "Linear Aerodynamic Drag",
            f"x_ddot = -{p3[5]:.4f}*vx,  y_ddot = -{p3[4]:.4f} - {p3[5]:.4f}*vy",
            rf"\ddot{{x}} = -{p3[5]:.3f}\dot{{x}}, \quad \ddot{{y}} = -{p3[4]:.3f} - {p3[5]:.3f}\dot{{y}}",
            6, y_tr, tr3, y_va, va3,
            {"x0": p3[0], "y0": p3[1], "vx0": p3[2], "vy0": p3[3], "g": p3[4], "gamma": p3[5]},
            _param_std_errors(r3.jac, r3.fun, 6),
            p3[5] >= 0.0 and 0.5 <= p3[4] <= 25.0, f"Linear damping rate gamma={p3[5]:.4f} s^-1 >= 0.",
        )
        c3_e["pred_y_series"] = np.concatenate([tr3[:, 1], va3[:, 1]]).tolist()
        candidates.append(c3_e)

        # Model D: Quadratic aerodynamic drag via bounded RK45 rollout
        def _quad_roll(p: np.ndarray, tau: np.ndarray) -> np.ndarray:
            x0, y0, vx0, vy0, g_v, kappa = p
            def rhs(_s: float, st: np.ndarray) -> list[float]:
                if abs(st[2]) > 300.0 or abs(st[3]) > 300.0:
                    return [0.0, 0.0, 0.0, 0.0]
                spd = math.hypot(st[2], st[3])
                return [st[2], st[3], -kappa * spd * st[2], -g_v - kappa * spd * st[3]]
            sol = solve_ivp(rhs, (0.0, float(tau[-1])), [x0, y0, vx0, vy0], method="RK23", t_eval=tau, rtol=1e-4, atol=1e-6)
            if not sol.success or sol.y.shape[1] != len(tau):
                return np.full((len(tau), 2), 1e3)
            return sol.y[:2].T

        r4 = least_squares(
            lambda p: (_quad_roll(p, tau_tr) - y_tr).ravel(),
            np.array([p2[0], p2[1], p2[2], p2[3], p2[4], 0.01]),
            bounds=([-np.inf, -np.inf, -np.inf, -np.inf, 0.1, 0.0], [np.inf, np.inf, np.inf, np.inf, 30.0, 2.0]),
            max_nfev=18,
            diff_step=1e-3,
        )
        p4 = r4.x
        tr4, va4 = _quad_roll(p4, tau_tr), _quad_roll(p4, tau_va)
        c4_e = _eval_candidate(
            "projectile_quadratic_drag", "Quadratic Aerodynamic Drag",
            f"a = -{p4[5]:.4f}*|v|*v - {p4[4]:.4f}*j_hat",
            rf"\ddot{{\mathbf{{r}}}} = -{p4[5]:.4f}\|\mathbf{{v}}\|\mathbf{{v}} - {p4[4]:.3f}\hat{{j}}",
            6, y_tr, tr4, y_va, va4,
            {"x0": p4[0], "y0": p4[1], "vx0": p4[2], "vy0": p4[3], "g": p4[4], "kappa_drag": p4[5]},
            _param_std_errors(r4.jac, r4.fun, 6),
            p4[5] >= 0.0 and 0.5 <= p4[4] <= 25.0, f"Quadratic drag kappa={p4[5]:.4f} m^-1 >= 0.",
        )
        c4_e["pred_y_series"] = np.concatenate([tr4[:, 1], va4[:, 1]]).tolist()
        candidates.append(c4_e)
        return _score_and_select(candidates, "m")

    # 2. Oscillatory & Pendulum competition (theta in rad OR centered x in m)
    q_name: str | None = None
    q_unit = "rad"
    q_all: np.ndarray | None = None
    v_all: np.ndarray | None = None
    if "theta" in traj and cat in ("simple_pendulum", "pendulum", "nonlinear_motion", "coupled_oscillation"):
        q_name, q_unit = "theta", "rad"
        q_all = np.asarray(traj["theta"], dtype=float)
        v_all = np.asarray(traj.get("omega") or np.gradient(q_all, t_arr), dtype=float)
    elif is_calibrated and "x" in traj and "y" in traj and cat in ("spring_mass", "damped_oscillation", "damped_spring_mass", "oscillator", "nonlinear_motion"):
        x_raw = np.asarray(traj["x"], dtype=float)
        y_raw = np.asarray(traj["y"], dtype=float)
        if np.ptp(y_raw) > 1.5 * np.ptp(x_raw):
            coords = np.column_stack([x_raw - np.mean(x_raw), y_raw - np.mean(y_raw)])
            _, evecs = np.linalg.eigh(np.cov(coords.T))
            ax = evecs[:, -1]
            q_all = coords @ ax
            v_all = np.column_stack([traj["vx"], traj["vy"]]) @ ax
        else:
            q_all = x_raw - float(np.mean(x_raw))
            v_all = np.asarray(traj.get("vx") or np.gradient(q_all, t_arr), dtype=float)
        q_name, q_unit = "x", "m"

    if q_all is not None and v_all is not None and np.std(q_all) > 1e-4:
        q_tr, q_va = q_all[:n_tr], q_all[n_tr:]
        tau_all = t_arr - float(t_arr[0])
        tau_tr, tau_va = tau_all[:n_tr], tau_all[n_tr:]
        # Initial frequency guess via FFT
        dt_m = float(np.median(np.diff(t_arr)))
        fft_mag = np.abs(np.fft.rfft(q_all - np.mean(q_all)))
        freqs = np.fft.rfftfreq(n, d=max(dt_m, 1e-4))
        w0_guess = float(2.0 * math.pi * freqs[int(np.argmax(fft_mag[1:]) + 1)]) if len(fft_mag) > 2 else 3.0
        w0_guess = float(np.clip(w0_guess, 0.3, 40.0))

        # Model 1: Linear Simple Harmonic Oscillator
        def _sho(p: np.ndarray, tau: np.ndarray) -> np.ndarray:
            return p[0] * np.cos(p[2] * tau) + (p[1] / max(p[2], 1e-3)) * np.sin(p[2] * tau)

        r_sho = least_squares(lambda p: _sho(p, tau_tr) - q_tr, np.array([q_all[0], v_all[0], w0_guess]), bounds=([-np.inf, -np.inf, 0.1], [np.inf, np.inf, 60.0]))
        psho = r_sho.x
        tr_sho, va_sho = _sho(psho, tau_tr), _sho(psho, tau_va)
        c_sho = _eval_candidate(
            "simple_harmonic", "Simple Harmonic Oscillator (SHO)",
            f"{q_name}_ddot = -{psho[2]**2:.4f}*{q_name}",
            rf"\ddot{{{q_name}}} = -{psho[2]**2:.3f}{q_name}",
            3, q_tr, tr_sho, q_va, va_sho,
            {f"{q_name}0": psho[0], "v0": psho[1], "omega_0": psho[2]}, _param_std_errors(r_sho.jac, r_sho.fun, 3),
            psho[2] > 0.0, f"Conservative restoring law with omega_0={psho[2]:.3f} rad/s.",
        )
        c_sho["pred_y_series"] = np.concatenate([tr_sho, va_sho]).tolist()
        candidates.append(c_sho)

        # Model 2: Viscous Damped Harmonic Oscillator (Exact Closed-Form)
        def _dho(p: np.ndarray, tau: np.ndarray) -> np.ndarray:
            q0, v0, w0, gam = p
            alpha = 0.5 * gam
            disc = (alpha ** 2) - (w0 ** 2)
            if disc < -1e-7:
                wd = math.sqrt(-disc)
                return np.exp(-alpha * tau) * (q0 * np.cos(wd * tau) + ((v0 + alpha * q0) / wd) * np.sin(wd * tau))
            if disc <= 1e-7:
                return np.exp(-alpha * tau) * (q0 + (v0 + alpha * q0) * tau)
            s = math.sqrt(disc)
            r1, r2 = -alpha + s, -alpha - s
            c1 = (v0 - r2 * q0) / (2.0 * s)
            c2 = q0 - c1
            return c1 * np.exp(r1 * tau) + c2 * np.exp(r2 * tau)

        r_dho = least_squares(
            lambda p: _dho(p, tau_tr) - q_tr,
            np.array([psho[0], psho[1], psho[2], 0.05]),
            bounds=([-np.inf, -np.inf, 0.1, 0.0], [np.inf, np.inf, 60.0, 20.0]),
            max_nfev=45,
        )
        pdho = r_dho.x
        tr_dho, va_dho = _dho(pdho, tau_tr), _dho(pdho, tau_va)
        c_dho = _eval_candidate(
            "damped_harmonic", "Viscous Damped Oscillator (DHO)",
            f"{q_name}_ddot = -{pdho[2]**2:.4f}*{q_name} - {pdho[3]:.4f}*{q_name}_dot",
            rf"\ddot{{{q_name}}} = -{pdho[2]**2:.3f}{q_name} - {pdho[3]:.3f}\dot{{{q_name}}}",
            4, q_tr, tr_dho, q_va, va_dho,
            {f"{q_name}0": pdho[0], "v0": pdho[1], "omega_0": pdho[2], "c_over_m": pdho[3]},
            _param_std_errors(r_dho.jac, r_dho.fun, 4),
            pdho[3] >= 0.0 and pdho[2] > 0.0, f"Physical positive damping c/m={pdho[3]:.4f} s^-1 >= 0.",
        )
        c_dho["pred_y_series"] = np.concatenate([tr_dho, va_dho]).tolist()
        candidates.append(c_dho)

        # Model 3: Nonlinear sin(theta) OR Duffing x^3 (blowup-safe bounded RK23)
        use_sin = (q_name == "theta")
        q_amp_lim = max(12.0, 8.0 * float(np.max(np.abs(q_tr))))
        def _nonlin(p: np.ndarray, tau: np.ndarray) -> np.ndarray:
            q0, v0, w0, gam, extra = p
            def rhs(_s: float, st: np.ndarray) -> list[float]:
                if abs(st[0]) > q_amp_lim or abs(st[1]) > 500.0:
                    return [0.0, 0.0]
                restore = (w0**2) * math.sin(st[0]) if use_sin else ((w0**2) * st[0] + extra * (st[0] ** 3))
                return [st[1], -restore - gam * st[1]]
            sol = solve_ivp(rhs, (0.0, float(tau[-1])), [q0, v0], method="RK23", t_eval=tau, rtol=1e-4, atol=1e-6)
            return sol.y[0] if (sol.success and sol.y.shape[1] == len(tau)) else np.full_like(tau, 1e3)

        r_nl = least_squares(
            lambda p: _nonlin(p, tau_tr) - q_tr,
            np.array([pdho[0], pdho[1], pdho[2], pdho[3], 0.0 if use_sin else 0.05]),
            bounds=([-np.inf, -np.inf, 0.1, 0.0, -15.0], [np.inf, np.inf, 60.0, 20.0, 15.0]),
            max_nfev=18,
            diff_step=1e-3,
        )
        pnl = r_nl.x
        if use_sin:
            nl_lbl = "Nonlinear Pendulum + Viscous Damping"
            nl_txt = f"theta_ddot = -{pnl[2]**2:.4f}*sin(theta) - {pnl[3]:.4f}*omega"
            nl_tex = rf"\ddot{{\theta}} = -{pnl[2]**2:.3f}\sin(\theta) - {pnl[3]:.3f}\dot{{\theta}}"
            nl_params = {"theta0": pnl[0], "omega0": pnl[1], "g_over_l": pnl[2] ** 2, "gamma": pnl[3]}
            nl_k = 4
        else:
            nl_lbl = "Duffing Nonlinear + Damped Oscillator"
            nl_txt = f"x_ddot = -{pnl[2]**2:.4f}*x - {pnl[4]:.4f}*x^3 - {pnl[3]:.4f}*vx"
            nl_tex = rf"\ddot{{x}} = -{pnl[2]**2:.3f}x - {pnl[4]:.3f}x^3 - {pnl[3]:.3f}\dot{{x}}"
            nl_params = {"x0": pnl[0], "v0": pnl[1], "k_over_m": pnl[2] ** 2, "c_over_m": pnl[3], "beta_duffing": pnl[4]}
            nl_k = 5
        tr_nl, va_nl = _nonlin(pnl, tau_tr), _nonlin(pnl, tau_va)
        c_nl = _eval_candidate(
            "nonlinear_oscillator", nl_lbl, nl_txt, nl_tex, nl_k,
            q_tr, tr_nl, q_va, va_nl,
            nl_params, _param_std_errors(r_nl.jac, r_nl.fun, nl_k)[:nl_k],
            pnl[3] >= 0.0 and pnl[2] > 0.0, f"Nonlinear restoring force with non-negative damping ({pnl[3]:.4f} s^-1).",
        )
        c_nl["pred_y_series"] = np.concatenate([tr_nl, va_nl]).tolist()
        candidates.append(c_nl)
        return _score_and_select(candidates, q_unit)

    # 3. Rotational / Circular
    if cat in ("rotational_motion", "circular_motion", "rotating_rigid_body") and "theta" in traj:
        th = np.asarray(traj["theta"], dtype=float)
        tau_tr = t_tr - float(t_arr[0])
        tau_va = t_va - float(t_arr[0])
        th_tr, th_va = th[:n_tr], th[n_tr:]
        # Constant omega
        c1 = np.polyfit(tau_tr, th_tr, 1)
        tr_r1, va_r1 = np.polyval(c1, tau_tr), np.polyval(c1, tau_va)
        c_r1 = _eval_candidate(
            "uniform_rotation", "Uniform Angular Velocity",
            f"omega = {c1[0]:.4f} rad/s", rf"\dot{{\theta}} = {c1[0]:.3f}\,\mathrm{{rad/s}}",
            2, th_tr, tr_r1, th_va, va_r1,
            {"omega0": c1[0], "theta0": c1[1]}, [None, None],
            True, "Net external torque zero.",
        )
        c_r1["pred_y_series"] = np.concatenate([tr_r1, va_r1]).tolist()
        candidates.append(c_r1)
        # Constant angular acceleration (torque / I)
        c2 = np.polyfit(tau_tr, th_tr, 2)
        tr_r2, va_r2 = np.polyval(c2, tau_tr), np.polyval(c2, tau_va)
        c_r2 = _eval_candidate(
            "constant_torque", "Constant Net Torque (Constant alpha)",
            f"theta_ddot = {2*c2[0]:.4f} rad/s^2", rf"\ddot{{\theta}} = {2*c2[0]:.3f}\,\mathrm{{rad/s^2}}",
            3, th_tr, tr_r2, th_va, va_r2,
            {"alpha": 2 * c2[0], "omega0": c2[1], "theta0": c2[2]}, [None, None, None],
            True, "Uniform angular acceleration torque law.",
        )
        c_r2["pred_y_series"] = np.concatenate([tr_r2, va_r2]).tolist()
        candidates.append(c_r2)
        return _score_and_select(candidates, "rad")

    # 4. Collision / Bouncing vs smooth baseline
    if cat == "collision_bouncing" or (collision_analysis and collision_analysis.get("detected")):
        is_horiz_impact = (collision_analysis or {}).get("collision_type") == "object_object_collision"
        if is_horiz_impact:
            u_key = "x" if (is_calibrated and "x" in traj) else "pixel_u"
            unit_u = "m" if u_key == "x" else "px"
            z_all = np.asarray(traj[u_key], dtype=float)
            z_tr, z_va = z_all[:n_tr], z_all[n_tr:]
            p_lin = np.polyfit(t_tr, z_tr, 1)
            tr_l, va_l = np.polyval(p_lin, t_tr), np.polyval(p_lin, t_va)
            c_l = _eval_candidate(
                "smooth_linear_baseline", "Continuous Inertial Motion (Ignores Impact)",
                f"{u_key}(t) = smooth linear (no collision impulse)", rf"{u_key}(t) \approx v_0 t + x_0",
                2, z_tr, tr_l, z_va, va_l, {"vx": p_lin[0], "x0": p_lin[1]}, [None, None],
                False, "Fails to capture velocity discontinuity across object-object collision.",
            )
            c_l["pred_y_series"] = np.concatenate([tr_l, va_l]).tolist()
            candidates.append(c_l)
            raw_events = (collision_analysis or {}).get("events", [])
            ev_frames = [int(ev.get("impact_frame", ev.get("frame_index"))) for ev in raw_events if ("impact_frame" in ev or "frame_index" in ev)]
            f_idx = np.asarray(traj.get("frame_indices") or list(range(n)), dtype=int)
            imp_pos = sorted(set(p for p in [int(np.argmin(np.abs(f_idx - bf))) for bf in ev_frames] if 3 < p < n_tr - 3))
            if imp_pos:
                p_imp = imp_pos[0]
                c_pre = np.polyfit(t_tr[:p_imp], z_tr[:p_imp], 1)
                c_post = np.polyfit(t_tr[p_imp:], z_tr[p_imp:], 1)
                pred_tr = np.concatenate([np.polyval(c_pre, t_tr[:p_imp]), np.polyval(c_post, t_tr[p_imp:])])
                pred_va = np.polyval(c_post, t_va)
                e_val = float((collision_analysis or {}).get("mean_restitution_e") or 0.85)
                c_imp = _eval_candidate(
                    "piecewise_inelastic_bounce", "Piecewise Pre/Post Collision Impulse Law",
                    f"v_pre={c_pre[0]:.3f}, v_post={c_post[0]:.3f} {unit_u}/s (e={e_val:.3f})",
                    rf"v_1^- = {c_pre[0]:.3f},\; v_1^+ = {c_post[0]:.3f}\;(e={e_val:.3f})",
                    4, z_tr, pred_tr, z_va, pred_va,
                    {"v_pre": c_pre[0], "v_post": c_post[0], "restitution_e": e_val}, [None, None, None],
                    0.0 <= e_val <= 1.05, f"Captures two-body velocity exchange with restitution e={e_val:.3f}.",
                )
                c_imp["pred_y_series"] = np.concatenate([pred_tr, pred_va]).tolist()
                candidates.append(c_imp)
            return _score_and_select(candidates, unit_u)

        u_key = "y" if (is_calibrated and "y" in traj) else "pixel_v"
        unit_u = "m" if u_key == "y" else "px"
        z_all = np.asarray(traj[u_key], dtype=float)
        z_tr, z_va = z_all[:n_tr], z_all[n_tr:]
        # Smooth quadratic baseline on whole training segment (fails across bounces!)
        p_sm = np.polyfit(t_tr, z_tr, 2)
        tr_sm, va_sm = np.polyval(p_sm, t_tr), np.polyval(p_sm, t_va)
        c_sm = _eval_candidate(
            "smooth_polynomial_baseline", "Global Smooth Ballistic (Ignores Impacts)",
            f"{u_key}(t) = smooth quadratic (ignores impulse)", rf"{u_key}(t) \approx a t^2 + b t + c",
            3, z_tr, tr_sm, z_va, va_sm,
            {"a_quad": p_sm[0], "b_lin": p_sm[1], "c0": p_sm[2]}, [None, None, None],
            False, "Unphysical across bounce impacts: ignores impulsive velocity discontinuities.",
        )
        c_sm["pred_y_series"] = np.concatenate([tr_sm, va_sm]).tolist()
        candidates.append(c_sm)
        # Piecewise parabolic arcs split strictly on training impacts + causal bounce propagation onto holdout
        raw_events = (collision_analysis or {}).get("events", [])
        ev_frames = [
            int(ev.get("impact_frame", ev.get("frame_index")))
            for ev in raw_events
            if ("impact_frame" in ev or "frame_index" in ev)
        ]
        f_idx = np.asarray(traj.get("frame_indices") or list(range(n)), dtype=int)
        bounce_pos = [int(np.argmin(np.abs(f_idx - bf))) for bf in ev_frames]
        train_bounces = sorted(set(p for p in bounce_pos if 2 < p < n_tr - 2))
        if train_bounces:
            pred_tr = np.zeros_like(z_tr)
            segs = [0] + train_bounces + [n_tr]
            seg_accels: list[float] = []
            last_coeff = p_sm
            for s0, s1 in zip(segs[:-1], segs[1:]):
                if s1 - s0 >= 4:
                    c_seg = np.polyfit(t_arr[s0:s1], z_all[s0:s1], 2)
                    last_coeff = c_seg
                    seg_accels.append(float(2.0 * c_seg[0]))
                else:
                    c_seg = last_coeff
                pred_tr[s0:s1] = np.polyval(c_seg, t_arr[s0:s1])

            # Causal estimation strictly from training impacts (zero validation leakage)
            tr_es = [
                float(ev["coefficient_of_restitution"])
                for ev in raw_events
                if float(ev.get("impact_time_s", 1e9)) <= float(t_tr[-1])
                and ev.get("coefficient_of_restitution") is not None
            ]
            e_val = float(np.median(tr_es)) if tr_es else float((collision_analysis or {}).get("mean_restitution_e") or 0.72)
            e_val = float(np.clip(e_val, 0.1, 0.98))

            is_up_pos = (u_key == "y")
            a_eff = float(np.median(seg_accels)) if seg_accels else (2.0 * float(last_coeff[0]))
            if is_up_pos:
                a_eff = min(-1.0, a_eff)
                z_bound = float(np.min(z_tr))
            else:
                a_eff = max(20.0, a_eff)
                z_bound = float(np.max(z_tr))

            curr_z = float(np.polyval(last_coeff, t_tr[-1]))
            curr_vz = float(2.0 * last_coeff[0] * t_tr[-1] + last_coeff[1])
            pred_va = np.zeros_like(z_va)
            prev_t = float(t_tr[-1])
            for k_v in range(len(t_va)):
                dt_k = max(1e-4, float(t_va[k_v]) - prev_t)
                prev_t = float(t_va[k_v])
                curr_z = curr_z + curr_vz * dt_k + 0.5 * a_eff * (dt_k ** 2)
                curr_vz = curr_vz + a_eff * dt_k
                if is_up_pos and curr_z <= z_bound and curr_vz < 0.0:
                    curr_z = z_bound + (z_bound - curr_z) * e_val
                    curr_vz = -e_val * curr_vz
                elif (not is_up_pos) and curr_z >= z_bound and curr_vz > 0.0:
                    curr_z = z_bound - (curr_z - z_bound) * e_val
                    curr_vz = -e_val * curr_vz
                pred_va[k_v] = curr_z

            c_bn = _eval_candidate(
                "piecewise_inelastic_bounce", "Piecewise Ballistic + Impact Restitution Model",
                f"{u_key}_ddot = constant g with impulsive rebound (e = {e_val:.3f})",
                rf"\ddot{{{u_key}}} = -g,\quad v^+ = -e\,v^-\;(e \approx {e_val:.3f})",
                3 + len(segs) - 1, z_tr, pred_tr, z_va, pred_va,
                {"restitution_e": e_val, "impact_count": float(len(train_bounces))}, [None, None],
                0.0 <= e_val <= 1.05, f"Captures discrete velocity reversals with restitution e={e_val:.3f}.",
            )
            c_bn["pred_y_series"] = np.concatenate([pred_tr, pred_va]).tolist()
            candidates.append(c_bn)
        return _score_and_select(candidates, unit_u)

    # 5. Generic fallback competition (linear vs quadratic kinematics on primary coordinate)
    u_key = "x" if (is_calibrated and "x" in traj) else "pixel_u"
    v_key = "y" if (is_calibrated and "y" in traj) else "pixel_v"
    unit_u = "m" if is_calibrated and "x" in traj else "px"
    xy_tr = np.column_stack([np.asarray(traj[u_key], dtype=float)[:n_tr], np.asarray(traj[v_key], dtype=float)[:n_tr]])
    xy_va = np.column_stack([np.asarray(traj[u_key], dtype=float)[n_tr:], np.asarray(traj[v_key], dtype=float)[n_tr:]])
    c1x, c1y = np.polyfit(t_tr, xy_tr[:, 0], 1), np.polyfit(t_tr, xy_tr[:, 1], 1)
    tr_g1 = np.column_stack([np.polyval(c1x, t_tr), np.polyval(c1y, t_tr)])
    va_g1 = np.column_stack([np.polyval(c1x, t_va), np.polyval(c1y, t_va)])
    c_g1 = _eval_candidate(
        "constant_velocity", "Constant-Velocity Kinematic Model",
        f"({u_key}_ddot, {v_key}_ddot) = (0, 0)", rf"\ddot{{\mathbf{{r}}}} = \mathbf{{0}}",
        4, xy_tr, tr_g1, xy_va, va_g1,
        {"vx": c1x[0], "vy": c1y[0]}, [None, None], True, "Unforced inertial motion hypothesis.",
    )
    c_g1["pred_y_series"] = np.concatenate([tr_g1[:, 0], va_g1[:, 0]]).tolist()
    candidates.append(c_g1)
    c2x, c2y = np.polyfit(t_tr, xy_tr[:, 0], 2), np.polyfit(t_tr, xy_tr[:, 1], 2)
    tr_g2 = np.column_stack([np.polyval(c2x, t_tr), np.polyval(c2y, t_tr)])
    va_g2 = np.column_stack([np.polyval(c2x, t_va), np.polyval(c2y, t_va)])
    c_g2 = _eval_candidate(
        "constant_acceleration", "Constant-Acceleration Kinematic Model",
        f"{u_key}_ddot = {2*c2x[0]:.3f},  {v_key}_ddot = {2*c2y[0]:.3f}",
        rf"\ddot{{{u_key}}} = {2*c2x[0]:.3f},\quad \ddot{{{v_key}}} = {2*c2y[0]:.3f}",
        6, xy_tr, tr_g2, xy_va, va_g2,
        {"ax": 2 * c2x[0], "ay": 2 * c2y[0]}, [None, None], True, "Uniform net force hypothesis.",
    )
    c_g2["pred_y_series"] = np.concatenate([tr_g2[:, 0], va_g2[:, 0]]).tolist()
    candidates.append(c_g2)
    return _score_and_select(candidates, unit_u)


# ---------------------------------------------------------------------------
# Part 6: Hierarchical 5-Tier Mathematical Formulation (SymPy-Powered)
# ---------------------------------------------------------------------------


def build_hierarchical_math_formulation(
    analysis: dict[str, Any],
    competition_res: dict[str, Any] | None = None,
    pcamd_v2_res: dict[str, Any] | None = None,
    sindy_res: dict[str, Any] | None = None,
    system_id: str | None = None,
) -> dict[str, Any]:
    """Build 5 progressive mathematical tiers mixing SymPy derivations with empirical fits."""
    vmeta = analysis.get("video_metadata", {})
    mc = analysis.get("motion_classification", {})
    pinf = analysis.get("parameter_inference", {})
    coll = analysis.get("collision_analysis", {})
    est = pinf.get("estimated") or {}
    unc = pinf.get("uncertainty") or {}
    metric_ok = bool(vmeta.get("is_calibrated"))
    cat = (system_id or mc.get("predicted_category") or "unknown").lower().strip()

    # Tier 1: Essential Equations (minimum clear physics)
    t_sym, m_sym, g_sym, l_sym, k_sym, c_sym, e_sym = sp.symbols("t m g l k c e", real=True, positive=True)
    essential: list[dict[str, Any]] = []
    if cat in ("projectile",):
        essential = [
            {"title": "Horizontal Motion (Ideal)", "latex": r"\ddot{x} = 0, \quad x(t) = x_0 + v_{x0}t", "meaning": "No net horizontal force when aerodynamic drag is negligible."},
            {"title": "Vertical Motion Under Gravity", "latex": r"\ddot{y} = -g, \quad y(t) = y_0 + v_{y0}t - \frac{1}{2}gt^2", "meaning": "Constant downward gravitational acceleration creates a parabolic trajectory."},
        ]
    elif cat in ("simple_pendulum", "pendulum"):
        essential = [
            {"title": "Nonlinear Pendulum Governing Equation", "latex": r"\ddot{\theta} + \frac{g}{l}\sin(\theta) = 0", "meaning": "Restoring gravitational torque scales with sin(theta) along circular arc of radius l."},
            {"title": "Small-Angle Period", "latex": r"T \approx 2\pi\sqrt{\frac{l}{g}}", "meaning": "Valid for small oscillations (|theta| <= 0.26 rad)."},
        ]
    elif cat in ("spring_mass", "damped_oscillation", "damped_spring_mass", "oscillator"):
        essential = [
            {"title": "Damped Oscillator Equation (Mass-Normalized)", "latex": r"\ddot{x} + \frac{c}{m}\dot{x} + \frac{k}{m}x = 0", "meaning": "Spring restoring stiffness k/m produces oscillation; viscous coefficient c/m decays amplitude."},
        ]
    elif cat == "double_pendulum":
        essential = [
            {"title": "Coupled Euler-Lagrange Coordinate System", "latex": r"\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{\theta}_i}\right) - \frac{\partial \mathcal{L}}{\partial \theta_i} = 0, \quad i \in \{1, 2\}", "meaning": "Two coupled angles (theta1, theta2) exchange kinetic and potential energy nonlinearly."},
        ]
    elif cat in ("rotational_motion", "rotating_rigid_body", "circular_motion"):
        essential = [
            {"title": "Rotational Newton-Euler Law", "latex": r"I\ddot{\theta} = \tau_{\mathrm{net}} \implies \alpha = \frac{\tau_{\mathrm{net}}}{I}", "meaning": "Angular acceleration is proportional to net applied torque."},
        ]
    elif cat == "collision_bouncing":
        essential = [
            {"title": "Coefficient of Restitution", "latex": r"e = -\frac{v_{\mathrm{rel}}^+}{v_{\mathrm{rel}}^-} \in [0, 1]", "meaning": "Quantifies normal relative speed retained after impact; e=1 is perfectly elastic."},
            {"title": "Momentum Impulse Balance", "latex": r"\int_{t^-}^{t^+} \mathbf{F}(t)\,dt = \Delta \mathbf{p}", "meaning": "External gravitational / contact impulses act during brief contact intervals."},
        ]
    else:
        essential = [
            {"title": "Newtonian Kinematic Law", "latex": r"\mathbf{a}(t) = \frac{d\mathbf{v}}{dt} = \frac{d^2\mathbf{r}}{dt^2}", "meaning": "Instantaneous acceleration extracted directly from tracked coordinates without assuming a textbook system."},
        ]

    # Tier 2: Derived Physical Quantities (explicit values, units, status)
    derived_rows: list[dict[str, Any]] = []
    for k_est, val_est in est.items():
        unit_hint = "m/s^2" if "g_m_s2" in k_est or "a_rad_s2" in k_est else ("rad/s^2" if "alpha" in k_est else ("m/s" if "m_s" in k_est else ("rad/s" if "omega" in k_est else ("Hz" if "freq" in k_est else ("s" if k_est.endswith("_s") or "period" in k_est else ("m" if k_est.endswith("_m") else "dimensionless"))))))
        err_key = "g_std_err_m_s2" if "gravity" in k_est else None
        derived_rows.append({
            "name": k_est.replace("_", " "),
            "key": k_est,
            "value": round(val_est, 4) if isinstance(val_est, float) else val_est,
            "uncertainty": round(unc[err_key], 4) if (err_key and unc.get(err_key) is not None) else None,
            "units": unit_hint,
            "status": "estimated" if metric_ok or ("theta" in k_est or "freq" in k_est or "period" in k_est or "restitution" in k_est or "omega" in k_est or "alpha" in k_est) else "pixel_scale",
        })

    # Tier 3: Complete Mathematical Derivation (SymPy engine)
    complete_derivation: dict[str, Any] = {
        "source": "SymPy Symbolic Engine",
        "lagrangian_applicable": False,
        "applicability_note": "",
        "steps": [],
        "final_equation_latex": None,
    }
    sym_target = system_id if (system_id in MECHANICAL_SYSTEMS) else (
        "projectile" if cat == "projectile" else
        "simple_pendulum" if cat in ("simple_pendulum", "pendulum") else
        "spring_mass" if cat == "spring_mass" else
        "damped_spring_mass" if cat in ("damped_oscillation", "damped_spring_mass", "oscillator") else
        "double_pendulum" if cat == "double_pendulum" else
        "rotating_rigid_body" if cat in ("rotational_motion", "rotating_rigid_body") else None
    )
    if sym_target and sym_target in MECHANICAL_SYSTEMS:
        spec = get_system_spec(sym_target)
        # Recompute symbolically via existing SymPy engine
        sym_res = derive_system_equations(sym_target)
        is_dissipative = sym_target == "damped_spring_mass"
        complete_derivation = {
            "source": f"SymPy Euler-Lagrange Engine ({spec.name})",
            "lagrangian_applicable": not spec.supports_3d_euler,
            "applicability_note": (
                "Rayleigh dissipation function / generalized damping force added because mechanical energy is NOT conserved."
                if is_dissipative else
                "Newton-Euler 3D rigid body equations apply (non-holonomic body spin)."
                if spec.supports_3d_euler else
                "Conservative holonomic Lagrangian L = T - V applies under the stated idealization assumptions."
            ),
            "generalized_coordinates": sym_res.get("generalized_coordinates"),
            "kinetic_energy_latex": (sym_res.get("kinetic_energy") or {}).get("latex"),
            "potential_energy_latex": (sym_res.get("potential_energy") or {}).get("latex"),
            "lagrangian_latex": (sym_res.get("lagrangian") or {}).get("latex"),
            "steps": sym_res.get("visual_steps") or sym_res.get("steps") or [],
            "final_equation_latex": " \\\\ ".join([eq.get("latex", "") for eq in (sym_res.get("governing_equations") or [])]),
        }
    elif cat == "collision_bouncing":
        v1_pre, v1_post, v2_pre, v2_post = sp.symbols("v_1^- v_1^+ v_2^- v_2^+", real=True)
        rest_sym = sp.Eq(e_sym, -(v2_post - v1_post) / (v2_pre - v1_pre))
        complete_derivation = {
            "source": "SymPy Impulse-Momentum Formulation",
            "lagrangian_applicable": False,
            "applicability_note": "Standard smooth Euler-Lagrange ODEs are inapplicable across non-smooth instantaneous impacts; piecewise Newtonian + restitution applies instead.",
            "steps": [
                {"step": 1, "title": "Relative Velocity Coefficient of Restitution", "latex": sp.latex(rest_sym), "explanation": "Relates separating speed after impact to approaching speed before impact."},
                {"step": 2, "title": "Kinetic Energy Dissipation Ratio", "latex": r"\frac{\Delta K_{\mathrm{bounce}}}{K^-} = -(1 - e^2)", "explanation": "Exact fractional kinetic energy lost during bounce against a stationary massive surface."},
            ],
            "final_equation_latex": sp.latex(rest_sym),
        }
    else:
        complete_derivation = {
            "source": "Data-Driven General Kinematics",
            "lagrangian_applicable": False,
            "applicability_note": "No closed-form textbook system assigned; do not force an unverified Lagrangian template onto unknown dynamics.",
            "steps": [
                {"step": 1, "title": "State Vector Definition", "latex": r"\mathbf{z}(t) = [q(t),\; \dot{q}(t)]^T", "explanation": "Construct state coordinates directly from tracked trajectories and smoothed finite differences."},
            ],
            "final_equation_latex": r"\ddot{\mathbf{q}} = \mathbf{f}_{\mathrm{discovered}}(\mathbf{q}, \dot{\mathbf{q}})",
        }

    # Tier 4: Experimental Formulation (measured/fitted strictly from video)
    best_exp = (competition_res or {}).get("best_model")
    experimental_formulation = {
        "provenance": "Experimentally Fitted (Chronological 70% Video Track)",
        "equation_text": best_exp["equation_text"] if best_exp else "Pending model competition fit.",
        "equation_latex": best_exp["equation_latex"] if best_exp else r"\text{Pending competition fit}",
        "estimated_parameters": best_exp["estimated_params"] if best_exp else est,
        "param_std_errors": best_exp.get("param_std_errors", {}) if best_exp else {},
        "holdout_val_rmse": best_exp["val_rmse"] if best_exp else None,
        "units": (competition_res or {}).get("units", "m" if metric_ok else "px"),
    }

    # Tier 5: Advanced Physical & AI-Discovered Models (drag, nonlinearity, PCAMD 2.0, SINDy)
    ai_eqs_pcamd = [
        {"equation": eq.get("equation"), "latex": eq.get("latex"), "source": "AI-Discovered (PCAMD 2.0)"}
        for eq in (pcamd_v2_res or {}).get("equations", [])
    ]
    ai_eqs_sindy = [
        {"equation": eq.get("equation"), "latex": eq.get("latex"), "source": "AI-Discovered (PySINDy STLSQ)"}
        for eq in (sindy_res or {}).get("discovered_equations", [])
    ]
    comp_adv = [
        {
            "label": m["label"],
            "equation": m["equation_text"],
            "latex": m["equation_latex"],
            "val_rmse": m["val_rmse"],
            "aicc": m["aicc"],
            "verdict": m["verdict"],
            "reason": m["reason"],
            "source": "Competing Extended Physical Model",
        }
        for m in (competition_res or {}).get("models", [])
    ]

    return {
        "tier_1_essential": essential,
        "tier_2_derived_quantities": derived_rows,
        "tier_3_complete_derivation": complete_derivation,
        "tier_4_experimental_formulation": experimental_formulation,
        "tier_5_advanced_and_ai": {
            "competing_physical_models": comp_adv,
            "pcamd_v2_equations": ai_eqs_pcamd,
            "sindy_equations": ai_eqs_sindy,
        },
        "distinction_note": "Strictly separates (1) Theoretical symbolic laws, (2) Experimentally fitted video parameters, and (3) AI sparse regression equations.",
    }


# ---------------------------------------------------------------------------
# Part 11: Theory vs Experiment vs AI Equation Discovery Comparison
# ---------------------------------------------------------------------------


def compare_theory_experiment_ai(
    traj: dict[str, Any],
    competition_res: dict[str, Any] | None,
    sim_replay: dict[str, Any] | None,
    pcamd_v2_res: dict[str, Any] | None,
    sindy_res: dict[str, Any] | None,
    system_id: str,
) -> dict[str, Any]:
    """Compare Theoretical Physics, Experimental Fit, and AI Discovery on aligned observations."""
    t_obs = np.asarray(traj.get("time") or [], dtype=float)
    n = len(t_obs)
    if n < 10:
        return {"available": False, "reason": "Insufficient tracked samples."}

    n_tr = max(6, int(round(0.70 * n)))
    if n - n_tr < 3:
        n_tr = max(1, n - 3)

    # Identify primary coordinate for aligned overlay
    coord_key = "theta" if ("theta" in traj and system_id in ("simple_pendulum", "rotating_rigid_body")) else (
        "theta1" if "theta1" in traj else (
            "y" if (system_id == "projectile" and "y" in traj) else (
                "x" if "x" in traj else ("pixel_v" if "pixel_v" in traj else "pixel_u")
            )
        )
    )
    obs_y = np.asarray(traj.get(coord_key) or traj.get("pixel_u") or [], dtype=float)
    if len(obs_y) != n:
        return {"available": False, "reason": "Coordinate array mismatch."}

    entries: list[dict[str, Any]] = []
    overlay: dict[str, Any] = {
        "time": t_obs.tolist(),
        "coord_key": coord_key,
        "observed": obs_y.tolist(),
        "theoretical": None,
        "experimental": None,
        "pcamd_v2": None,
        "sindy": None,
    }

    # If oscillator dataset centered x around equilibrium, compare consistently around observed mean when needed
    center_offset = float(np.mean(obs_y)) if (coord_key == "x" and system_id in ("spring_mass", "damped_spring_mass")) else 0.0

    # A. Theoretical Simulation Replay
    if sim_replay and sim_replay.get("time") and coord_key in (sim_replay.get("states") or {}):
        t_sim = np.asarray(sim_replay["time"], dtype=float)
        y_sim_raw = np.asarray(sim_replay["states"][coord_key], dtype=float) + center_offset
        y_theory = np.interp(t_obs, t_sim, y_sim_raw)
        overlay["theoretical"] = y_theory.tolist()
        tr_rmse = float(np.sqrt(np.mean((y_theory[:n_tr] - obs_y[:n_tr]) ** 2)))
        va_rmse = float(np.sqrt(np.mean((y_theory[n_tr:] - obs_y[n_tr:]) ** 2)))
        entries.append({
            "pillar": "A. Theoretical Physics",
            "model": f"SymPy / SciPy Simulation ({system_id})",
            "complexity": len((sim_replay.get("parameters") or {})),
            "train_rmse": tr_rmse,
            "holdout_val_rmse": va_rmse,
            "equation": f"Analytical/ODE template for {system_id}",
            "notes": "Idealized physical assumptions from first-principles mechanics.",
        })

    # B. Experimental Physics (Competition Winner)
    best_exp = (competition_res or {}).get("best_model")
    if best_exp:
        if best_exp.get("pred_y_series") and len(best_exp["pred_y_series"]) == n:
            exp_arr = np.asarray(best_exp["pred_y_series"], dtype=float)
            # Competition fits centered x for oscillators, shift back onto obs_y coordinate if needed
            if center_offset != 0.0 and abs(float(np.mean(exp_arr)) - float(np.mean(obs_y))) > 0.25 * max(abs(center_offset), 1e-3):
                exp_arr = exp_arr + center_offset
            overlay["experimental"] = exp_arr.tolist()
        entries.append({
            "pillar": "B. Experimental Physics",
            "model": best_exp["label"],
            "complexity": best_exp["num_params"],
            "train_rmse": best_exp["train_rmse"],
            "holdout_val_rmse": best_exp["val_rmse"],
            "equation": best_exp["equation_text"],
            "notes": f"AICc={best_exp['aicc']:.1f}, Lag-1 Residual Autocorr={best_exp['residual_autocorr']:.2f}.",
        })

    # C1. AI Discovery: PCAMD 2.0
    if pcamd_v2_res and pcamd_v2_res.get("selected_summary"):
        ps = pcamd_v2_res["selected_summary"]
        sd = pcamd_v2_res.get("stage_data") or {}
        if sd.get("time") and sd.get("rollout_q") and coord_key in sd["rollout_q"]:
            t_p = np.asarray(sd["time"], dtype=float)
            y_p = np.interp(t_obs, t_p, np.asarray(sd["rollout_q"][coord_key], dtype=float) + center_offset)
            overlay["pcamd_v2"] = y_p.tolist()
            p_tr_rmse = float(np.sqrt(np.mean((y_p[:n_tr] - obs_y[:n_tr]) ** 2)))
            p_va_rmse = float(np.sqrt(np.mean((y_p[n_tr:] - obs_y[n_tr:]) ** 2)))
        else:
            p_tr_rmse = _safe_float(ps.get("train_rollout_rmse"))
            p_va_rmse = _safe_float(ps.get("val_rollout_nrmse"))
        eq_str = "; ".join([e.get("equation", "") for e in pcamd_v2_res.get("equations", [])])
        entries.append({
            "pillar": "C1. AI Discovery (PCAMD 2.0)",
            "model": "Normalized Sparse + Physical Constraints",
            "complexity": ps.get("active_terms"),
            "train_rmse": p_tr_rmse,
            "holdout_val_rmse": p_va_rmse,
            "equation": eq_str,
            "notes": f"Consistency={ps.get('physical_consistency_score')}, Bounded={ps.get('bounded')}.",
        })

    # C2. AI Discovery: PySINDy STLSQ
    if sindy_res and sindy_res.get("discovered_equations"):
        s_met = sindy_res.get("metrics") or {}
        st = sindy_res.get("trajectories") or {}
        if st.get("time") and st.get("discovered_rollout") and coord_key in st["discovered_rollout"]:
            t_s = np.asarray(st["time"], dtype=float)
            y_s = np.interp(t_obs, t_s, np.asarray(st["discovered_rollout"][coord_key], dtype=float) + center_offset)
            overlay["sindy"] = y_s.tolist()
            s_tr_rmse = float(np.sqrt(np.mean((y_s[:n_tr] - obs_y[:n_tr]) ** 2)))
            s_va_rmse = float(np.sqrt(np.mean((y_s[n_tr:] - obs_y[n_tr:]) ** 2)))
        else:
            s_tr_rmse = _safe_float(s_met.get("train_rollout_rmse"))
            s_va_rmse = _safe_float(s_met.get("unseen_ic_rollout_rmse"))
        s_eq_str = "; ".join([e.get("equation", "") for e in sindy_res.get("discovered_equations", [])])
        entries.append({
            "pillar": "C2. AI Discovery (PySINDy)",
            "model": f"PySINDy STLSQ ({sindy_res.get('library_type', 'mechanics')})",
            "complexity": s_met.get("total_active_terms") or s_met.get("active_terms"),
            "train_rmse": s_tr_rmse,
            "holdout_val_rmse": s_va_rmse,
            "equation": s_eq_str,
            "notes": f"Derivative R^2={s_met.get('derivative_r2')}.",
        })

    return {
        "available": True,
        "coord_compared": coord_key,
        "holdout_split_time_s": float(t_obs[n_tr]),
        "comparison_table": entries,
        "overlay": overlay,
    }


# ---------------------------------------------------------------------------
# Part 14: 20-Section Publication-Grade Scientific Report
# ---------------------------------------------------------------------------


def build_research_report_20(
    video_id: str,
    dataset_id: str,
    resolved_sys_id: str,
    analysis: dict[str, Any],
    understanding: dict[str, Any],
    competition_res: dict[str, Any],
    hier_math: dict[str, Any],
    pcamd_v2_res: dict[str, Any],
    sindy_res: dict[str, Any] | None,
    param_est_res: dict[str, Any] | None,
    sim_replay: dict[str, Any] | None,
    comparison_3way: dict[str, Any],
    validation_res: dict[str, Any] | None,
) -> str:
    """Compile all 20 structured scientific report sections mandated by DYNAMIQ 2.0 Part 14."""
    vmeta = analysis.get("video_metadata", {})
    mc = analysis.get("motion_classification", {})
    pinf = analysis.get("parameter_inference", {})
    trk_eval = analysis.get("tracking_evaluation", {})
    cam = analysis.get("camera_motion_audit", {})
    coll = analysis.get("collision_analysis", {})
    metric_ok = bool(vmeta.get("is_calibrated"))
    unc = pinf.get("uncertainty") or {}
    est = pinf.get("estimated") or {}

    lines: list[str] = [
        f"# DYNAMIQ 2.0 Experimental Mechanics Research Report (`{video_id}`)",
        "",
        "## 1. Experiment Overview",
        f"- **Dataset ID:** `{dataset_id}` | **Target System:** `{resolved_sys_id}` | **Measurement Mode:** `{'Calibrated Metric (m, s)' if metric_ok else 'Uncalibrated Pixel / Angular Space'}`",
        f"- **Summary:** {understanding.get('understanding_summary', '')}",
        "",
        "## 2. Video Information",
        f"- **Source:** `{vmeta.get('filename')}` ({vmeta.get('format')}), `{vmeta.get('width_px')}x{vmeta.get('height_px')}` @ `{vmeta.get('fps_used', 0):.2f} fps`, duration `{vmeta.get('duration_s', 0):.2f} s`, quality `{vmeta.get('quality')}`.",
        "",
        "## 3. Automatic Experiment Understanding",
        f"- **Primary Motion:** `{mc.get('predicted_category')}` (diagnostic score `{mc.get('confidence', 0):.0%}`).",
        f"- **Directly Measured:** {', '.join(understanding.get('quantities', {}).get('directly_measured', []))}.",
        f"- **Unavailable Quantities:** {', '.join(understanding.get('quantities', {}).get('unavailable', []))}.",
        "",
        "## 4. Object Detection and Tracking",
        f"- **Algorithm:** `{vmeta.get('tracker_method')}` (`{vmeta.get('tracker_used_note')}`).",
        f"- **Coverage:** `{vmeta.get('tracked_frames')}/{vmeta.get('total_frames_read')}` frames | **Continuity:** `{trk_eval.get('continuity_pct', 0):.1f}%` | **Occlusion Recoveries:** `{trk_eval.get('recovery_events', 0)}` | **Speed:** `{trk_eval.get('processing_fps', 0):.1f} fps`.",
        "",
        "## 5. Calibration",
        f"- **Method:** `{vmeta.get('calibration_source')}` | **Scale:** `{vmeta.get('pixels_per_meter')}` px/m | **Camera Motion Detected:** `{cam.get('is_camera_moving', False)}` (RMS shift `{cam.get('camera_shake_rms_px', 0):.2f} px/f`).",
        "",
        "## 6. Motion Reconstruction",
        f"- **Method:** `{vmeta.get('smoothing_method', 'savgol')}` differentiation | **MAD Velocity Outliers Flagged:** `{trk_eval.get('outlier_jump_count', 0)}`.",
        f"- **Collision Analysis:** `{'Detected (' + str(coll.get('event_count', 0)) + ' event(s), e=' + str(coll.get('mean_restitution_e')) + ')' if coll.get('detected') else 'No impulsive collision detected'}`.",
        "",
        "## 7. Measurement Uncertainty",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for uk, uv in unc.items():
        if uv is not None:
            lines.append(f"| `{uk}` | `{uv:.4f}` |" if isinstance(uv, (int, float)) else f"| `{uk}` | `{uv}` |")
    if not unc:
        lines.append("| `note` | `No parametric uncertainty estimated` |")

    lines.extend([
        "",
        "## 8. Physical System Identification",
        f"- **Resolved Mechanics Domain:** `{resolved_sys_id}` | **Requires User Confirmation:** `{understanding.get('requires_manual_confirmation')}`.",
        "",
        "## 9. Theoretical Formulation",
    ])
    for es in hier_math.get("tier_1_essential", []):
        lines.append(f"- **{es['title']}:** $${es['latex']}$$ ({es['meaning']})")

    deriv = hier_math.get("tier_3_complete_derivation", {})
    lines.extend([
        "",
        "## 10. Full Mathematical Derivation",
        f"- **Source:** {deriv.get('source')} | **Applicability:** {deriv.get('applicability_note')}",
    ])
    if deriv.get("final_equation_latex"):
        lines.append(f"$$\n{deriv['final_equation_latex']}\n$$")

    exp_form = hier_math.get("tier_4_experimental_formulation", {})
    lines.extend([
        "",
        "## 11. Experimental Equations",
        f"- **Source:** {exp_form.get('provenance')}",
        f"- **Equation:** `{exp_form.get('equation_text')}`",
        "",
        "## 12. PCAMD 2.0 Discovery",
    ])
    for eq in pcamd_v2_res.get("equations", []):
        lines.append(f"$$\n{eq.get('latex', '')}\n$$" if eq.get("latex") else f"- `{eq.get('equation')}`")
    ps = pcamd_v2_res.get("selected_summary", {})
    lines.append(f"- Active Terms: `{ps.get('active_terms')}` | Physical Consistency: `{ps.get('physical_consistency_score')}` | Val NRMSE: `{ps.get('val_rollout_nrmse')}`.")

    lines.extend(["", "## 13. PySINDy Comparison"])
    if sindy_res and sindy_res.get("discovered_equations"):
        for eq in sindy_res["discovered_equations"]:
            lines.append(f"$$\n{eq.get('latex', '')}\n$$" if eq.get("latex") else f"- `{eq.get('equation')}`")
    else:
        lines.append("- Baseline PySINDy comparison not applicable or unavailable for this system.")

    lines.extend(["", "## 14. Candidate Model Competition", f"- {competition_res.get('summary', '')}"])
    if competition_res.get("models"):
        lines.extend(["| Candidate | Params | Train RMSE | Val RMSE (30% Holdout) | AICc | Verdict | Reason |", "| --- | --- | --- | --- | --- | --- | --- |"])
        for cm in competition_res["models"]:
            lines.append(f"| {cm['label']} | `{cm['num_params']}` | `{cm['train_rmse']:.4g}` | `{cm['val_rmse']:.4g}` | `{cm['aicc']:.1f}` | **{cm['verdict'].upper()}** | {cm['reason']} |")

    lines.extend(["", "## 15. Physical Parameter Estimation"])
    if est:
        lines.extend(["| Quantity | Estimated Value |", "| --- | --- |"])
        for ek, ev in est.items():
            lines.append(f"| `{ek}` | `{ev:.4f}` |" if isinstance(ev, float) else f"| `{ek}` | `{ev}` |")
    if param_est_res and "estimated_parameters" in param_est_res:
        lines.append(f"- **Nonlinear Trajectory Fit:** `{param_est_res['estimated_parameters']}`")

    lines.extend([
        "",
        "## 16. Numerical Simulation",
        f"- `{'DOP853 numerical simulation executed matching observed initial conditions.' if sim_replay else 'Numerical template replay skipped (non-standard or uncalibrated trajectory).'}`",
        "",
        "## 17. Theory vs Experiment vs AI Comparison",
    ])
    if comparison_3way.get("available") and comparison_3way.get("comparison_table"):
        lines.extend(["| Pillar | Model | Complexity | Train RMSE | 30% Holdout RMSE | Notes |", "| --- | --- | --- | --- | --- | --- |"])
        for row in comparison_3way["comparison_table"]:
            tr_s = f"{row['train_rmse']:.4g}" if isinstance(row.get("train_rmse"), float) else "n/a"
            va_s = f"{row['holdout_val_rmse']:.4g}" if isinstance(row.get("holdout_val_rmse"), float) else "n/a"
            lines.append(f"| {row['pillar']} | {row['model']} | `{row.get('complexity')}` | `{tr_s}` | `{va_s}` | {row.get('notes', '')} |")
    else:
        lines.append("- Aligned 3-way comparison unavailable for this video mode.")

    lines.extend(["", "## 18. Physics Validation"])
    if validation_res and validation_res.get("checks"):
        lines.extend([f"- **Overall Status:** `{validation_res.get('overall_status', '').upper()}`", "| Check | Status | Summary |", "| --- | --- | --- |"])
        for ck in validation_res["checks"]:
            lines.append(f"| `{ck['name']}` | **{ck['status']}** | {ck['summary']} |")
    else:
        lines.append("- Validation engine summary unavailable for non-standard category.")

    lines.extend(["", "## 19. Limitations & Provenance Audit"])
    for lim in CAMERA_LIMITATIONS:
        lines.append(f"- **{lim['factor']}:** {lim['impact']}")
    for mi in understanding.get("missing_information", []):
        lines.append(f"- **Missing Setup Info ({mi['item']}):** {mi['impact']}")

    lines.extend([
        "",
        "## 20. Scientific Conclusion",
        (
            f"The observed video sequence was reconstructed across {vmeta.get('tracked_frames')} frames and modeled "
            f"as `{resolved_sys_id}`. All measured pixel/metric states, experimentally fitted parameters, and "
            "AI-discovered governing equations preserve strict separation of empirical observations from theoretical priors."
        ),
    ])
    return "\n".join(lines)
