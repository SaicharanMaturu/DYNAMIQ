"""Unified REST API endpoints connecting all 6 scientific engines and SQLite storage."""

from __future__ import annotations

from collections import OrderedDict
import csv
import io
import json
import math
from threading import Lock
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import (
    ChatMessageRecord,
    DatasetRecord,
    ExperimentRecord,
    ModelRunRecord,
    get_db,
)
from app.engines.assistant import ask_scientific_assistant
from app.engines.deep_learning import train_and_evaluate_lnn
from app.engines.derivation import (
    derive_custom_lagrangian,
    derive_system_equations,
    symbolic_calculus_operation,
)
from app.engines.discovery import (
    _ground_truth_equations,
    _safe_rollout_sindy,
    estimate_parameters,
    run_pcamd_discovery,
    run_sindy_discovery,
)
from app.engines.pcamd_v2 import (
    PCAMDV2Config,
    _format_dim,
    adaptive_savgol_smooth_and_diff,
    build_candidate_library_v2,
    discover_equations_pcamd_v2,
    evaluate_library_matrix,
    safe_rollout_v2,
)
from app.engines.simulation import (
    compare_numerical_solvers,
    compute_rk4_step_trace,
    run_simulation,
)
from app.engines.systems import (
    MECHANICAL_SYSTEMS,
    PHYSICS_DOMAINS,
    default_initial_conditions,
    default_parameters,
    get_system_spec,
    serialize_system_catalog,
)
from app.engines.validation import run_and_validate, validate_simulation
from app.engines.vision import (
    CAMERA_LIMITATIONS,
    analyze_motion_video,
    assemble_frames_to_mp4,
    classify_motion_observations,
    extract_compact_playback_frames,
    generate_sample_motion_video,
    inspect_video_metadata,
    render_video_frame_png,
)
from app.engines.vision_intelligence import (
    build_experiment_understanding,
    build_hierarchical_math_formulation,
    build_research_report_20,
    compare_theory_experiment_ai,
    run_model_competition,
)


router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class DerivationRequest(BaseModel):
    system_id: str
    parameters: dict[str, float] | None = None


class CustomDerivationRequest(BaseModel):
    coordinates: list[str] = Field(min_length=1)
    kinetic_energy: str
    potential_energy: str
    generalized_forces: dict[str, str] | None = None


class CalculusRequest(BaseModel):
    expression: str
    operation: str = "differentiate"
    variable: str = "t"


class SimulationRequest(BaseModel):
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float | None = None
    dt: float | None = None
    integrator: str = "rk4"
    stop_at_ground: bool = False


class ValidationRequest(BaseModel):
    system_id: str | None = None
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float | None = None
    dt: float | None = None
    integrator: str = "rk4"
    simulation_result: dict[str, Any] | None = None
    ai_metrics: dict[str, Any] | None = None


class SINDyRequest(BaseModel):
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float = 8.0
    dt: float = 0.01
    noise_std: float = 0.0
    library_type: str = "trig_poly"
    threshold: float = 0.05
    poly_degree: int = 2
    optimizer_type: str = "stlsq"
    dataset_id: str | None = None
    seed: int = 42


class ParameterEstimationRequest(BaseModel):
    system_id: str
    target_parameters: list[str] | None = None
    true_parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    estimate_initial_conditions: bool = False
    t_end: float = 6.0
    dt: float = 0.02
    noise_std: float = 0.01
    dataset_id: str | None = None
    seed: int = 42


class RK4TraceRequest(BaseModel):
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    dt: float = 0.05
    n_steps: int = 25


class SolverCompareRequest(BaseModel):
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float | None = None
    dt: float | None = None
    integrators: list[str] | None = None


class PCAMDRequest(BaseModel):
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float = 8.0
    dt: float = 0.01
    noise_std: float = 0.02
    dataset_id: str | None = None
    seed: int = 42


class PCAMDV2Request(BaseModel):
    system_id: str = "simple_pendulum"
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float = 8.0
    dt: float = 0.01
    noise_std: float = 0.02
    poly_degree: int = 3
    use_velocities: bool = True
    enable_column_normalization: bool = True
    enable_physical_time_smoothing: bool = True
    enable_unit_gating: bool = True
    enable_physical_constraints: bool = True
    enable_validation_ranking: bool = True
    enable_backward_pruning: bool = True
    enable_omp_candidates: bool = True
    dataset_id: str | None = None
    seed: int = 42


class DiscoveryCompareRequest(BaseModel):
    system_id: str = "simple_pendulum"
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float = 6.0
    dt: float = 0.01
    noise_std: float = 0.01
    sindy_threshold: float = 0.05
    sindy_library_type: str = "trig_poly"
    sindy_poly_degree: int = 2
    dataset_id: str | None = None
    seed: int = 42


class LNNTrainRequest(BaseModel):
    system_id: str = "simple_pendulum"
    parameters: dict[str, float] | None = None
    epochs: int = 180
    hidden_dim: int = 64
    learning_rate: float = 0.01
    w_data: float = 1.0
    w_physics: float = 0.05
    w_conservation: float = 0.02
    n_trajectories: int = 5
    t_end: float = 4.0
    dt: float = 0.02
    unseen_initial_conditions: dict[str, float] | None = None
    seed: int = 42
    dataset_id: str | None = None


class SampleVisionRequest(BaseModel):
    scenario: str = "projectile"
    tracker_method: str = "color_hsv"
    use_kalman: bool = False
    is_calibrated: bool = True
    motion_model: str | None = None
    compensate_camera_motion: bool = True
    smoothing_method: str = "savgol"


class VisionReanalyzeRequest(BaseModel):
    tracker_method: str = "color_hsv"
    motion_model: str = "auto"
    is_calibrated: bool = False
    pixels_per_meter: float | None = None
    calib_point1: list[float] | None = None
    calib_point2: list[float] | None = None
    calib_length_m: float | None = None
    homography_img_pts: list[list[float]] | None = None
    homography_world_pts_m: list[list[float]] | None = None
    ref_bbox_px: list[float] | None = None
    ref_length_m: float | None = None
    lens_k1: float = 0.0
    camera_tilt_deg: float = 0.0
    origin_mode: str = "bottom_left"
    fps_override: float | None = None
    use_kalman: bool = False
    compensate_camera_motion: bool = True
    smoothing_method: str = "savgol"
    hsv_lower: list[int] | None = None
    hsv_upper: list[int] | None = None
    roi: list[int] | None = None
    target_boxes: list[list[int]] | None = None
    target_points: list[list[float]] | None = None
    object_masses: list[float] | None = None
    manual_points: dict[str, list[float]] | None = None


class VisionFramesAnalyzeRequest(BaseModel):
    filename: str = "upload.mp4"
    fps: float = 30.0
    frames_b64: list[str]
    tracker_method: str = "color_hsv"
    pixels_per_meter: float | None = 100.0
    origin_mode: str = "bottom_left"
    motion_model: str = "auto"
    hsv_lower: list[int] = Field(default_factory=lambda: [5, 100, 100])
    hsv_upper: list[int] = Field(default_factory=lambda: [30, 255, 255])
    use_kalman: bool = False
    compensate_camera_motion: bool = True
    smoothing_method: str = "savgol"
    is_calibrated: bool = False
    calib_point1: list[float] | None = None
    calib_point2: list[float] | None = None
    calib_length_m: float | None = None
    homography_img_pts: list[list[float]] | None = None
    homography_world_pts_m: list[list[float]] | None = None
    ref_bbox_px: list[float] | None = None
    ref_length_m: float | None = None
    lens_k1: float = 0.0
    camera_tilt_deg: float = 0.0
    roi: list[int] | None = None
    target_boxes: list[list[int]] | None = None
    target_points: list[list[float]] | None = None
    object_masses: list[float] | None = None
    manual_points: dict[str, list[float]] | None = None


class VisionToPhysicsRequest(BaseModel):
    system_id: str | None = None
    allow_dimensionless_pendulum: bool = True
    noise_override: float = 0.0
    dataset_name: str | None = None
    analysis_snapshot: dict[str, Any] | None = None


class DatasetCreateRequest(BaseModel):
    name: str
    source_type: str = "simulation"
    system_id: str | None = None
    data: dict[str, list[float]]
    metadata: dict[str, Any] | None = None


class AssistantChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    system_id: str | None = None
    experiment_id: str | None = None
    verified_context: dict[str, Any] | None = None


class ExperimentCreateRequest(BaseModel):
    title: str
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    notes: str | None = None


class WorkflowRunRequest(BaseModel):
    title: str | None = None
    system_id: str
    parameters: dict[str, float] | None = None
    initial_conditions: dict[str, float] | None = None
    t_end: float | None = None
    dt: float | None = None
    integrator: str = "rk4"
    noise_std: float = 0.01
    discovery_method: str = "pcamd"
    dataset_id: str | None = None
    run_assistant_summary: bool = True


# ---------------------------------------------------------------------------
# Health & Library
# ---------------------------------------------------------------------------


@router.get("/health")
def health_check() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "gemini_configured": settings.gemini_configured,
        "gemini_model": settings.gemini_model if settings.gemini_configured else None,
        "engines": [
            "symbolic_derivation_sympy",
            "numerical_simulation_scipy",
            "physics_validation",
            "ml_discovery_pysindy_pcamd",
            "deep_learning_lnn_pytorch",
            "computer_vision_opencv",
            "llm_assistant_gemini",
        ],
    }


@router.get("/library/domains")
def list_physics_domains() -> dict[str, Any]:
    return {"domains": PHYSICS_DOMAINS, "count": len(PHYSICS_DOMAINS)}


@router.get("/library/systems")
def list_mechanical_systems() -> dict[str, Any]:
    systems = serialize_system_catalog()
    return {"systems": systems, "count": len(systems)}


@router.get("/library/systems/{system_id}")
def get_mechanical_system(system_id: str) -> dict[str, Any]:
    try:
        spec = get_system_spec(system_id)
        catalog = {s["id"]: s for s in serialize_system_catalog()}
        derivation = derive_system_equations(system_id)
        return {
            "system": catalog[spec.id],
            "derivation": derivation,
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Engine 1: Mathematical Derivation Lab
# ---------------------------------------------------------------------------


@router.post("/derivation/derive")
def api_derive_system(req: DerivationRequest) -> dict[str, Any]:
    try:
        return derive_system_equations(req.system_id, req.parameters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Symbolic derivation error: {exc}") from exc


@router.post("/derivation/custom")
def api_derive_custom(req: CustomDerivationRequest) -> dict[str, Any]:
    try:
        return derive_custom_lagrangian(
            coordinates=req.coordinates,
            kinetic_energy_expr=req.kinetic_energy,
            potential_energy_expr=req.potential_energy,
            generalized_forces=req.generalized_forces,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Custom Lagrangian derivation failed: {exc}") from exc


@router.post("/derivation/calculus")
def api_symbolic_calculus(req: CalculusRequest) -> dict[str, Any]:
    try:
        return symbolic_calculus_operation(req.expression, req.operation, req.variable)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Symbolic calculus failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Engine 2: Physics Simulation Lab
# ---------------------------------------------------------------------------


@router.post("/simulation/run")
def api_run_simulation(req: SimulationRequest) -> dict[str, Any]:
    try:
        return run_simulation(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            integrator=req.integrator,
            stop_at_ground=req.stop_at_ground,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {exc}") from exc


@router.post("/numerical/rk4-trace")
def api_rk4_trace(req: RK4TraceRequest) -> dict[str, Any]:
    try:
        return compute_rk4_step_trace(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            dt=req.dt,
            n_steps=req.n_steps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RK4 step trace failed: {exc}") from exc


@router.post("/numerical/compare")
def api_compare_solvers(req: SolverCompareRequest) -> dict[str, Any]:
    try:
        return compare_numerical_solvers(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            integrators=req.integrators,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Solver comparison failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Physics Validation Engine
# ---------------------------------------------------------------------------


@router.post("/validation/validate")
def api_validate(req: ValidationRequest) -> dict[str, Any]:
    try:
        if req.simulation_result is not None:
            return {
                "simulation": req.simulation_result,
                "validation": validate_simulation(req.simulation_result, ai_metrics=req.ai_metrics),
            }
        if not req.system_id:
            raise ValueError("Provide either simulation_result or system_id.")
        return run_and_validate(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            integrator=req.integrator,
            ai_metrics=req.ai_metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Validation error: {exc}") from exc


# ---------------------------------------------------------------------------
# Engine 3: AI Discovery Lab (SINDy, Parameter Estimation, PCAMD)
# ---------------------------------------------------------------------------


def _load_dataset_for_discovery(db: Session, dataset_id: str) -> DatasetRecord:
    ds = db.get(DatasetRecord, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return ds


@router.post("/discovery/sindy")
def api_run_sindy(req: SINDyRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        observed_t = None
        observed_states = None
        if req.dataset_id:
            ds = _load_dataset_for_discovery(db, req.dataset_id)
            data = ds.data_json
            if "time" not in data:
                raise ValueError("Dataset must contain a 'time' column.")
            observed_t = data["time"]
            spec = get_system_spec(req.system_id)
            cand_keys = []
            for c in spec.coordinates:
                if c.name in data:
                    cand_keys.append(c.name)
                if c.vel_name in data:
                    cand_keys.append(c.vel_name)
            if not cand_keys:
                cand_keys = [k for k in data.keys() if k != "time" and not k.startswith("pixel") and k not in ("ax", "ay", "speed")]
            observed_states = {k: data[k] for k in cand_keys}

        res = run_sindy_discovery(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            noise_std=req.noise_std,
            library_type=req.library_type,
            threshold=req.threshold,
            poly_degree=req.poly_degree,
            optimizer_type=req.optimizer_type,
            observed_t=observed_t,
            observed_states=observed_states,
            seed=req.seed,
        )
        run = ModelRunRecord(
            run_type="sindy",
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            config_json=req.model_dump(),
            metrics_json=res["metrics"],
            output_json={"discovered_equations": res["discovered_equations"]},
        )
        db.add(run)
        db.commit()
        res["run_id"] = run.id
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SINDy discovery failed: {exc}") from exc


@router.post("/discovery/parameters")
def api_estimate_parameters(req: ParameterEstimationRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        observed_t = None
        observed_pos = None
        if req.dataset_id:
            ds = _load_dataset_for_discovery(db, req.dataset_id)
            data = ds.data_json
            observed_t = data["time"]
            spec = get_system_spec(req.system_id)
            obs_cols = [c.name for c in spec.coordinates if c.name in data]
            if not obs_cols:
                obs_cols = [k for k in ("x", "y", "theta") if k in data]
            observed_pos = {k: data[k] for k in obs_cols}

        res = estimate_parameters(
            system_id=req.system_id,
            target_parameters=req.target_parameters,
            true_parameters=req.true_parameters,
            initial_conditions=req.initial_conditions,
            estimate_initial_conditions=req.estimate_initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            noise_std=req.noise_std,
            observed_t=observed_t,
            observed_positions=observed_pos,
            seed=req.seed,
        )
        run = ModelRunRecord(
            run_type="parameter_estimation",
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            config_json=req.model_dump(),
            metrics_json=res["metrics"],
            output_json={"parameter_estimates": res["parameter_estimates"]},
        )
        db.add(run)
        db.commit()
        res["run_id"] = run.id
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Parameter estimation failed: {exc}") from exc


@router.post("/discovery/pcamd")
def api_run_pcamd(req: PCAMDRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        observed_t = None
        observed_pos = None
        if req.dataset_id:
            ds = _load_dataset_for_discovery(db, req.dataset_id)
            data = ds.data_json
            observed_t = data["time"]
            spec = get_system_spec(req.system_id)
            obs_cols = [c.name for c in spec.coordinates if c.name in data]
            if not obs_cols:
                obs_cols = [k for k in ("x", "y", "theta") if k in data]
            observed_pos = {k: data[k] for k in obs_cols}

        res = run_pcamd_discovery(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            noise_std=req.noise_std,
            observed_t=observed_t,
            observed_positions=observed_pos,
            seed=req.seed,
        )
        run = ModelRunRecord(
            run_type="pcamd",
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            config_json=req.model_dump(),
            metrics_json={
                "pcamd_unseen_rollout_rmse": res["generalization_unseen_ic"]["pcamd_unseen_rollout_rmse"],
                "baseline_sindy_unseen_rollout_rmse": res["generalization_unseen_ic"]["baseline_sindy_unseen_rollout_rmse"],
                "physical_consistency_score": res["best_candidate"]["physical_consistency_score"],
            },
            output_json={"best_candidate": res["best_candidate"]},
        )
        db.add(run)
        db.commit()
        res["run_id"] = run.id
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PCAMD discovery failed: {exc}") from exc


def _prepare_pcamd_v2_inputs(
    db: Session,
    system_id: str,
    dataset_id: str | None,
    parameters: dict[str, float] | None,
    initial_conditions: dict[str, float] | None,
    t_end: float,
    dt: float,
    noise_std: float,
    use_velocities: bool,
    seed: int,
) -> dict[str, Any]:
    """Assemble strictly observational inputs (t, Q_obs, V_obs) + optional clean reference."""
    if dataset_id:
        ds = _load_dataset_for_discovery(db, dataset_id)
        data = ds.data_json
        if "time" not in data:
            raise ValueError("Dataset must contain a 'time' column.")
        t = np.asarray(data["time"], dtype=float)
        if system_id in MECHANICAL_SYSTEMS:
            spec = get_system_spec(system_id)
            if spec.supports_3d_euler:
                raise ValueError("PCAMD 2.0 operates on 2nd-order Lagrangian generalized coordinates q(t).")
            matched_coords = [c for c in spec.coordinates if c.name in data]
            if matched_coords:
                coord_names = [c.name for c in matched_coords]
                coord_units = [c.unit for c in matched_coords]
                vel_names = [c.vel_name for c in matched_coords]
            else:
                coord_names = [k for k in ("theta", "x", "y") if k in data]
                if not coord_names:
                    raise ValueError("Dataset contains no recognized coordinate columns.")
                coord_units = ["rad" if k.startswith("theta") else "m" for k in coord_names]
                vel_names = ["omega" if k == "theta" else f"v{k}" if k in ("x", "y") else f"{k}_dot" for k in coord_names]
        else:
            if "theta" in data:
                coord_names, coord_units, vel_names = ["theta"], ["rad"], ["omega"]
            elif "x" in data and "y" in data:
                coord_names, coord_units, vel_names = ["x", "y"], ["m", "m"], ["vx", "vy"]
            elif "x" in data:
                coord_names, coord_units, vel_names = ["x"], ["m"], ["vx"]
            else:
                numeric_cols = [k for k in data.keys() if k != "time"]
                if not numeric_cols:
                    raise ValueError("Dataset has no state columns.")
                coord_names = numeric_cols[:1]
                coord_units = ["m"]
                vel_names = [f"{coord_names[0]}_dot"]

        acc_names = [f"{v}_dot" for v in vel_names]
        Q_obs = np.column_stack([np.asarray(data[q], dtype=float) for q in coord_names])
        has_vel = use_velocities and all(v in data for v in vel_names)
        V_obs = np.column_stack([np.asarray(data[v], dtype=float) for v in vel_names]) if has_vel else None
        clean_Q = None
        clean_V = None
        params = parameters or (default_parameters(system_id) if system_id in MECHANICAL_SYSTEMS else {})
        ic_dict = {q: float(Q_obs[0, i]) for i, q in enumerate(coord_names)}
        if V_obs is not None:
            for i, v in enumerate(vel_names):
                ic_dict[v] = float(V_obs[0, i])
        else:
            dt_approx = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
            for i, v in enumerate(vel_names):
                ic_dict[v] = float((Q_obs[min(1, len(Q_obs) - 1), i] - Q_obs[0, i]) / max(dt_approx, 1e-6))
    else:
        spec = get_system_spec(system_id)
        if spec.supports_3d_euler:
            raise ValueError(
                "PCAMD 2.0 operates on 2nd-order generalized coordinates q(t); use PySINDy for 1st-order 3D Euler gyroscopic equations."
            )
        sim = run_simulation(
            system_id=system_id,
            parameters=parameters,
            initial_conditions=initial_conditions,
            t_end=t_end,
            dt=dt,
            integrator="dop853",
        )
        t = np.asarray(sim["time"], dtype=float)
        coord_names = [c.name for c in spec.coordinates]
        coord_units = [c.unit for c in spec.coordinates]
        vel_names = [c.vel_name for c in spec.coordinates]
        acc_names = [f"{v}_dot" for v in vel_names]
        clean_Q = np.column_stack([np.asarray(sim["states"][q], dtype=float) for q in coord_names])
        clean_V = np.column_stack([np.asarray(sim["states"][v], dtype=float) for v in vel_names])
        rng = np.random.default_rng(seed)
        if noise_std > 0:
            q_scales = np.maximum(np.std(clean_Q, axis=0), 1e-3)
            Q_obs = clean_Q + rng.normal(0.0, noise_std * q_scales, size=clean_Q.shape)
            if use_velocities:
                v_scales = np.maximum(np.std(clean_V, axis=0), 1e-3)
                V_obs = clean_V + rng.normal(0.0, noise_std * v_scales, size=clean_V.shape)
            else:
                V_obs = None
        else:
            Q_obs = clean_Q.copy()
            V_obs = clean_V.copy() if use_velocities else None
        params = sim["parameters"]
        ic_dict = sim["initial_conditions"]

    return {
        "t": t,
        "Q_obs": Q_obs,
        "V_obs": V_obs,
        "clean_Q": clean_Q,
        "clean_V": clean_V,
        "coord_names": coord_names,
        "coord_units": coord_units,
        "vel_names": vel_names,
        "acc_names": acc_names,
        "parameters": params,
        "initial_conditions": ic_dict,
    }


def _execute_pcamd_v2_payload(
    inputs: dict[str, Any],
    system_id: str,
    cfg: PCAMDV2Config,
) -> dict[str, Any]:
    """Run PCAMD 2.0 and convert outputs into JSON-safe stage diagnostics and rollouts."""
    t = inputs["t"]
    Q_obs = inputs["Q_obs"]
    V_obs = inputs["V_obs"]
    clean_Q = inputs["clean_Q"]
    clean_V = inputs["clean_V"]
    coord_names = inputs["coord_names"]
    coord_units = inputs["coord_units"]
    vel_names = inputs["vel_names"]
    acc_names = inputs["acc_names"]
    params = inputs["parameters"]
    ic_dict = inputs["initial_conditions"]
    dof = len(coord_names)

    # Discover strictly from observations (zero system_id or ground-truth passed)
    raw = discover_equations_pcamd_v2(
        t=t,
        Q_obs=Q_obs,
        coord_names=coord_names,
        coord_units=coord_units,
        vel_names=vel_names,
        acc_names=acc_names,
        V_obs=V_obs,
        config=cfg,
    )

    terms = raw["library_terms"]
    W = np.asarray(raw["weights"], dtype=float)
    smooth = adaptive_savgol_smooth_and_diff(
        t, Q_obs, V_obs=V_obs, enable_physical_time=cfg.enable_physical_time_smoothing
    )
    Q_sm = smooth["Q_smooth"]
    V_sm = smooth["V_smooth"]
    Q_dd = smooth["Q_ddot"]
    Theta_full = evaluate_library_matrix(terms, Q_sm, V_sm)
    col_norms = np.linalg.norm(Theta_full, axis=0)
    target_norms = np.maximum(np.linalg.norm(Q_dd, axis=0), 1e-12)

    library_metadata = []
    for j, term in enumerate(terms):
        coeffs = [float(W[j, c]) for c in range(dof)]
        norm_coeffs = [
            float(abs(W[j, c]) * col_norms[j] / target_norms[c]) if col_norms[j] > 1e-12 else 0.0
            for c in range(dof)
        ]
        try:
            term_latex = sp.latex(term.expr)
        except Exception:
            term_latex = term.name
        library_metadata.append({
            "name": term.name,
            "latex": term_latex,
            "dim": _format_dim(term.dim),
            "is_transcendental": bool(term.is_transcendental),
            "is_transcendental_valid": bool(term.is_transcendental_valid),
            "col_norm_l2": float(col_norms[j]),
            "coefficients": coeffs,
            "normalized_weights": norm_coeffs,
            "selected": any(abs(v) > 1e-12 for v in coeffs),
        })

    # Sample up to 8 evenly spaced rows of Theta for interactive feature matrix inspection
    n_rows = Theta_full.shape[0]
    row_indices = np.linspace(0, max(0, n_rows - 1), min(8, n_rows), dtype=int).tolist() if n_rows > 0 else []
    theta_preview = [
        {
            "t": round(float(t[r]), 4),
            "values": [round(float(Theta_full[r, j]), 5) for j in range(len(terms))],
        }
        for r in row_indices
    ]

    # Forward rollout on observed/training IC
    x0_train = np.concatenate([Q_sm[0], V_sm[0]])
    bound_limit = max(60.0, 25.0 * float(np.max(np.abs(Q_obs))))
    roll_train, train_bounded = safe_rollout_v2(terms, W, x0_train, t, bound_limit=bound_limit)
    ref_train_Q = clean_Q if clean_Q is not None else Q_obs
    train_rollout_rmse = (
        float(np.sqrt(np.mean((roll_train[:, :dof] - ref_train_Q) ** 2)))
        if (roll_train is not None and train_bounded)
        else None
    )

    # Unseen IC generalization test when benchmark system exists in library
    unseen_payload: dict[str, Any] = {"available": False}
    if system_id in MECHANICAL_SYSTEMS and not get_system_spec(system_id).supports_3d_euler:
        unseen_ic = dict(ic_dict)
        q0_name = coord_names[0]
        if q0_name in unseen_ic:
            unseen_ic[q0_name] = float(unseen_ic[q0_name]) * 0.75 + 0.25
        unseen_sim = run_simulation(
            system_id=system_id,
            parameters=params,
            initial_conditions=unseen_ic,
            t_end=float(t[-1]),
            dt=float(np.median(np.diff(t))) if len(t) > 1 else 0.01,
            integrator="dop853",
        )
        t_un = np.asarray(unseen_sim["time"], dtype=float)
        unseen_Q = np.column_stack([np.asarray(unseen_sim["states"][q], dtype=float) for q in coord_names])
        unseen_V = np.column_stack([np.asarray(unseen_sim["states"][v], dtype=float) for v in vel_names])
        x0_un = np.concatenate([unseen_Q[0], unseen_V[0]])
        roll_un, un_bounded = safe_rollout_v2(terms, W, x0_un, t_un, bound_limit=bound_limit)
        un_rmse = (
            float(np.sqrt(np.mean((roll_un[:, :dof] - unseen_Q) ** 2)))
            if (roll_un is not None and un_bounded)
            else None
        )
        unseen_payload = {
            "available": True,
            "initial_conditions": unseen_ic,
            "bounded": bool(un_bounded),
            "rollout_rmse": un_rmse,
            "time": t_un.tolist(),
            "ground_truth": {q: unseen_Q[:, i].tolist() for i, q in enumerate(coord_names)},
            "predicted": (
                {q: roll_un[:, i].tolist() for i, q in enumerate(coord_names)}
                if (roll_un is not None and un_bounded)
                else None
            ),
        }

    gt_equations = _ground_truth_equations(system_id, params) if system_id in MECHANICAL_SYSTEMS else []

    return {
        "method": "PCAMD 2.0",
        "system_id": system_id,
        "coord_names": coord_names,
        "coord_units": coord_units,
        "vel_names": vel_names,
        "acc_names": acc_names,
        "feature_names": raw["feature_names"],
        "weights_matrix": np.round(W, 6).tolist(),
        "equations": raw["equations"],
        "ground_truth_equations": gt_equations,
        "selected_summary": {
            **raw["selected_summary"],
            "train_rollout_rmse": train_rollout_rmse,
            "train_bounded": bool(train_bounded),
            "unseen_ic_rollout_rmse": unseen_payload.get("rollout_rmse"),
            "unseen_ic_bounded": unseen_payload.get("bounded"),
        },
        "smoothing": raw["smoothing"],
        "inferred_priors": raw["inferred_priors"],
        "candidate_ranking": raw["candidate_ranking"],
        "library_metadata": library_metadata,
        "theta_preview": theta_preview,
        "stage_data": {
            "time": t.tolist(),
            "raw_q": {q: Q_obs[:, i].tolist() for i, q in enumerate(coord_names)},
            "smooth_q": {q: Q_sm[:, i].tolist() for i, q in enumerate(coord_names)},
            "smooth_v": {v: V_sm[:, i].tolist() for i, v in enumerate(vel_names)},
            "estimated_acc": {a: Q_dd[:, i].tolist() for i, a in enumerate(acc_names)},
            "clean_q": {q: clean_Q[:, i].tolist() for i, q in enumerate(coord_names)} if clean_Q is not None else None,
            "rollout_q": (
                {q: roll_train[:, i].tolist() for i, q in enumerate(coord_names)}
                if (roll_train is not None and train_bounded)
                else None
            ),
        },
        "unseen_ic": unseen_payload,
    }


@router.post("/discovery/pcamd-v2")
def api_run_pcamd_v2(req: PCAMDV2Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        inputs = _prepare_pcamd_v2_inputs(
            db=db,
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            noise_std=req.noise_std,
            use_velocities=req.use_velocities,
            seed=req.seed,
        )
        cfg = PCAMDV2Config(
            poly_degree=req.poly_degree,
            enable_column_normalization=req.enable_column_normalization,
            enable_physical_time_smoothing=req.enable_physical_time_smoothing,
            enable_unit_gating=req.enable_unit_gating,
            enable_physical_constraints=req.enable_physical_constraints,
            enable_validation_ranking=req.enable_validation_ranking,
            enable_backward_pruning=req.enable_backward_pruning,
            enable_omp_candidates=req.enable_omp_candidates,
        )
        payload = _execute_pcamd_v2_payload(inputs, req.system_id, cfg)
        run = ModelRunRecord(
            run_type="pcamd_v2",
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            config_json=req.model_dump(),
            metrics_json=payload["selected_summary"],
            output_json={"equations": payload["equations"]},
        )
        db.add(run)
        db.commit()
        payload["run_id"] = run.id
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"PCAMD 2.0 discovery failed: {exc}") from exc


@router.post("/discovery/compare")
def api_compare_discovery(req: DiscoveryCompareRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Compare PySINDy STLSQ, PySINDy SR3, and PCAMD 2.0 under identical noisy observations."""
    try:
        inputs = _prepare_pcamd_v2_inputs(
            db=db,
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_end=req.t_end,
            dt=req.dt,
            noise_std=req.noise_std,
            use_velocities=True,
            seed=req.seed,
        )
        t = inputs["t"]
        Q_obs = inputs["Q_obs"]
        V_obs = inputs["V_obs"]
        coord_names = inputs["coord_names"]
        vel_names = inputs["vel_names"]
        params = inputs["parameters"]

        if V_obs is not None:
            obs_states = {
                **{q: Q_obs[:, i].tolist() for i, q in enumerate(coord_names)},
                **{v: V_obs[:, i].tolist() for i, v in enumerate(vel_names)},
            }
        else:
            dt_approx = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
            V_fd = np.gradient(Q_obs, dt_approx, axis=0)
            obs_states = {
                **{q: Q_obs[:, i].tolist() for i, q in enumerate(coord_names)},
                **{v: V_fd[:, i].tolist() for i, v in enumerate(vel_names)},
            }

        stlsq = run_sindy_discovery(
            system_id=req.system_id,
            parameters=params,
            initial_conditions=inputs["initial_conditions"],
            t_end=float(t[-1]),
            dt=float(np.median(np.diff(t))) if len(t) > 1 else req.dt,
            noise_std=req.noise_std,
            library_type=req.sindy_library_type,
            threshold=req.sindy_threshold,
            poly_degree=req.sindy_poly_degree,
            optimizer_type="stlsq",
            observed_t=t.tolist(),
            observed_states=obs_states,
            seed=req.seed,
        )
        sr3 = run_sindy_discovery(
            system_id=req.system_id,
            parameters=params,
            initial_conditions=inputs["initial_conditions"],
            t_end=float(t[-1]),
            dt=float(np.median(np.diff(t))) if len(t) > 1 else req.dt,
            noise_std=req.noise_std,
            library_type=req.sindy_library_type,
            threshold=req.sindy_threshold,
            poly_degree=req.sindy_poly_degree,
            optimizer_type="sr3",
            observed_t=t.tolist(),
            observed_states=obs_states,
            seed=req.seed,
        )
        pcamd2 = _execute_pcamd_v2_payload(inputs, req.system_id, PCAMDV2Config())

        return {
            "system_id": req.system_id,
            "noise_std": req.noise_std,
            "seed": req.seed,
            "shared_observation": {
                "time": t.tolist(),
                "primary_coord": coord_names[0],
                "observed": obs_states[coord_names[0]],
                "clean": inputs["clean_Q"][:, 0].tolist() if inputs["clean_Q"] is not None else None,
            },
            "ground_truth_equations": pcamd2["ground_truth_equations"],
            "methods": {
                "pysindy_stlsq": stlsq,
                "pysindy_sr3": sr3,
                "pcamd_v2": pcamd2,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Discovery comparison failed: {exc}") from exc


@router.get("/research/pcamd-benchmarks")
def api_research_pcamd_benchmarks() -> dict[str, Any]:
    """Serve verified empirical PCAMD v1 vs v2 benchmark & ablation data from saved artifacts."""
    root = Path(__file__).resolve().parents[2]
    v2_path = root / "benchmarks" / "pcamd_v2_results.json"
    v1_path = root / "benchmarks" / "audit_results.json"
    if not v2_path.exists():
        raise HTTPException(status_code=404, detail="PCAMD 2.0 benchmark artifact not found.")
    v2_data = json.loads(v2_path.read_text(encoding="utf-8"))
    v1_data = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else {}
    return {
        "metadata": v2_data.get("metadata", {}),
        "matched_library_comparison": v2_data.get("matched_library_comparison", {}),
        "native_pipeline_comparison": v2_data.get("native_pipeline_comparison", {}),
        "ablation_study": v2_data.get("ablation_study", {}),
        "probes": v2_data.get("probes", {}),
        "v1_audit_metadata": v1_data.get("metadata", {}),
    }


# ---------------------------------------------------------------------------
# Engine 4: Deep Learning (Lagrangian Neural Network)
# ---------------------------------------------------------------------------


@router.post("/deep-learning/lnn/train")
def api_train_lnn(req: LNNTrainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        observed_t = None
        observed_states = None
        if req.dataset_id:
            ds = _load_dataset_for_discovery(db, req.dataset_id)
            data = ds.data_json
            if "time" not in data:
                raise ValueError("Dataset must contain a 'time' column.")
            observed_t = data["time"]
            spec = get_system_spec(req.system_id)
            cand_keys = []
            for c in spec.coordinates:
                if c.name in data:
                    cand_keys.append(c.name)
                if c.vel_name in data:
                    cand_keys.append(c.vel_name)
            observed_states = {k: data[k] for k in cand_keys}

        res = train_and_evaluate_lnn(
            system_id=req.system_id,
            parameters=req.parameters,
            epochs=req.epochs,
            hidden_dim=req.hidden_dim,
            learning_rate=req.learning_rate,
            w_data=req.w_data,
            w_physics=req.w_physics,
            w_conservation=req.w_conservation,
            n_trajectories=req.n_trajectories,
            t_end=req.t_end,
            dt=req.dt,
            unseen_initial_conditions=req.unseen_initial_conditions,
            seed=req.seed,
            observed_t=observed_t,
            observed_states=observed_states,
        )
        run = ModelRunRecord(
            run_type="lnn",
            system_id=req.system_id,
            dataset_id=req.dataset_id,
            config_json=req.model_dump(),
            metrics_json=res["metrics"],
            output_json={"architecture": res["architecture"]},
        )
        db.add(run)
        db.commit()
        res["run_id"] = run.id
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"LNN training failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Engine 5: Computer Vision Motion Analysis
# ---------------------------------------------------------------------------


def _validate_video_id(video_id: str) -> str:
    if not video_id or not all(c.isalnum() or c in "-_" for c in video_id):
        raise HTTPException(status_code=400, detail="Invalid video_id format.")
    return video_id


_VISION_BUNDLE_CACHE: OrderedDict[str, tuple[dict[str, Any], dict[str, Any]]] = OrderedDict()
_VISION_BUNDLE_LOCK = Lock()
_MAX_VISION_BUNDLES = 16


def _cache_vision_bundle(video_id: str, meta: dict[str, Any], result: dict[str, Any]) -> None:
    with _VISION_BUNDLE_LOCK:
        if video_id in _VISION_BUNDLE_CACHE:
            _VISION_BUNDLE_CACHE.move_to_end(video_id)
        _VISION_BUNDLE_CACHE[video_id] = (meta, result)
        while len(_VISION_BUNDLE_CACHE) > _MAX_VISION_BUNDLES:
            _VISION_BUNDLE_CACHE.popitem(last=False)


def _save_vision_bundle(
    video_id: str,
    video_path: Path,
    config: dict[str, Any],
    result: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
    is_sample: bool = False,
) -> dict[str, Any]:
    settings = get_settings()
    meta_path = settings.upload_dir / f"{video_id}.meta.json"
    res_path = settings.upload_dir / f"{video_id}.result.json"
    result["video_id"] = video_id
    if ground_truth is not None:
        result["sample_ground_truth"] = ground_truth
        result["is_sample_calibration_video"] = is_sample
    if result and "trajectory" in result:
        if "experiment_understanding" not in result:
            result["experiment_understanding"] = build_experiment_understanding(result)
        if "hierarchical_math" not in result:
            result["hierarchical_math"] = build_hierarchical_math_formulation(result)
    meta = {
        "video_id": video_id,
        "video_path": str(video_path),
        "config": config,
        "ground_truth": ground_truth,
        "is_sample": is_sample,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    res_path.write_text(json.dumps(result), encoding="utf-8")
    _cache_vision_bundle(video_id, meta, result)
    return result


def _rehydrate_sample_bundle(video_id: str, need_analysis: bool = True) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Re-create deterministic synthetic sample assets if a stateless container lacks /tmp files."""
    matched_scenario: str | None = None
    for sc in ("double_pendulum", "bouncing_ball", "spring_mass", "projectile", "pendulum", "rotational", "collision"):
        if video_id.startswith(f"sample_{sc}_"):
            matched_scenario = sc
            break
    if matched_scenario is None:
        return None
    settings = get_settings()
    video_path = settings.upload_dir / f"{video_id}.mp4"
    sample_info = generate_sample_motion_video(video_path, scenario=matched_scenario)
    motion_model_map = {
        "projectile": "projectile",
        "pendulum": "pendulum",
        "spring_mass": "oscillator",
        "double_pendulum": "double_pendulum",
        "rotational": "rotational_motion",
        "bouncing_ball": "auto",
        "collision": "auto",
    }
    origin_map = {
        "projectile": "bottom_left",
        "pendulum": "top_center",
        "spring_mass": "first_frame",
        "double_pendulum": "top_center",
        "rotational": "top_center",
        "bouncing_ball": "bottom_left",
        "collision": "bottom_left",
    }
    eff_tracker = (
        "dual_color" if matched_scenario == "double_pendulum" else
        "auto_motion" if matched_scenario in ("bouncing_ball", "collision") else
        "color_hsv"
    )
    cfg = {
        "tracker_method": eff_tracker,
        "pixels_per_meter": sample_info["pixels_per_meter"],
        "origin_mode": origin_map[matched_scenario],
        "motion_model": motion_model_map[matched_scenario],
        "use_kalman": False,
        "is_calibrated": False,
    }
    if not need_analysis:
        meta = {
            "video_id": video_id,
            "video_path": str(video_path),
            "config": cfg,
            "ground_truth": sample_info["ground_truth"],
            "is_sample": True,
        }
        return meta, {}
    analysis = analyze_motion_video(
        video_path=video_path,
        tracker_method=eff_tracker,
        pixels_per_meter=None,
        origin_mode=origin_map[matched_scenario],
        motion_model=motion_model_map[matched_scenario],
        use_kalman=False,
        is_calibrated=False,
    )
    saved = _save_vision_bundle(
        video_id, video_path, cfg, analysis, ground_truth=sample_info["ground_truth"], is_sample=True
    )
    with _VISION_BUNDLE_LOCK:
        cached = _VISION_BUNDLE_CACHE.get(video_id)
        if cached is not None:
            return cached
    return {"video_id": video_id, "video_path": str(video_path), "config": cfg, "is_sample": True}, saved


def _load_vision_bundle(video_id: str, need_analysis: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    vid = _validate_video_id(video_id)
    with _VISION_BUNDLE_LOCK:
        cached = _VISION_BUNDLE_CACHE.get(vid)
        if cached is not None and (cached[1] or not need_analysis):
            _VISION_BUNDLE_CACHE.move_to_end(vid)
            return cached
    settings = get_settings()
    meta_path = settings.upload_dir / f"{vid}.meta.json"
    res_path = settings.upload_dir / f"{vid}.result.json"
    if not meta_path.exists():
        hydrated = _rehydrate_sample_bundle(vid, need_analysis=need_analysis)
        if hydrated is not None:
            return hydrated
        raise HTTPException(status_code=404, detail=f"Video session '{video_id}' not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    if res or not need_analysis:
        _cache_vision_bundle(vid, meta, res)
    return meta, res


@router.post("/vision/upload")
async def api_vision_upload(
    file: UploadFile = File(...),
    tracker_method: str = Form("auto_motion"),
    pixels_per_meter: float | None = Form(100.0),
    fps_override: float | None = Form(None),
    origin_mode: str = Form("bottom_left"),
    motion_model: str = Form("auto"),
    hsv_h_min: int = Form(5),
    hsv_s_min: int = Form(100),
    hsv_v_min: int = Form(100),
    hsv_h_max: int = Form(30),
    hsv_s_max: int = Form(255),
    hsv_v_max: int = Form(255),
    use_kalman: bool = Form(False),
    compensate_camera_motion: bool = Form(True),
    smoothing_method: str = Form("savgol"),
    is_calibrated: bool = Form(True),
    calib_p1_x: float | None = Form(None),
    calib_p1_y: float | None = Form(None),
    calib_p2_x: float | None = Form(None),
    calib_p2_y: float | None = Form(None),
    calib_length_m: float | None = Form(None),
    ref_bbox_json: str | None = Form(None),
    ref_length_m: float | None = Form(None),
    lens_k1: float = Form(0.0),
    camera_tilt_deg: float = Form(0.0),
    roi_json: str | None = Form(None),
    target_boxes_json: str | None = Form(None),
    target_points_json: str | None = Form(None),
    object_masses_json: str | None = Form(None),
    manual_points_json: str | None = Form(None),
) -> dict[str, Any]:
    settings = get_settings()
    suffix = (Path(file.filename or "upload.mp4").suffix or ".mp4").lower()
    if suffix not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail=f"Unsupported video format '{suffix}'. Upload MP4, AVI, or MOV.")
    video_id = f"vid_{uuid.uuid4().hex[:10]}"
    dest = settings.upload_dir / f"{video_id}{suffix}"
    content = await file.read()
    dest.write_bytes(content)

    try:
        calib_p1 = (calib_p1_x, calib_p1_y) if calib_p1_x is not None and calib_p1_y is not None else None
        calib_p2 = (calib_p2_x, calib_p2_y) if calib_p2_x is not None and calib_p2_y is not None else None
        roi_parsed = tuple(int(v) for v in json.loads(roi_json)) if roi_json else None
        ref_bbox_parsed = tuple(float(v) for v in json.loads(ref_bbox_json)) if ref_bbox_json else None
        tboxes_parsed = [tuple(int(x) for x in b) for b in json.loads(target_boxes_json)] if target_boxes_json else None
        tpoints_parsed = [tuple(float(x) for x in p) for p in json.loads(target_points_json)] if target_points_json else None
        masses_parsed = [float(m) for m in json.loads(object_masses_json)] if object_masses_json else None
        manual_parsed = (
            {int(k): (float(v[0]), float(v[1])) for k, v in json.loads(manual_points_json).items()}
            if manual_points_json
            else None
        )
        analysis = analyze_motion_video(
            video_path=dest,
            tracker_method=tracker_method,
            pixels_per_meter=pixels_per_meter,
            fps_override=fps_override,
            origin_mode=origin_mode,
            motion_model=motion_model,
            hsv_lower=(hsv_h_min, hsv_s_min, hsv_v_min),
            hsv_upper=(hsv_h_max, hsv_s_max, hsv_v_max),
            use_kalman=use_kalman,
            compensate_camera_motion=compensate_camera_motion,
            smoothing_method=smoothing_method,
            is_calibrated=is_calibrated,
            calib_point1=calib_p1,
            calib_point2=calib_p2,
            calib_length_m=calib_length_m,
            ref_bbox_px=ref_bbox_parsed,  # type: ignore[arg-type]
            ref_length_m=ref_length_m,
            lens_k1=lens_k1,
            camera_tilt_deg=camera_tilt_deg,
            roi=roi_parsed,  # type: ignore[arg-type]
            target_boxes=tboxes_parsed,  # type: ignore[arg-type]
            target_points=tpoints_parsed,  # type: ignore[arg-type]
            object_masses=masses_parsed,
            manual_points=manual_parsed,
        )
        cfg = {
            "tracker_method": tracker_method,
            "pixels_per_meter": pixels_per_meter,
            "fps_override": fps_override,
            "origin_mode": origin_mode,
            "motion_model": motion_model,
            "hsv_lower": [hsv_h_min, hsv_s_min, hsv_v_min],
            "hsv_upper": [hsv_h_max, hsv_s_max, hsv_v_max],
            "use_kalman": use_kalman,
            "compensate_camera_motion": compensate_camera_motion,
            "smoothing_method": smoothing_method,
            "is_calibrated": is_calibrated,
            "calib_point1": list(calib_p1) if calib_p1 else None,
            "calib_point2": list(calib_p2) if calib_p2 else None,
            "calib_length_m": calib_length_m,
            "lens_k1": lens_k1,
            "camera_tilt_deg": camera_tilt_deg,
            "roi": list(roi_parsed) if roi_parsed else None,
            "manual_points": {str(k): list(v) for k, v in (manual_parsed or {}).items()},
        }
        out = _save_vision_bundle(video_id, dest, cfg, analysis, is_sample=False)
        frames_map = extract_compact_playback_frames(
            dest, out.get("trajectory", {}).get("frame_indices", [])
        )
        return {**out, "client_frames_b64": frames_map}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Video analysis failed: {exc}") from exc


@router.post("/vision/analyze-frames")
def api_vision_analyze_frames(req: VisionFramesAnalyzeRequest) -> dict[str, Any]:
    """Assemble browser-extracted JPEG frames into a trackable sequence and run OpenCV analysis."""
    settings = get_settings()
    video_id = f"vid_{uuid.uuid4().hex[:10]}"
    dest = settings.upload_dir / f"{video_id}.mp4"
    try:
        assemble_frames_to_mp4(req.frames_b64, dest, fps=req.fps)
        calib_p1 = (
            (float(req.calib_point1[0]), float(req.calib_point1[1]))
            if req.calib_point1 and len(req.calib_point1) == 2
            else None
        )
        calib_p2 = (
            (float(req.calib_point2[0]), float(req.calib_point2[1]))
            if req.calib_point2 and len(req.calib_point2) == 2
            else None
        )
        roi_parsed = tuple(int(v) for v in req.roi) if req.roi and len(req.roi) == 4 else None
        manual_parsed = (
            {int(k): (float(v[0]), float(v[1])) for k, v in req.manual_points.items()}
            if req.manual_points
            else None
        )
        hsv_lo = (int(req.hsv_lower[0]), int(req.hsv_lower[1]), int(req.hsv_lower[2]))
        hsv_hi = (int(req.hsv_upper[0]), int(req.hsv_upper[1]), int(req.hsv_upper[2]))
        tboxes = [tuple(int(x) for x in b) for b in req.target_boxes if len(b) == 4] if req.target_boxes else None
        tpoints = [tuple(float(x) for x in p) for p in req.target_points if len(p) == 2] if req.target_points else None
        h_img = [tuple(float(x) for x in p) for p in req.homography_img_pts] if req.homography_img_pts else None
        h_world = [tuple(float(x) for x in p) for p in req.homography_world_pts_m] if req.homography_world_pts_m else None
        ref_bb = tuple(float(x) for x in req.ref_bbox_px) if req.ref_bbox_px and len(req.ref_bbox_px) == 4 else None
        analysis = analyze_motion_video(
            video_path=dest,
            tracker_method=req.tracker_method,
            pixels_per_meter=req.pixels_per_meter,
            fps_override=req.fps,
            origin_mode=req.origin_mode,
            motion_model=req.motion_model,
            hsv_lower=hsv_lo,
            hsv_upper=hsv_hi,
            use_kalman=req.use_kalman,
            compensate_camera_motion=req.compensate_camera_motion,
            smoothing_method=req.smoothing_method,
            is_calibrated=req.is_calibrated,
            calib_point1=calib_p1,
            calib_point2=calib_p2,
            calib_length_m=req.calib_length_m,
            homography_img_pts=h_img,  # type: ignore[arg-type]
            homography_world_pts_m=h_world,  # type: ignore[arg-type]
            ref_bbox_px=ref_bb,  # type: ignore[arg-type]
            ref_length_m=req.ref_length_m,
            lens_k1=req.lens_k1,
            camera_tilt_deg=req.camera_tilt_deg,
            roi=roi_parsed,  # type: ignore[arg-type]
            target_boxes=tboxes,  # type: ignore[arg-type]
            target_points=tpoints,  # type: ignore[arg-type]
            object_masses=req.object_masses,
            manual_points=manual_parsed,
        )
        if analysis.get("video_metadata"):
            analysis["video_metadata"]["filename"] = req.filename
        cfg = {
            "tracker_method": req.tracker_method,
            "pixels_per_meter": req.pixels_per_meter,
            "fps_override": req.fps,
            "origin_mode": req.origin_mode,
            "motion_model": req.motion_model,
            "hsv_lower": list(hsv_lo),
            "hsv_upper": list(hsv_hi),
            "use_kalman": req.use_kalman,
            "is_calibrated": req.is_calibrated,
            "calib_point1": list(calib_p1) if calib_p1 else None,
            "calib_point2": list(calib_p2) if calib_p2 else None,
            "calib_length_m": req.calib_length_m,
            "camera_tilt_deg": req.camera_tilt_deg,
            "roi": list(roi_parsed) if roi_parsed else None,
            "manual_points": {str(k): list(v) for k, v in (manual_parsed or {}).items()},
        }
        out = _save_vision_bundle(video_id, dest, cfg, analysis, is_sample=False)
        frames_map = extract_compact_playback_frames(
            dest, out.get("trajectory", {}).get("frame_indices", [])
        )
        return {**out, "client_frames_b64": frames_map}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Frame sequence analysis failed: {exc}") from exc


@router.post("/vision/sample")
def api_vision_sample(req: SampleVisionRequest) -> dict[str, Any]:
    settings = get_settings()
    video_id = f"sample_{req.scenario}_{uuid.uuid4().hex[:6]}"
    video_path = settings.upload_dir / f"{video_id}.mp4"
    try:
        sample_info = generate_sample_motion_video(video_path, scenario=req.scenario)
        motion_model_map = {
            "projectile": "projectile",
            "pendulum": "pendulum",
            "spring_mass": "oscillator",
            "double_pendulum": "double_pendulum",
            "rotational": "rotational_motion",
            "bouncing_ball": "auto",
            "collision": "auto",
        }
        origin_map = {
            "projectile": "bottom_left",
            "pendulum": "top_center",
            "spring_mass": "first_frame",
            "double_pendulum": "top_center",
            "rotational": "top_center",
            "bouncing_ball": "bottom_left",
            "collision": "bottom_left",
        }
        eff_tracker = (
            "dual_color" if (req.scenario == "double_pendulum" and req.tracker_method == "color_hsv") else
            "auto_motion" if (req.scenario in ("bouncing_ball", "collision") and req.tracker_method == "color_hsv") else
            req.tracker_method
        )
        eff_motion = req.motion_model or motion_model_map[req.scenario]
        analysis = analyze_motion_video(
            video_path=video_path,
            tracker_method=eff_tracker,
            pixels_per_meter=sample_info["pixels_per_meter"] if req.is_calibrated else None,
            origin_mode=origin_map[req.scenario],
            motion_model=eff_motion,
            use_kalman=req.use_kalman,
            compensate_camera_motion=req.compensate_camera_motion,
            smoothing_method=req.smoothing_method,
            is_calibrated=req.is_calibrated,
        )
        cfg = {
            "tracker_method": eff_tracker,
            "pixels_per_meter": sample_info["pixels_per_meter"] if req.is_calibrated else None,
            "origin_mode": origin_map[req.scenario],
            "motion_model": eff_motion,
            "use_kalman": req.use_kalman,
            "is_calibrated": req.is_calibrated,
        }
        out = _save_vision_bundle(
            video_id, video_path, cfg, analysis, ground_truth=sample_info["ground_truth"], is_sample=True
        )
        frames_map = extract_compact_playback_frames(
            video_path, out.get("trajectory", {}).get("frame_indices", [])
        )
        return {**out, "client_frames_b64": frames_map}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Sample video tracking failed: {exc}") from exc


@router.get("/vision/video/{video_id}")
def api_vision_stream(video_id: str) -> FileResponse:
    meta, _ = _load_vision_bundle(video_id)
    vpath = Path(meta["video_path"])
    if not vpath.exists():
        raise HTTPException(status_code=404, detail="Video file not found on disk.")
    return FileResponse(path=vpath, filename=vpath.name)


@router.get("/vision/frame/{video_id}/{frame_idx}")
def api_vision_frame(
    video_id: str,
    frame_idx: int,
    show_overlay: bool = Query(True),
    fmt: str = Query("png"),
) -> Response:
    meta, res = _load_vision_bundle(video_id, need_analysis=show_overlay)
    vpath = Path(meta["video_path"])
    overlay: dict[str, Any] | None = None
    if show_overlay and res:
        traj = res.get("trajectory", {})
        f_list = traj.get("frame_indices", [])
        if frame_idx in f_list:
            pos = f_list.index(frame_idx)
            pu = traj.get("pixel_u", [])
            pv = traj.get("pixel_v", [])
            overlay = {
                "trail": [[pu[i], pv[i]] for i in range(pos + 1)],
                "point": [pu[pos], pv[pos]],
            }
            su = traj.get("secondary_pixel_u")
            sv = traj.get("secondary_pixel_v")
            if su and sv and pos < len(su):
                overlay["secondary_trail"] = [[su[i], sv[i]] for i in range(pos + 1)]
                overlay["secondary_point"] = [su[pos], sv[pos]]
        cfg = meta.get("config", {})
        if cfg.get("calib_point1") and cfg.get("calib_point2"):
            overlay = overlay or {}
            overlay["calib_p1"] = cfg["calib_point1"]
            overlay["calib_p2"] = cfg["calib_point2"]
    try:
        fmt_norm = fmt.lower().strip()
        raw = render_video_frame_png(vpath, frame_idx, overlay=overlay, fmt=fmt_norm)
        media = "image/jpeg" if fmt_norm in ("jpg", "jpeg") else "image/png"
        return Response(content=raw, media_type=media)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Frame read failed: {exc}") from exc


@router.post("/vision/reanalyze/{video_id}")
def api_vision_reanalyze(video_id: str, req: VisionReanalyzeRequest) -> dict[str, Any]:
    meta, _ = _load_vision_bundle(video_id)
    vpath = Path(meta["video_path"])
    try:
        calib_p1 = (float(req.calib_point1[0]), float(req.calib_point1[1])) if req.calib_point1 and len(req.calib_point1) == 2 else None
        calib_p2 = (float(req.calib_point2[0]), float(req.calib_point2[1])) if req.calib_point2 and len(req.calib_point2) == 2 else None
        hsv_lo = tuple(int(v) for v in (req.hsv_lower or [5, 100, 100]))
        hsv_hi = tuple(int(v) for v in (req.hsv_upper or [30, 255, 255]))
        roi_t = tuple(int(v) for v in req.roi) if req.roi and len(req.roi) == 4 else None
        manual_map = (
            {int(k): (float(v[0]), float(v[1])) for k, v in req.manual_points.items()}
            if req.manual_points
            else None
        )
        tboxes = [tuple(int(x) for x in b) for b in req.target_boxes if len(b) == 4] if req.target_boxes else None
        tpoints = [tuple(float(x) for x in p) for p in req.target_points if len(p) == 2] if req.target_points else None
        h_img = [tuple(float(x) for x in p) for p in req.homography_img_pts] if req.homography_img_pts else None
        h_world = [tuple(float(x) for x in p) for p in req.homography_world_pts_m] if req.homography_world_pts_m else None
        ref_bb = tuple(float(x) for x in req.ref_bbox_px) if req.ref_bbox_px and len(req.ref_bbox_px) == 4 else None
        analysis = analyze_motion_video(
            video_path=vpath,
            tracker_method=req.tracker_method,
            pixels_per_meter=req.pixels_per_meter,
            fps_override=req.fps_override,
            origin_mode=req.origin_mode,
            motion_model=req.motion_model,
            hsv_lower=hsv_lo,  # type: ignore[arg-type]
            hsv_upper=hsv_hi,  # type: ignore[arg-type]
            use_kalman=req.use_kalman,
            compensate_camera_motion=req.compensate_camera_motion,
            smoothing_method=req.smoothing_method,
            is_calibrated=req.is_calibrated,
            calib_point1=calib_p1,
            calib_point2=calib_p2,
            calib_length_m=req.calib_length_m,
            homography_img_pts=h_img,  # type: ignore[arg-type]
            homography_world_pts_m=h_world,  # type: ignore[arg-type]
            ref_bbox_px=ref_bb,  # type: ignore[arg-type]
            ref_length_m=req.ref_length_m,
            lens_k1=req.lens_k1,
            camera_tilt_deg=req.camera_tilt_deg,
            roi=roi_t,  # type: ignore[arg-type]
            target_boxes=tboxes,  # type: ignore[arg-type]
            target_points=tpoints,  # type: ignore[arg-type]
            object_masses=req.object_masses,
            manual_points=manual_map,
        )
        cfg = req.model_dump()
        out = _save_vision_bundle(
            video_id,
            vpath,
            cfg,
            analysis,
            ground_truth=meta.get("ground_truth"),
            is_sample=bool(meta.get("is_sample")),
        )
        frames_map = extract_compact_playback_frames(
            vpath, out.get("trajectory", {}).get("frame_indices", [])
        )
        return {**out, "client_frames_b64": frames_map}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Reanalysis failed: {exc}") from exc


@router.get("/vision/export-csv/{video_id}")
def api_vision_export_csv(video_id: str) -> Response:
    _, res = _load_vision_bundle(video_id)
    traj = res.get("trajectory", {})
    times = traj.get("time", [])
    if not times:
        raise HTTPException(status_code=400, detail="No extracted trajectory available to export.")

    buf = io.StringIO()
    writer = csv.writer(buf)
    metric_ok = bool(traj.get("metric_units_available"))
    headers = ["frame", "time_s", "confidence", "pixel_u", "pixel_v", "vx_px_s", "vy_px_s", "ax_px_s2", "ay_px_s2"]
    if metric_ok:
        headers.extend(["x_m", "y_m", "vx_m_s", "vy_m_s", "ax_m_s2", "ay_m_s2"])
    if "theta" in traj:
        headers.extend(["theta_rad", "omega_rad_s", "alpha_rad_s2"])
    if "theta1" in traj and "theta2" in traj:
        headers.extend(["theta1_rad", "theta2_rad", "omega1_rad_s", "omega2_rad_s"])
    writer.writerow(headers)

    for i in range(len(times)):
        row: list[Any] = [
            traj["frame_indices"][i],
            traj["time"][i],
            traj["confidence"][i],
            traj["pixel_u"][i],
            traj["pixel_v"][i],
            traj["vx_px_s"][i],
            traj["vy_px_s"][i],
            traj["ax_px_s2"][i],
            traj["ay_px_s2"][i],
        ]
        if metric_ok:
            row.extend([traj["x"][i], traj["y"][i], traj["vx"][i], traj["vy"][i], traj["ax"][i], traj["ay"][i]])
        if "theta" in traj:
            row.extend([traj["theta"][i], traj["omega"][i], traj["alpha"][i]])
        if "theta1" in traj and "theta2" in traj:
            row.extend([traj["theta1"][i], traj["theta2"][i], traj["omega1"][i], traj["omega2"][i]])
        writer.writerow(row)

    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{video_id}_kinematics.csv"'},
    )


@router.post("/vision/to-physics/{video_id}")
def api_vision_to_physics(
    video_id: str,
    req: VisionToPhysicsRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Send tracked motion data directly to Dataset storage, PCAMD 2.0, SINDy, Parameter Estimation, Simulation & Validation."""
    if req.analysis_snapshot and req.analysis_snapshot.get("trajectory", {}).get("time"):
        res = req.analysis_snapshot
        meta = {"video_id": video_id, "ground_truth": res.get("sample_ground_truth")}
    else:
        meta, res = _load_vision_bundle(video_id)
    traj = res.get("trajectory", {})
    if not traj or not traj.get("time"):
        raise HTTPException(status_code=400, detail="Video has no extracted trajectory.")

    vmeta = res.get("video_metadata", {})
    mc = res.get("motion_classification", {})
    pinf = res.get("parameter_inference", {})
    metric_ok = bool(traj.get("metric_units_available"))

    raw_cat = (req.system_id or pinf.get("motion_model") or mc.get("predicted_category") or "general").lower().strip()
    cat_to_sys = {
        "projectile": "projectile",
        "simple_pendulum": "simple_pendulum",
        "pendulum": "simple_pendulum",
        "oscillator": "damped_spring_mass",
        "spring_mass": "spring_mass",
        "damped_spring_mass": "damped_spring_mass",
        "damped_oscillation": "damped_spring_mass",
        "double_pendulum": "double_pendulum",
        "rotational_motion": "rotating_rigid_body",
        "rotational": "rotating_rigid_body",
        "rotating_rigid_body": "rotating_rigid_body",
    }
    resolved_sys_id = cat_to_sys.get(raw_cat, raw_cat)

    t_list = [float(v) for v in traj["time"]]
    ds_data: dict[str, list[float]] = {"time": t_list}
    sim_params: dict[str, float] | None = None
    sim_ic: dict[str, float] | None = None

    if resolved_sys_id == "simple_pendulum":
        if "theta" not in traj:
            raise HTTPException(status_code=400, detail="Angular track 'theta' is not available. Re-analyze with motion_model='pendulum'.")
        if not metric_ok and not req.allow_dimensionless_pendulum:
            raise HTTPException(status_code=400, detail="Calibrate pixel scale first before running metric physics discovery.")
        ds_data["theta"] = [float(v) for v in traj["theta"]]
        ds_data["omega"] = [float(v) for v in traj["omega"]]
        est = pinf.get("estimated", {})
        sim_params = {
            "m": 1.0,
            "l": float(est.get("rod_length_m") or 1.2),
            "g": float(est.get("implied_g_m_s2") or 9.81),
            "b": 0.0,
        }
        sim_ic = {"theta": float(traj["theta"][0]), "omega": float(traj["omega"][0])}
    elif resolved_sys_id == "double_pendulum":
        if "theta1" not in traj or "theta2" not in traj:
            raise HTTPException(status_code=400, detail="Dual-bob angular tracks unavailable. Re-analyze with tracker_method='dual_color'.")
        ds_data["theta1"] = [float(v) for v in traj["theta1"]]
        ds_data["theta2"] = [float(v) for v in traj["theta2"]]
        ds_data["omega1"] = [float(v) for v in traj["omega1"]]
        ds_data["omega2"] = [float(v) for v in traj["omega2"]]
        est = pinf.get("estimated", {})
        sim_params = {
            "m1": 1.0,
            "m2": 1.0,
            "l1": float(est.get("l1_approx_m") or 1.0),
            "l2": float(est.get("l2_approx_m") or 1.0),
            "g": 9.81,
        }
        sim_ic = {
            "theta1": float(traj["theta1"][0]),
            "theta2": float(traj["theta2"][0]),
            "omega1": float(traj["omega1"][0]),
            "omega2": float(traj["omega2"][0]),
        }
    elif resolved_sys_id == "rotating_rigid_body":
        if "theta" not in traj:
            raise HTTPException(status_code=400, detail="Rotational angular track 'theta' is not available. Re-analyze with motion_model='rotational_motion'.")
        ds_data["theta"] = [float(v) for v in traj["theta"]]
        ds_data["omega"] = [float(v) for v in traj["omega"]]
        est = pinf.get("estimated", {})
        sim_params = {"I": 1.5, "tau": float(est.get("mean_alpha_rad_s2", 0.0)) * 1.5, "b_rot": 0.0}
        sim_ic = {"theta": float(traj["theta"][0]), "omega": float(traj["omega"][0])}
    elif resolved_sys_id in ("spring_mass", "damped_spring_mass"):
        if not metric_ok:
            raise HTTPException(status_code=400, detail="Metric calibration required to send linear displacement (m) to AI Discovery.")
        x_raw = np.asarray(traj["x"], dtype=float)
        y_raw = np.asarray(traj["y"], dtype=float)
        # Center around mean equilibrium along dominant axis (or horizontal x if predominantly horizontal)
        x_c = x_raw - float(np.mean(x_raw))
        vx_arr = np.asarray(traj["vx"], dtype=float)
        if np.ptp(y_raw) > 1.5 * np.ptp(x_raw):
            coords = np.column_stack([x_raw - np.mean(x_raw), y_raw - np.mean(y_raw)])
            _, evecs = np.linalg.eigh(np.cov(coords.T))
            ax = evecs[:, -1]
            x_c = coords @ ax
            vx_arr = np.column_stack([traj["vx"], traj["vy"]]) @ ax
        ds_data["x"] = [float(v) for v in x_c]
        ds_data["vx"] = [float(v) for v in vx_arr]
        est = pinf.get("estimated", {})
        sim_params = {
            "m": 1.0,
            "k": max(0.1, float(est.get("k_over_m_approx") or 10.0)),
            "c": max(0.0, float(est.get("c_over_m_approx") or 0.0)),
        }
        if resolved_sys_id == "damped_spring_mass":
            sim_params.update({"F0": 0.0, "omega_d": 1.0})
        sim_ic = {"x": float(ds_data["x"][0]), "vx": float(ds_data["vx"][0])}
    elif resolved_sys_id in ("collision_bouncing", "unknown", "linear_motion", "circular_motion", "nonlinear_motion", "chaotic_motion", "rolling_motion", "coupled_oscillation", "general"):
        if metric_ok and "x" in traj and "y" in traj:
            ds_data["x"] = [float(v) for v in traj["x"]]
            ds_data["y"] = [float(v) for v in traj["y"]]
            ds_data["vx"] = [float(v) for v in traj["vx"]]
            ds_data["vy"] = [float(v) for v in traj["vy"]]
        elif "theta" in traj:
            ds_data["theta"] = [float(v) for v in traj["theta"]]
            ds_data["omega"] = [float(v) for v in traj["omega"]]
        else:
            # Dimensionless normalized image-plane coordinates for data-driven unknown physics
            w_px = max(float(vmeta.get("width_px") or 640.0), 1.0)
            u_arr = np.asarray(traj["pixel_u"], dtype=float)
            ds_data["q"] = [float((val - np.mean(u_arr)) / w_px) for val in u_arr]
            ds_data["q_dot"] = [float(v / w_px) for v in traj["vx_px_s"]]
    else:
        if not metric_ok:
            raise HTTPException(
                status_code=400,
                detail="Calibrate the video with a known length reference before converting pixel coordinates into physical equations.",
            )
        ds_data["x"] = [float(v) for v in traj["x"]]
        ds_data["y"] = [float(v) for v in traj["y"]]
        ds_data["vx"] = [float(v) for v in traj["vx"]]
        ds_data["vy"] = [float(v) for v in traj["vy"]]
        if resolved_sys_id == "projectile":
            est = pinf.get("estimated", {})
            sim_params = {"m": 1.0, "g": max(0.5, float(est.get("gravity_g_m_s2") or 9.81)), "c_drag": 0.0}
            sim_ic = {
                "x": float(traj["x"][0]),
                "y": float(traj["y"][0]),
                "vx": float(est.get("vx0_m_s") or traj["vx"][0]),
                "vy": float(est.get("vy0_m_s") or traj["vy"][0]),
            }

    ds = DatasetRecord(
        name=req.dataset_name or f"Vision Track: {vmeta.get('filename', video_id)} ({resolved_sys_id})",
        source_type="vision",
        system_id=resolved_sys_id if resolved_sys_id in MECHANICAL_SYSTEMS else None,
        columns_json=list(ds_data.keys()),
        row_count=len(t_list),
        metadata_json={
            "video_id": video_id,
            "is_calibrated": metric_ok,
            "pixels_per_meter": vmeta.get("pixels_per_meter"),
            "tracker_method": vmeta.get("tracker_method"),
            "motion_category": mc.get("predicted_category"),
        },
        data_json=ds_data,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    inputs = _prepare_pcamd_v2_inputs(
        db=db,
        system_id=resolved_sys_id,
        dataset_id=ds.id,
        parameters=sim_params,
        initial_conditions=sim_ic,
        t_end=float(t_list[-1]),
        dt=float(np.median(np.diff(t_list))) if len(t_list) > 1 else 0.033,
        noise_std=req.noise_override,
        use_velocities=True,
        seed=42,
    )
    pcamd_v2_res = _execute_pcamd_v2_payload(inputs, resolved_sys_id, PCAMDV2Config())

    sindy_res: dict[str, Any] | None = None
    param_est_res: dict[str, Any] | None = None
    sim_replay: dict[str, Any] | None = None
    validation_res: dict[str, Any] | None = None

    if resolved_sys_id in MECHANICAL_SYSTEMS:
        try:
            obs_states = {k: ds_data[k] for k in ds_data if k != "time"}
            sindy_res = run_sindy_discovery(
                system_id=resolved_sys_id,
                parameters=sim_params,
                initial_conditions=sim_ic,
                t_end=float(t_list[-1]),
                dt=float(np.median(np.diff(t_list))) if len(t_list) > 1 else 0.033,
                noise_std=0.01,
                observed_t=t_list,
                observed_states=obs_states,
            )
        except Exception as exc:
            sindy_res = {"error": str(exc)}

        try:
            pos_keys = [c.name for c in get_system_spec(resolved_sys_id).coordinates if c.name in ds_data]
            if pos_keys:
                param_est_res = estimate_parameters(
                    system_id=resolved_sys_id,
                    true_parameters=sim_params,
                    initial_conditions=sim_ic,
                    observed_t=t_list,
                    observed_positions={k: ds_data[k] for k in pos_keys},
                )
        except Exception as exc:
            param_est_res = {"error": str(exc)}

        try:
            sim_replay = run_simulation(
                system_id=resolved_sys_id,
                parameters=sim_params,
                initial_conditions=sim_ic,
                t_end=float(t_list[-1]),
                dt=max(0.005, float(np.median(np.diff(t_list))) if len(t_list) > 1 else 0.033),
                integrator="dop853",
            )
            ai_metrics = {
                "rollout_rmse": pcamd_v2_res["selected_summary"].get("train_rollout_rmse") or 0.0,
                "physical_consistency_score": pcamd_v2_res["selected_summary"].get("physical_consistency_score"),
            }
            validation_res = validate_simulation(sim_replay, ai_metrics=ai_metrics)
        except Exception as exc:
            validation_res = {"error": str(exc)}

    # Competing experimental physics models (Chronological 70/30 holdout)
    competition_res = run_model_competition(
        traj=traj,
        motion_category=str(mc.get("predicted_category") or raw_cat),
        is_calibrated=metric_ok,
        collision_analysis=res.get("collision_analysis"),
        system_id_hint=resolved_sys_id if resolved_sys_id in MECHANICAL_SYSTEMS else None,
    )

    hier_math = build_hierarchical_math_formulation(
        analysis=res,
        competition_res=competition_res,
        pcamd_v2_res=pcamd_v2_res,
        sindy_res=sindy_res,
        system_id=resolved_sys_id if resolved_sys_id in MECHANICAL_SYSTEMS else None,
    )

    comparison_3way = compare_theory_experiment_ai(
        traj=traj,
        competition_res=competition_res,
        sim_replay=sim_replay,
        pcamd_v2_res=pcamd_v2_res,
        sindy_res=sindy_res,
        system_id=resolved_sys_id,
    )

    enriched_understanding = build_experiment_understanding(
        res,
        competition_res=competition_res,
        discovery_res={"pcamd_v2": pcamd_v2_res, "validation": validation_res},
    )

    markdown_report = build_research_report_20(
        video_id=video_id,
        dataset_id=ds.id,
        resolved_sys_id=resolved_sys_id,
        analysis=res,
        understanding=enriched_understanding,
        competition_res=competition_res,
        hier_math=hier_math,
        pcamd_v2_res=pcamd_v2_res,
        sindy_res=sindy_res,
        param_est_res=param_est_res,
        sim_replay=sim_replay,
        comparison_3way=comparison_3way,
        validation_res=validation_res,
    )

    experiment_config = {
        "video_id": video_id,
        "dataset_id": ds.id,
        "system_id": resolved_sys_id,
        "is_calibrated": metric_ok,
        "video_metadata": vmeta,
        "vision_config": meta.get("config", {}),
        "estimated_parameters": sim_params,
        "estimated_initial_conditions": sim_ic,
        "best_competition_model": (competition_res.get("best_model") or {}).get("model_id"),
    }

    run_rec = ModelRunRecord(
        run_type="vision_physics",
        system_id=resolved_sys_id if resolved_sys_id in MECHANICAL_SYSTEMS else "unknown",
        dataset_id=ds.id,
        config_json=experiment_config,
        metrics_json={
            "val_rollout_nrmse": (pcamd_v2_res.get("selected_summary") or {}).get("val_rollout_nrmse"),
            "physical_consistency_score": (pcamd_v2_res.get("selected_summary") or {}).get("physical_consistency_score"),
            "best_competition_val_rmse": (competition_res.get("best_model") or {}).get("val_rmse"),
        },
        output_json={
            "pcamd_equations": pcamd_v2_res.get("equations", []),
            "motion_category": mc.get("predicted_category"),
        },
    )
    db.add(run_rec)
    db.commit()

    return {
        "video_id": video_id,
        "dataset_id": ds.id,
        "run_id": run_rec.id,
        "system_id": resolved_sys_id,
        "is_calibrated": metric_ok,
        "estimated_parameters": sim_params,
        "estimated_initial_conditions": sim_ic,
        "pcamd_v2": pcamd_v2_res,
        "sindy": sindy_res,
        "parameter_estimation": param_est_res,
        "simulation": sim_replay,
        "validation": validation_res,
        "experiment_understanding": enriched_understanding,
        "model_competition": competition_res,
        "hierarchical_math": hier_math,
        "theory_experiment_ai_comparison": comparison_3way,
        "experiment_config": experiment_config,
        "markdown_report": markdown_report,
    }


class LivePrelimRequest(BaseModel):
    time: list[float]
    u_px: list[float]
    v_px: list[float]
    pixels_per_meter: float | None = None
    is_calibrated: bool = False
    width_px: int = 640
    height_px: int = 480


@router.post("/vision/live-prelim")
def api_vision_live_prelim(req: LivePrelimRequest) -> dict[str, Any]:
    """Fast real-time preliminary motion identification & kinematics from streaming webcam coordinates."""
    t = np.asarray(req.time, dtype=float)
    u = np.asarray(req.u_px, dtype=float)
    v = np.asarray(req.v_px, dtype=float)
    if len(t) < 6 or len(u) != len(t) or len(v) != len(t):
        return {"is_preliminary": True, "ready": False, "reason": "Capture at least 6 frames to compute live kinematics."}
    # Convert v to bottom-left positive y for physics semantics
    y_px = float(req.height_px) - v
    vx_px = np.gradient(u, t)
    vy_px = np.gradient(y_px, t)
    ax_px = np.gradient(vx_px, t)
    ay_px = np.gradient(vy_px, t)

    mc = classify_motion_observations(t, u, v)
    ppm = float(req.pixels_per_meter) if (req.is_calibrated and req.pixels_per_meter and req.pixels_per_meter > 0) else None
    prelim: dict[str, Any] = {
        "dominant_freq_hz": None,
        "gravity_g_m_s2": None,
        "mean_speed": float(np.mean(np.hypot(vx_px, vy_px)) / ppm) if ppm else float(np.mean(np.hypot(vx_px, vy_px))),
    }
    if mc["predicted_category"] == "projectile" and ppm and len(t) >= 8:
        poly = np.polyfit(t - t[0], (y_px / ppm), 2)
        prelim["gravity_g_m_s2"] = float(-2.0 * poly[0])
    elif mc["predicted_category"] in ("simple_pendulum", "spring_mass", "damped_oscillation") and len(t) >= 12:
        dt_m = float(np.median(np.diff(t)))
        mag = np.abs(np.fft.rfft(u - np.mean(u)))
        freqs = np.fft.rfftfreq(len(t), d=max(dt_m, 1e-4))
        if len(mag) > 2:
            prelim["dominant_freq_hz"] = float(freqs[int(np.argmax(mag[1:]) + 1)])

    return {
        "is_preliminary": True,
        "ready": True,
        "status_note": "Preliminary real-time estimate — record & run PCAMD 2.0 for validated physical discovery.",
        "motion_classification": mc,
        "preliminary_estimates": prelim,
        "units": "m" if ppm else "px",
        "series": {
            "time": t.tolist(),
            "x": ((u - u[0]) / ppm).tolist() if ppm else u.tolist(),
            "y": (y_px / ppm).tolist() if ppm else y_px.tolist(),
            "vx": (vx_px / ppm).tolist() if ppm else vx_px.tolist(),
            "vy": (vy_px / ppm).tolist() if ppm else vy_px.tolist(),
            "ax": (ax_px / ppm).tolist() if ppm else ax_px.tolist(),
            "ay": (ay_px / ppm).tolist() if ppm else ay_px.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Datasets & Storage
# ---------------------------------------------------------------------------


@router.post("/datasets")
def api_create_dataset(req: DatasetCreateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not req.data:
        raise HTTPException(status_code=400, detail="Dataset 'data' cannot be empty.")
    lengths = [len(v) for v in req.data.values()]
    row_count = min(lengths) if lengths else 0
    ds = DatasetRecord(
        name=req.name,
        source_type=req.source_type,
        system_id=req.system_id,
        columns_json=list(req.data.keys()),
        row_count=row_count,
        metadata_json=req.metadata or {},
        data_json=req.data,
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return {
        "id": ds.id,
        "name": ds.name,
        "source_type": ds.source_type,
        "system_id": ds.system_id,
        "columns": ds.columns_json,
        "row_count": ds.row_count,
        "created_at": ds.created_at.isoformat(),
    }


@router.get("/datasets")
def api_list_datasets(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.scalars(select(DatasetRecord).order_by(desc(DatasetRecord.created_at))).all()
    return {
        "datasets": [
            {
                "id": r.id,
                "name": r.name,
                "source_type": r.source_type,
                "system_id": r.system_id,
                "columns": r.columns_json,
                "row_count": r.row_count,
                "metadata": r.metadata_json,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@router.get("/datasets/{dataset_id}")
def api_get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    ds = db.get(DatasetRecord, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return {
        "id": ds.id,
        "name": ds.name,
        "source_type": ds.source_type,
        "system_id": ds.system_id,
        "columns": ds.columns_json,
        "row_count": ds.row_count,
        "metadata": ds.metadata_json,
        "data": ds.data_json,
        "created_at": ds.created_at.isoformat(),
    }


@router.delete("/datasets/{dataset_id}")
def api_delete_dataset(dataset_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    ds = db.get(DatasetRecord, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    db.delete(ds)
    db.commit()
    return {"deleted": dataset_id}


# ---------------------------------------------------------------------------
# Engine 6: LLM Scientific Assistant
# ---------------------------------------------------------------------------


@router.post("/assistant/chat")
def api_assistant_chat(req: AssistantChatRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    ctx = dict(req.verified_context or {})
    system_id = req.system_id

    if req.experiment_id:
        exp = db.get(ExperimentRecord, req.experiment_id)
        if not exp:
            raise HTTPException(status_code=404, detail=f"Experiment '{req.experiment_id}' not found.")
        system_id = system_id or exp.system_id
        for key, val in (
            ("derivation", exp.derivation_json),
            ("simulation", exp.simulation_json),
            ("validation", exp.validation_json),
            ("discovery", exp.discovery_json),
            ("deep_learning", exp.deep_learning_json),
            ("vision", exp.vision_json),
        ):
            if val and key not in ctx:
                ctx[key] = val

    history_rows = db.scalars(
        select(ChatMessageRecord)
        .where(ChatMessageRecord.session_id == req.session_id)
        .order_by(ChatMessageRecord.created_at)
    ).all()
    history = [{"role": m.role, "content": m.content} for m in history_rows]

    result = ask_scientific_assistant(
        user_message=req.message,
        system_id=system_id,
        verified_context=ctx,
        conversation_history=history,
    )

    user_rec = ChatMessageRecord(
        session_id=req.session_id,
        experiment_id=req.experiment_id,
        role="user",
        mode="user",
        content=req.message,
    )
    asst_rec = ChatMessageRecord(
        session_id=req.session_id,
        experiment_id=req.experiment_id,
        role="assistant",
        mode=result["mode"],
        content=result["answer"],
        verified_facts_json=result["verified_facts"],
    )
    db.add(user_rec)
    db.add(asst_rec)
    db.commit()

    return {
        "session_id": req.session_id,
        "mode": result["mode"],
        "gemini_configured": result["gemini_configured"],
        "model": result.get("model"),
        "error": result.get("error"),
        "answer": result["answer"],
        "verified_facts": result["verified_facts"],
    }


@router.get("/assistant/history/{session_id}")
def api_assistant_history(session_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.scalars(
        select(ChatMessageRecord)
        .where(ChatMessageRecord.session_id == session_id)
        .order_by(ChatMessageRecord.created_at)
    ).all()
    return {
        "session_id": session_id,
        "messages": [
            {
                "id": r.id,
                "role": r.role,
                "mode": r.mode,
                "content": r.content,
                "verified_facts": r.verified_facts_json,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# End-to-End Scientific Experiments & History / Reports
# ---------------------------------------------------------------------------


@router.post("/experiments/run-workflow")
def api_run_workflow(req: WorkflowRunRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Execute complete DYNAMIQ workflow: Define/Dataset -> Derive -> Simulate -> Discover -> Validate -> Explain."""
    try:
        spec = get_system_spec(req.system_id)
        params = dict(default_parameters(req.system_id))
        if req.parameters:
            params.update({k: float(v) for k, v in req.parameters.items() if k in params})
        ic = dict(default_initial_conditions(req.system_id))
        if req.initial_conditions:
            ic.update({k: float(v) for k, v in req.initial_conditions.items() if k in ic})

        dataset_meta = None
        if req.dataset_id:
            ds = _load_dataset_for_discovery(db, req.dataset_id)
            dataset_meta = {"id": ds.id, "name": ds.name, "source_type": ds.source_type, "metadata": ds.metadata_json}
            ds_data = ds.data_json
            if "time" in ds_data and len(ds_data["time"]) > 1:
                for c in spec.coordinates:
                    if c.name in ds_data and len(ds_data[c.name]) > 0:
                        ic[c.name] = float(ds_data[c.name][0])
                    if c.vel_name in ds_data and len(ds_data[c.vel_name]) > 0:
                        ic[c.vel_name] = float(ds_data[c.vel_name][0])

        # 1. Symbolic Derivation
        derivation = derive_system_equations(req.system_id, params)

        # 2. Numerical Simulation
        simulation = run_simulation(
            system_id=req.system_id,
            parameters=params,
            initial_conditions=ic,
            t_end=req.t_end,
            dt=req.dt,
            integrator=req.integrator,
        )

        # 3. AI Equation Discovery (PCAMD 2.0, PCAMD v1, or PySINDy — including dataset source)
        method_key = req.discovery_method.lower().strip()
        observed_t = None
        observed_pos = None
        observed_states = None
        if req.dataset_id:
            ds = _load_dataset_for_discovery(db, req.dataset_id)
            ds_data = ds.data_json
            observed_t = ds_data.get("time")
            pos_cols = [c.name for c in spec.coordinates if c.name in ds_data]
            observed_pos = {k: ds_data[k] for k in pos_cols} if pos_cols else None
            st_cols = []
            for c in spec.coordinates:
                if c.name in ds_data:
                    st_cols.append(c.name)
                if c.vel_name in ds_data:
                    st_cols.append(c.vel_name)
            observed_states = {k: ds_data[k] for k in st_cols} if st_cols else None

        if method_key == "pcamd_v2" and not spec.supports_3d_euler:
            inputs = _prepare_pcamd_v2_inputs(
                db=db,
                system_id=req.system_id,
                dataset_id=req.dataset_id,
                parameters=params,
                initial_conditions=ic,
                t_end=float(simulation["duration"]),
                dt=float(simulation["dt"]),
                noise_std=req.noise_std,
                use_velocities=True,
                seed=42,
            )
            discovery = _execute_pcamd_v2_payload(inputs, req.system_id, PCAMDV2Config())
            ai_metrics = {
                "rollout_rmse": (
                    discovery["selected_summary"].get("unseen_ic_rollout_rmse")
                    or discovery["selected_summary"].get("train_rollout_rmse")
                    or 0.0
                ),
                "physical_consistency_score": discovery["selected_summary"]["physical_consistency_score"],
            }
        elif method_key == "pcamd" and not spec.supports_3d_euler:
            discovery = run_pcamd_discovery(
                system_id=req.system_id,
                parameters=params,
                initial_conditions=ic,
                t_end=float(simulation["duration"]),
                dt=float(simulation["dt"]),
                noise_std=req.noise_std,
                observed_t=observed_t,
                observed_positions=observed_pos,
            )
            ai_metrics = {
                "rollout_rmse": discovery["generalization_unseen_ic"]["pcamd_unseen_rollout_rmse"] or 0.0,
                "physical_consistency_score": discovery["best_candidate"]["physical_consistency_score"],
            }
        else:
            discovery = run_sindy_discovery(
                system_id=req.system_id,
                parameters=params,
                initial_conditions=ic,
                t_end=float(simulation["duration"]),
                dt=float(simulation["dt"]),
                noise_std=req.noise_std,
                observed_t=observed_t,
                observed_states=observed_states,
            )
            ai_metrics = {
                "rollout_rmse": discovery["metrics"]["unseen_ic_rollout_rmse"] or 0.0,
                "derivative_r2": discovery["metrics"]["derivative_r2"],
            }

        # 4. Physics Validation
        validation = validate_simulation(simulation, ai_metrics=ai_metrics)

        # 5. Assistant Summary
        assistant_summary = None
        assistant_mode = None
        if req.run_assistant_summary:
            vctx: dict[str, Any] = {
                "derivation": derivation,
                "simulation": simulation,
                "validation": validation,
            }
            if method_key == "pcamd_v2" and "selected_summary" in discovery:
                vctx["pcamd_v2"] = discovery
            else:
                vctx["discovery"] = discovery
            asst = ask_scientific_assistant(
                user_message=(
                    f"Summarize the derivation, numerical simulation, equation discovery, "
                    f"and physics validation results for {spec.name}."
                ),
                system_id=req.system_id,
                verified_context=vctx,
            )
            assistant_summary = asst["answer"]
            assistant_mode = asst["mode"]

        # Store compact simulation summary (downsampled time-series <= 250 pts for DB speed)
        stride = max(1, len(simulation["time"]) // 250)
        sim_compact = {
            **simulation,
            "time": simulation["time"][::stride],
            "states": {k: v[::stride] for k, v in simulation["states"].items()},
            "accelerations": {k: v[::stride] for k, v in simulation["accelerations"].items()},
            "cartesian": {k: v[::stride] for k, v in simulation["cartesian"].items()},
            "energy": {
                **simulation["energy"],
                "kinetic": simulation["energy"]["kinetic"][::stride],
                "potential": simulation["energy"]["potential"][::stride],
                "total": simulation["energy"]["total"][::stride],
                "non_conservative_power": simulation["energy"]["non_conservative_power"][::stride],
                "non_conservative_work": simulation["energy"]["non_conservative_work"][::stride],
            },
        }

        disc_compact = {k: v for k, v in discovery.items() if k not in ("trajectories", "stage_data")}
        exp = ExperimentRecord(
            title=req.title or f"{spec.name} Autonomous Discovery Workflow",
            system_id=req.system_id,
            status="completed",
            parameters_json=params,
            initial_conditions_json=ic,
            derivation_json=derivation,
            simulation_json=sim_compact,
            validation_json=validation,
            discovery_json=disc_compact,
            vision_json=dataset_meta,
            assistant_summary=assistant_summary,
        )
        db.add(exp)
        db.commit()
        db.refresh(exp)

        return {
            "experiment_id": exp.id,
            "title": exp.title,
            "system_id": exp.system_id,
            "dataset": dataset_meta,
            "derivation": derivation,
            "simulation": simulation,
            "discovery": discovery,
            "validation": validation,
            "assistant_summary": assistant_summary,
            "assistant_mode": assistant_mode,
            "markdown_report": _build_experiment_markdown_report(exp),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Workflow failed: {exc}") from exc


@router.post("/experiments")
def api_create_experiment(req: ExperimentCreateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    spec = get_system_spec(req.system_id)
    exp = ExperimentRecord(
        title=req.title,
        system_id=spec.id,
        parameters_json=req.parameters or default_parameters(spec.id),
        initial_conditions_json=req.initial_conditions or default_initial_conditions(spec.id),
        notes=req.notes,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return {"id": exp.id, "title": exp.title, "system_id": exp.system_id, "created_at": exp.created_at.isoformat()}


@router.get("/experiments")
def api_list_experiments(db: Session = Depends(get_db)) -> dict[str, Any]:
    exps = db.scalars(select(ExperimentRecord).order_by(desc(ExperimentRecord.created_at))).all()
    return {
        "experiments": [
            {
                "id": e.id,
                "title": e.title,
                "system_id": e.system_id,
                "status": e.status,
                "parameters": e.parameters_json,
                "initial_conditions": e.initial_conditions_json,
                "validation_status": (e.validation_json or {}).get("overall_status"),
                "has_derivation": e.derivation_json is not None,
                "has_simulation": e.simulation_json is not None,
                "has_discovery": e.discovery_json is not None,
                "created_at": e.created_at.isoformat(),
            }
            for e in exps
        ]
    }


@router.get("/experiments/{experiment_id}")
def api_get_experiment(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    exp = db.get(ExperimentRecord, experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return {
        "id": exp.id,
        "title": exp.title,
        "system_id": exp.system_id,
        "status": exp.status,
        "notes": exp.notes,
        "parameters": exp.parameters_json,
        "initial_conditions": exp.initial_conditions_json,
        "derivation": exp.derivation_json,
        "simulation": exp.simulation_json,
        "validation": exp.validation_json,
        "discovery": exp.discovery_json,
        "deep_learning": exp.deep_learning_json,
        "vision": exp.vision_json,
        "assistant_summary": exp.assistant_summary,
        "created_at": exp.created_at.isoformat(),
        "updated_at": exp.updated_at.isoformat(),
    }


@router.delete("/experiments/{experiment_id}")
def api_delete_experiment(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    exp = db.get(ExperimentRecord, experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    db.delete(exp)
    db.commit()
    return {"deleted": experiment_id}


def _build_experiment_markdown_report(exp: ExperimentRecord) -> str:
    """Format a complete Markdown experiment report for preview and download."""
    lines: list[str] = [
        f"# DYNAMIQ Experiment Report: {exp.title}",
        f"- **Experiment ID:** `{exp.id}`",
        f"- **Mechanical System:** `{exp.system_id}`",
        f"- **Created:** {exp.created_at.isoformat()}",
        f"- **Parameters:** `{exp.parameters_json}`",
        f"- **Initial Conditions:** `{exp.initial_conditions_json}`",
    ]
    if exp.derivation_json:
        lines.append("\n## Mathematical Derivation")
        lines.append(f"- Kinetic Energy: `{exp.derivation_json.get('kinetic_energy', {}).get('expr')}`")
        lines.append(f"- Potential Energy: `{exp.derivation_json.get('potential_energy', {}).get('expr')}`")
        for g in exp.derivation_json.get("governing_equations", []):
            lines.append(f"- Governing ODE: `{g.get('explicit_expr')}`")
    if exp.simulation_json:
        en = exp.simulation_json.get("energy", {})
        lines.append("\n## Numerical Simulation")
        lines.append(f"- Integrator: `{exp.simulation_json.get('integrator')}`, dt = `{exp.simulation_json.get('dt')}` s")
        lines.append(f"- Energy: initial = `{en.get('initial_energy')}` J, final = `{en.get('final_energy')}` J, max rel drift = `{en.get('max_rel_drift')}`")
    if exp.validation_json:
        lines.append("\n## Physics Validation")
        lines.append(f"- Overall Status: **{exp.validation_json.get('overall_status', '').upper()}**")
        for c in exp.validation_json.get("checks", []):
            lines.append(f"- {c['name']}: `{c['status']}` — {c['summary']}")
    if exp.discovery_json:
        lines.append("\n## AI Equation Discovery")
        lines.append(f"- Method: `{exp.discovery_json.get('method')}`")
        best = exp.discovery_json.get("best_candidate", {})
        eqs = exp.discovery_json.get("discovered_equations") or exp.discovery_json.get("equations") or best.get("equations", [])
        for eq in eqs:
            lines.append(f"- Discovered: `{eq.get('equation')}`")
    if exp.assistant_summary:
        lines.append("\n## Scientific Assistant Interpretation")
        lines.append(exp.assistant_summary)
    return "\n".join(lines)


@router.get("/experiments/{experiment_id}/report")
def api_experiment_report(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    exp = db.get(ExperimentRecord, experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")

    return {
        "experiment_id": exp.id,
        "title": exp.title,
        "markdown_report": _build_experiment_markdown_report(exp),
    }


@router.get("/runs")
def api_list_model_runs(db: Session = Depends(get_db)) -> dict[str, Any]:
    runs = db.scalars(select(ModelRunRecord).order_by(desc(ModelRunRecord.created_at)).limit(50)).all()
    return {
        "runs": [
            {
                "id": r.id,
                "run_type": r.run_type,
                "system_id": r.system_id,
                "dataset_id": r.dataset_id,
                "metrics": r.metrics_json,
                "output": r.output_json,
                "created_at": r.created_at.isoformat(),
            }
            for r in runs
        ]
    }
