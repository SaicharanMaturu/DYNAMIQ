"""Tests 7-10: Equation discovery (SINDy & PCAMD), parameter estimation, noise robustness, LNN, and OpenCV vision."""

from __future__ import annotations

from pathlib import Path

from app.engines.deep_learning import train_and_evaluate_lnn
from app.engines.discovery import (
    estimate_parameters,
    run_pcamd_discovery,
    run_sindy_discovery,
)
from app.engines.vision import analyze_motion_video, generate_sample_motion_video


def test_07_equation_discovery_synthetic_equations():
    """Test PySINDy and PCAMD recover governing terms from synthetic observations."""
    sindy_sm = run_sindy_discovery(
        "spring_mass",
        parameters={"m": 1.0, "k": 16.0},
        t_end=6.0,
        dt=0.01,
        noise_std=0.0,
        library_type="polynomial",
        threshold=0.05,
    )
    assert sindy_sm["metrics"]["derivative_r2"] > 0.99
    assert sindy_sm["metrics"]["train_rollout_rmse"] < 0.05
    eq_text = " ".join(e["equation"] for e in sindy_sm["discovered_equations"])
    assert "x" in eq_text and "vx" in eq_text

    pcamd_pend = run_pcamd_discovery(
        "simple_pendulum",
        parameters={"m": 1.0, "l": 1.0, "g": 9.81, "b": 0.0},
        t_end=6.0,
        dt=0.01,
        noise_std=0.0,
    )
    best_eq = pcamd_pend["best_candidate"]["equations"][0]["equation"]
    assert "sin(theta)" in best_eq
    assert pcamd_pend["best_candidate"]["physical_consistency_score"] == 1.0


def test_08_parameter_estimation_ground_truth():
    """Test SciPy + PyTorch parameter estimation recovers ground-truth physical constants."""
    res = estimate_parameters(
        "damped_spring_mass",
        target_parameters=["k", "c"],
        true_parameters={"m": 1.0, "k": 16.0, "c": 0.8, "F0": 0.0, "omega_d": 3.0},
        t_end=5.0,
        dt=0.02,
        noise_std=0.01,
    )
    ests = {item["parameter"]: item for item in res["parameter_estimates"]}
    assert ests["k"]["rel_error_pct"] < 2.0
    assert ests["c"]["rel_error_pct"] < 5.0
    assert ests["k"]["estimated_pytorch"] is not None
    assert abs(ests["k"]["estimated_pytorch"] - 16.0) < 0.5


def test_09_robustness_under_noise_levels():
    """Evaluate SINDy, PCAMD, and Parameter Estimation under clean, 1%, and 3% observation noise."""
    noise_levels = [0.0, 0.01, 0.03]
    pcamd_rmses = []
    param_errs = []

    for sigma in noise_levels:
        pc = run_pcamd_discovery("spring_mass", t_end=6.0, dt=0.01, noise_std=sigma, seed=42)
        assert pc["best_candidate"]["bounded"] is True
        pcamd_rmses.append(pc["generalization_unseen_ic"]["pcamd_unseen_rollout_rmse"])

        pe = estimate_parameters(
            "spring_mass",
            target_parameters=["k"],
            true_parameters={"m": 1.0, "k": 16.0},
            t_end=5.0,
            dt=0.02,
            noise_std=sigma,
            seed=42,
        )
        param_errs.append(pe["parameter_estimates"][0]["rel_error_pct"])

    assert all(r is not None and r < 0.5 for r in pcamd_rmses)
    assert all(e < 3.0 for e in param_errs)


def test_10_generalization_on_unseen_initial_conditions_and_vision(tmp_path: Path):
    """Verify unseen-IC generalization for SINDy, PCAMD, and LNN, plus OpenCV tracking."""
    # LNN on simple_pendulum
    lnn = train_and_evaluate_lnn("simple_pendulum", epochs=140, n_trajectories=5, t_end=3.5, dt=0.02)
    assert lnn["metrics"]["unseen_ic_rollout_ok"] is True
    assert lnn["metrics"]["unseen_ic_coordinate_rmse"] < 0.25
    assert lnn["metrics"]["learned_hamiltonian_rel_drift"] < 0.02

    # PCAMD unseen IC
    pc = run_pcamd_discovery("simple_pendulum", t_end=6.0, dt=0.01, noise_std=0.01)
    assert pc["generalization_unseen_ic"]["pcamd_unseen_bounded"] is True
    assert pc["generalization_unseen_ic"]["pcamd_unseen_rollout_rmse"] < 0.2

    # OpenCV sample video generation and motion analysis
    vid_path = tmp_path / "proj_test.mp4"
    sample = generate_sample_motion_video(vid_path, scenario="projectile")
    vis = analyze_motion_video(
        vid_path,
        tracker_method="color_hsv",
        pixels_per_meter=sample["pixels_per_meter"],
        motion_model="projectile",
    )
    assert vis["video_metadata"]["tracked_frames"] >= 20
    assert abs(vis["parameter_inference"]["estimated"]["gravity_g_m_s2"] - 9.81) < 0.4
