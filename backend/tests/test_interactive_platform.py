"""Phase 15: End-to-End Interactive Scientific Platform & Video-to-Physics Tests.

All synthetic test videos rendered below are explicitly labeled synthetic calibration
fixtures driven by DYNAMIQ ground-truth ODE trajectories to allow exact accuracy checks.
"""

from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient

from app.engines.derivation import derive_custom_lagrangian, derive_system_equations
from app.engines.simulation import compare_numerical_solvers, compute_rk4_step_trace
from app.main import app


client = TestClient(app)


def test_13_sympy_visual_derivation_steps() -> None:
    """Verify multi-step visual SymPy derivation structure (Previous -> Operation -> Result)."""
    pend = derive_system_equations("simple_pendulum", {"m": 1.0, "l": 1.5, "g": 9.81, "b": 0.0})
    vsteps = pend["visual_steps"]
    assert len(vsteps) >= 9
    assert vsteps[0]["step"] == 1
    assert "theta" in vsteps[0]["plain_english"]
    assert "sin" in vsteps[-1]["result_latex"]
    assert all(
        {"previous_latex", "operation", "result_latex", "plain_english", "physical_interpretation", "highlighted_variables", "animation_focus"}.issubset(s.keys())
        for s in vsteps
    )

    euler = derive_system_equations("euler_rigid_body")
    assert len(euler["visual_steps"]) == 4

    custom = derive_custom_lagrangian(
        coordinates=["q"],
        kinetic_energy_expr="1/2 * m * q_dot^2",
        potential_energy_expr="1/2 * k * q^2",
    )
    assert len(custom["visual_steps"]) >= 3


def test_14_numerical_rk4_trace_and_solver_comparison() -> None:
    """Verify 1st-order z-reduction, single-step RK4 slopes (k1..k4), and 5-solver benchmark API."""
    trace = compute_rk4_step_trace("damped_spring_mass", dt=0.05, n_steps=15)
    assert len(trace["z_mapping"]) == 2
    assert len(trace["steps"]) == 15
    s0 = trace["steps"][0]
    for k_stage in ("k1", "k2", "k3", "k4", "weighted_slope", "y_next", "y_ref"):
        assert k_stage in s0
        assert "x" in s0[k_stage] and "vx" in s0[k_stage]
    assert s0["abs_error_l2"] < 1e-4

    comp_resp = client.post(
        "/api/numerical/compare",
        json={"system_id": "simple_pendulum", "t_end": 3.0, "dt": 0.02},
    )
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    methods = {c["integrator"]: c for c in comp_data["comparisons"]}
    assert set(["rk4", "verlet", "rk45", "dop853", "radau"]).issubset(methods.keys())
    assert methods["rk4"]["rmse_vs_dop853"] < 1e-4


def test_15_pcamd_v2_api_fair_comparison_and_benchmarks() -> None:
    """Verify PCAMD 2.0 API serialization, identical-data STLSQ/SR3 comparison, and benchmark loader."""
    p2_resp = client.post(
        "/api/discovery/pcamd-v2",
        json={"system_id": "simple_pendulum", "t_end": 6.0, "dt": 0.05, "noise_std": 0.02, "seed": 42},
    )
    assert p2_resp.status_code == 200
    p2 = p2_resp.json()
    assert any("sin(theta)" in eq["equation"] for eq in p2["equations"])
    assert p2["selected_summary"]["unseen_ic_bounded"] is True
    assert p2["selected_summary"]["unseen_ic_rollout_rmse"] < 0.05
    assert len(p2["theta_preview"]) > 0
    assert any(m["selected"] for m in p2["library_metadata"])

    cmp_resp = client.post(
        "/api/discovery/compare",
        json={"system_id": "spring_mass", "t_end": 6.0, "dt": 0.01, "noise_std": 0.01, "seed": 42},
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert set(cmp_data["methods"].keys()) == {"pysindy_stlsq", "pysindy_sr3", "pcamd_v2"}

    bench_resp = client.get("/api/research/pcamd-benchmarks")
    assert bench_resp.status_code == 200
    bdata = bench_resp.json()
    assert "simple_pendulum" in bdata["matched_library_comparison"]
    assert "full_pcamd_v2" in bdata["ablation_study"]["simple_pendulum"]["0.03"]


def test_16_synthetic_video_to_physics_all_scenarios_and_calibration() -> None:
    """Test synthetic test fixtures: projectile, pendulum (uncalibrated->calibrated->PCAMD), spring_mass, double_pendulum."""
    # A. Synthetic Projectile Video (calibrated)
    proj_resp = client.post(
        "/api/vision/sample",
        json={"scenario": "projectile", "tracker_method": "color_hsv", "is_calibrated": True},
    )
    assert proj_resp.status_code == 200
    proj = proj_resp.json()
    vid_p = proj["video_id"]
    assert proj["motion_classification"]["predicted_category"] == "projectile"
    assert abs(proj["parameter_inference"]["estimated"]["gravity_g_m_s2"] - 9.81) < 0.5
    assert proj["parameter_inference"]["estimated"]["parabolic_r2"] > 0.99

    frame_resp = client.get(f"/api/vision/frame/{vid_p}/5")
    assert frame_resp.status_code == 200 and frame_resp.headers["content-type"] == "image/png"
    csv_resp = client.get(f"/api/vision/export-csv/{vid_p}")
    assert csv_resp.status_code == 200 and "x_m,y_m" in csv_resp.text

    # B. Synthetic Simple Pendulum Video: Strict Uncalibrated Guard -> 2-Pt Calibration -> PCAMD 2.0
    pend_uncal = client.post(
        "/api/vision/sample",
        json={"scenario": "pendulum", "tracker_method": "color_hsv", "is_calibrated": False},
    ).json()
    vid_pend = pend_uncal["video_id"]
    assert pend_uncal["trajectory"]["metric_units_available"] is False
    assert "rod_length_m" not in pend_uncal["parameter_inference"]["estimated"]
    assert len(pend_uncal["parameter_inference"]["unavailable_without_calibration"]) > 0
    uncal_csv = client.get(f"/api/vision/export-csv/{vid_pend}").text
    assert "vx_m_s" not in uncal_csv and "vx_px_s" in uncal_csv

    # Now apply 2-point ruler matching the 150 px/m pendulum scale + manual override on frame 3
    pend_cal_resp = client.post(
        f"/api/vision/reanalyze/{vid_pend}",
        json={
            "tracker_method": "color_hsv",
            "motion_model": "auto",
            "is_calibrated": True,
            "calib_point1": [100.0, 100.0],
            "calib_point2": [250.0, 100.0],
            "calib_length_m": 1.0,
            "origin_mode": "top_center",
            "manual_points": {"3": pend_uncal["trajectory"]["pixel_u"][3:4] + pend_uncal["trajectory"]["pixel_v"][3:4]},
        },
    )
    assert pend_cal_resp.status_code == 200
    pend_cal = pend_cal_resp.json()
    assert pend_cal["trajectory"]["metric_units_available"] is True
    assert math.isclose(pend_cal["video_metadata"]["pixels_per_meter"], 150.0, rel_tol=1e-3)
    assert abs(pend_cal["parameter_inference"]["estimated"]["rod_length_m"] - 1.2) < 0.15
    assert abs(pend_cal["parameter_inference"]["estimated"]["implied_g_m_s2"] - 9.81) < 1.2

    # Send Pendulum Video Track -> PCAMD 2.0 + SINDy + Validation + Report
    v2p_resp = client.post(f"/api/vision/to-physics/{vid_pend}", json={})
    assert v2p_resp.status_code == 200
    v2p = v2p_resp.json()
    assert v2p["system_id"] == "simple_pendulum"
    assert any("sin(theta)" in eq["equation"] for eq in v2p["pcamd_v2"]["equations"])
    assert "PCAMD 2.0" in v2p["markdown_report"]

    # C. Synthetic Spring-Mass Video
    sm_resp = client.post(
        "/api/vision/sample",
        json={"scenario": "spring_mass", "tracker_method": "color_hsv", "is_calibrated": True},
    )
    assert sm_resp.status_code == 200
    sm = sm_resp.json()
    assert abs(sm["parameter_inference"]["estimated"]["k_over_m_approx"] - 16.0) / 16.0 < 0.25

    # D. Synthetic Double Pendulum Dual-Bob Video Tracking
    dp_resp = client.post(
        "/api/vision/sample",
        json={"scenario": "double_pendulum", "tracker_method": "dual_color", "is_calibrated": True},
    )
    assert dp_resp.status_code == 200
    dp = dp_resp.json()
    assert "theta1" in dp["trajectory"] and "theta2" in dp["trajectory"]
    assert "secondary_pixel_u" in dp["trajectory"]
