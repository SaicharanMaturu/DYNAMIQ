"""Unit and regression tests for PCAMD 2.0 (priorities 1, 2, 3, and 5)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from app.engines import pcamd_v2
from app.engines.discovery import _generate_training_data
from app.engines.pcamd_v2 import (
    PCAMDV2Config,
    adaptive_savgol_smooth_and_diff,
    discover_equations_pcamd_v2,
    evaluate_physical_constraints_v2,
    infer_physical_priors_from_observations,
    normalized_stlsq_column,
    safe_rollout_v2,
)


def test_column_normalization_scale_invariance_and_zero_guards() -> None:
    """Verify STLSQ support selection is strictly invariant across column/target rescalings."""
    rng = np.random.default_rng(123)
    n = 300
    f0 = rng.normal(0.0, 1.0, n)
    f1 = rng.normal(0.0, 1.0, n)
    f_noise = rng.normal(0.0, 1.0, n)
    f_zero = np.zeros(n)
    f_tiny = np.full(n, 1e-16)

    # True signal: y = 3.0 * f0 - 2.5 * f1 + tiny noise (support = {0, 1})
    y = 3.0 * f0 - 2.5 * f1 + rng.normal(0.0, 0.02, n)
    Theta_unit = np.column_stack([f0, f1, f_noise, f_zero, f_tiny])

    # Apply extreme 8-order-of-magnitude column scaling + target scaling
    scales = np.array([1e-4, 1e4, 50.0, 1.0, 1.0])
    y_scale = 25.0
    Theta_scaled = Theta_unit * scales
    y_scaled = y * y_scale

    w_base, info_base = normalized_stlsq_column(Theta_unit, y, threshold=0.08, enable_normalization=True)
    w_scaled, info_scaled = normalized_stlsq_column(Theta_scaled, y_scaled, threshold=0.08, enable_normalization=True)

    # Active support must be identical: indices {0, 1}, zero/near-zero/noise zeroed out
    support_base = np.abs(w_base) > 1e-12
    support_scaled = np.abs(w_scaled) > 1e-12
    assert list(support_base) == [True, True, False, False, False]
    assert np.array_equal(support_base, support_scaled)
    assert info_scaled["zero_columns"] == 2

    # Unbiased physical conversion check: w_scaled[j] * scales[j] / y_scale == w_base[j]
    recovered_equiv = w_scaled * scales / y_scale
    assert np.allclose(recovered_equiv[:2], w_base[:2], rtol=1e-9, atol=1e-9)
    assert np.allclose(w_base[:2], [3.0, -2.5], atol=0.02)

    # Contrast with UNNORMALIZED thresholding on scaled data (fails on f1 coefficient = -2.5e-4 * 25 = -0.00625 < 0.08!)
    w_unnorm, _ = normalized_stlsq_column(Theta_scaled, y_scaled, threshold=0.08, enable_normalization=False)
    assert abs(w_unnorm[1]) == 0.0, "Unnormalized STLSQ drops large-scale feature with tiny physical coefficient"

    # Zero-target safety check
    w_zero_y, info_zero_y = normalized_stlsq_column(Theta_scaled, np.zeros(n), threshold=0.08)
    assert info_zero_y["zero_target"] is True
    assert np.all(w_zero_y == 0.0) and np.all(np.isfinite(w_zero_y))


def test_zero_system_id_leakage_with_anonymous_sensors() -> None:
    """Confirm PCAMD v2 signature and implementation contain zero system_id or truth coupling."""
    sig = inspect.signature(discover_equations_pcamd_v2)
    assert "system_id" not in sig.parameters
    src_text = Path(pcamd_v2.__file__).read_text(encoding="utf-8")
    assert "system_id" not in src_text or "Zero `system_id` leakage" in src_text
    assert "_ground_truth_equations" not in src_text
    # Ensure no runtime check uses system identifiers
    for forbidden in ("simple_pendulum", "spring_mass", "damped_spring_mass", "double_pendulum", "projectile"):
        assert f'"{forbidden}"' not in src_text

    # Test anonymous angular pendulum signal with generic sensor coordinate label
    data = _generate_training_data("simple_pendulum", None, None, t_end=6.0, dt=0.01, noise_std=0.005, seed=7)
    res = discover_equations_pcamd_v2(
        t=data["t"],
        Q_obs=data["noisy_X"][:, :1],
        V_obs=data["noisy_X"][:, 1:2],
        coord_names=["phi_sensor"],
        coord_units=["rad"],
        vel_names=["phi_vel"],
        acc_names=["phi_acc"],
    )
    active = res["equations"][0]["active_feature_names"]
    assert active == ["sin(phi_sensor)"]
    coeff = res["equations"][0]["coefficients"]["sin(phi_sensor)"]
    assert abs(coeff - (-9.81)) < 0.4


def test_independent_physical_constraints_and_assumptions() -> None:
    """Verify dimensional validity, observation-inferred priors, and assumption-gated checks."""
    # 1. Conservative spring-mass -> infers restoring + near_conservative, rejects invalid trig/wrong sign
    sm_data = _generate_training_data("spring_mass", None, None, t_end=6.0, dt=0.01, noise_std=0.0, seed=42)
    res_sm = discover_equations_pcamd_v2(
        t=sm_data["t"],
        Q_obs=sm_data["clean_X"][:, :1],
        V_obs=sm_data["clean_X"][:, 1:2],
        coord_names=["x"],
        coord_units=["m"],
    )
    assert res_sm["inferred_priors"]["dissipation_regime"] == "near_conservative"
    assert res_sm["inferred_priors"]["inferred_restoring"] == [True]
    assert res_sm["selected_summary"]["physical_consistency_score"] == 1.0
    # Verify unit gating omitted sin(x) for linear unit "m"
    assert "sin(x)" not in res_sm["feature_names"]

    # Deliberately test invalid transcendental & wrong restoring sign candidate when unit gating disabled
    terms_ungated = pcamd_v2.build_candidate_library_v2(["x"], ["vx"], ["m"], enable_unit_gating=False)
    W_bad = np.zeros((len(terms_ungated), 1))
    sin_idx = [t.name for t in terms_ungated].index("sin(x)")
    x_idx = [t.name for t in terms_ungated].index("x")
    W_bad[sin_idx, 0] = -2.0   # Invalid sin(meters)
    W_bad[x_idx, 0] = +5.0     # Net unstable positive slope da/dx = +3 > 0 at x=0
    traj_bad, bnd_bad = safe_rollout_v2(terms_ungated, W_bad, sm_data["clean_X"][0], sm_data["t"])
    phys_bad = evaluate_physical_constraints_v2(
        terms=terms_ungated,
        W=W_bad,
        priors=res_sm["inferred_priors"],
        Q_ddot_scale=np.array([10.0]),
        rollout_traj=traj_bad,
        rollout_bounded=bnd_bad,
    )
    assert phys_bad["checks"]["dimensional_validity"]["passed"] is False
    assert phys_bad["checks"]["restoring_and_damping"]["passed"] is False
    assert phys_bad["consistency_score"] < 0.6

    # 2. Damped spring-mass -> MUST infer "dissipative", NOT assume energy conservation!
    dsm_data = _generate_training_data("damped_spring_mass", None, None, t_end=6.0, dt=0.01, noise_std=0.0, seed=42)
    res_dsm = discover_equations_pcamd_v2(
        t=dsm_data["t"],
        Q_obs=dsm_data["clean_X"][:, :1],
        V_obs=dsm_data["clean_X"][:, 1:2],
        coord_names=["x"],
        coord_units=["m"],
    )
    assert res_dsm["inferred_priors"]["dissipation_regime"] == "dissipative"
    assert res_dsm["selected_summary"]["physical_checks"]["energy_envelope_consistency"]["regime"] == "dissipative"
    assert res_dsm["selected_summary"]["physical_checks"]["energy_envelope_consistency"]["passed"] is True
    assert set(res_dsm["equations"][0]["active_feature_names"]) == {"x", "x_dot"}

    # 3. Non-oscillatory projectile -> oscillatory equilibrium and energy envelope checks NOT applicable
    proj_data = _generate_training_data("projectile", None, None, t_end=2.0, dt=0.01, noise_std=0.0, seed=42)
    sm = adaptive_savgol_smooth_and_diff(proj_data["t"], proj_data["clean_X"][:, :2], proj_data["clean_X"][:, 2:])
    priors_proj = infer_physical_priors_from_observations(
        proj_data["t"], sm["Q_smooth"], sm["V_smooth"], sm["Q_ddot"], ["m", "m"]
    )
    assert priors_proj["dissipation_regime"] == "non_oscillatory_or_insufficient"
    assert priors_proj["is_oscillatory"] == [False, False]
    terms_proj = pcamd_v2.build_candidate_library_v2(["x", "y"], ["vx", "vy"], ["m", "m"])
    W_proj = np.zeros((len(terms_proj), 2))
    W_proj[[t.name for t in terms_proj].index("1"), 1] = -9.81
    traj_p, bnd_p = safe_rollout_v2(terms_proj, W_proj, proj_data["clean_X"][0], proj_data["t"])
    phys_proj = evaluate_physical_constraints_v2(
        terms=terms_proj,
        W=W_proj,
        priors=priors_proj,
        Q_ddot_scale=np.array([1.0, 1.0]),
        rollout_traj=traj_p,
        rollout_bounded=bnd_p,
    )
    assert phys_proj["checks"]["equilibrium_consistency"]["applicable"] is False
    assert phys_proj["checks"]["energy_envelope_consistency"]["applicable"] is False


def test_coarse_dt_and_unseen_ic_generalization() -> None:
    """Verify physical-time smoothing handles dt=0.05 s and generalizes to unseen initial conditions."""
    coarse = _generate_training_data("simple_pendulum", None, None, t_end=8.0, dt=0.05, noise_std=0.005, seed=19)
    res_coarse = discover_equations_pcamd_v2(
        t=coarse["t"],
        Q_obs=coarse["noisy_X"][:, :1],
        V_obs=coarse["noisy_X"][:, 1:2],
        coord_names=["theta"],
        coord_units=["rad"],
        config=PCAMDV2Config(enable_physical_time_smoothing=True),
    )
    assert res_coarse["selected_summary"]["validation_used"] is True
    assert res_coarse["smoothing"]["window_seconds"] <= 0.65
    assert "sin(theta)" in res_coarse["equations"][0]["active_feature_names"]

    # Unseen IC test (held completely outside discovery call)
    unseen = _generate_training_data(
        "simple_pendulum",
        None,
        {"theta": 1.15, "omega": -0.25},
        t_end=6.0,
        dt=0.05,
        noise_std=0.0,
        seed=0,
    )
    pred, ok = safe_rollout_v2(
        res_coarse["library_terms"],
        res_coarse["weights"],
        unseen["clean_X"][0],
        unseen["t"],
    )
    assert ok and pred is not None
    rmse = float(np.sqrt(np.mean((pred - unseen["clean_X"]) ** 2)))
    assert rmse < 0.08
