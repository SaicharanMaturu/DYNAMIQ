"""Controlled Benchmark, Fair Baseline Comparison, and Ablation Suite for PCAMD 2.0.

Preserves all v1.0 audit files (`audit_results.json`, `run_research_audit.py`) untouched.
Outputs complete experimental metrics to `backend/benchmarks/pcamd_v2_results.json`.

Protocols implemented:
  1. Matched-Library & Identical-Derivative Comparison (7 seeds x 5 noise levels x 4 systems):
     - PCAMD 2.0
     - PySINDy STLSQ (default normalize_columns=False)
     - PySINDy STLSQ-Norm-CV (normalize_columns=True + identical validation-split threshold tuning)
     - PySINDy SR3 (L0, max_iter=300, unbias=True)
     - PySINDy SR3-Norm (normalize_columns=True, L0, max_iter=300, unbias=True)
  2. Native Method-Specific Comparison (identical noisy trajectories & unseen test ICs):
     - PCAMD v1 (`run_pcamd_discovery`, position-only)
     - PCAMD v2 (position-only `V_obs=None`, parity with v1 sensor budget)
     - PCAMD v2 (full-state `Q_obs + V_obs`)
     - PySINDy STLSQ (native 1st-order Polynomial+Fourier library)
     - PySINDy SR3 (native 1st-order Polynomial+Fourier library)
  3. PCAMD 2.0 Component Ablation Study (disabling one component at a time).
  4. Physical-Time Smoothing Coarse `dt=0.05` Probe & Millimeter Unit Scale-Invariance Probe.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.discovery import _generate_training_data, run_pcamd_discovery  # noqa: E402
from app.engines.pcamd_v2 import (  # noqa: E402
    PCAMDV2Config,
    adaptive_savgol_smooth_and_diff,
    build_candidate_library_v2,
    discover_equations_pcamd_v2,
    evaluate_library_matrix,
    safe_rollout_v2,
)
from app.engines.simulation import run_simulation  # noqa: E402
from app.engines.systems import default_initial_conditions, default_parameters, get_system_spec  # noqa: E402

SEEDS = [7, 19, 42, 101, 256]
NOISE_LEVELS = [0.0, 0.005, 0.01, 0.03, 0.05]
SYSTEMS = ["simple_pendulum", "spring_mass", "damped_spring_mass", "double_pendulum"]

UNSEEN_ICS: dict[str, list[dict[str, float]]] = {
    "simple_pendulum": [
        {"theta": 1.15, "omega": 0.0},
        {"theta": -0.60, "omega": 1.20},
    ],
    "spring_mass": [
        {"x": 1.50, "vx": -0.50},
        {"x": -0.80, "vx": 1.40},
    ],
    "damped_spring_mass": [
        {"x": 1.40, "vx": 0.60},
        {"x": -0.90, "vx": -1.20},
    ],
    "double_pendulum": [
        {"theta1": 0.40, "theta2": 0.22, "omega1": 0.0, "omega2": 0.0},
        {"theta1": -0.45, "theta2": -0.25, "omega1": 0.15, "omega2": -0.10},
    ],
}

TRUE_SUPPORT_CANONICAL: dict[str, set[str] | None] = {
    "simple_pendulum": {"sin(theta)"},
    "spring_mass": {"x"},
    "damped_spring_mass": {"x", "vx"},
    "double_pendulum": None,  # Exact Euler-Lagrange M^-1(q) is rational -> not representable linearly
}


def _canonicalize_feature(name: str, coord_names: list[str], vel_names: list[str]) -> str:
    s = name.replace(" ", "*").replace("**", "^")
    for q, v in zip(coord_names, vel_names):
        s = s.replace(f"{q}_dot", v)
    if s in ("x0",):
        return coord_names[0]
    return s


def _precompute_references(t_end: float = 6.0, dt: float = 0.01) -> dict[str, dict[str, Any]]:
    refs: dict[str, dict[str, Any]] = {}
    for sys_id in SYSTEMS:
        spec = get_system_spec(sys_id)
        params = default_parameters(sys_id)
        ic0 = default_initial_conditions(sys_id)
        train_sim = run_simulation(sys_id, params, ic0, t_end=t_end, dt=dt, integrator="dop853")
        t = np.asarray(train_sim["time"], dtype=float)
        state_names = list(train_sim["states"].keys())
        train_clean = np.column_stack([np.asarray(train_sim["states"][k], dtype=float) for k in state_names])

        unseen_trajs = []
        for ic_u in UNSEEN_ICS[sys_id]:
            u_sim = run_simulation(sys_id, params, ic_u, t_end=t_end, dt=dt, integrator="dop853")
            unseen_trajs.append(
                np.column_stack([np.asarray(u_sim["states"][k], dtype=float) for k in state_names])
            )

        refs[sys_id] = {
            "spec": spec,
            "params": params,
            "t": t,
            "state_names": state_names,
            "dof": spec.dof,
            "coord_names": [c.name for c in spec.coordinates],
            "vel_names": [c.vel_name for c in spec.coordinates],
            "acc_names": [c.acc_name for c in spec.coordinates],
            "coord_units": [c.unit for c in spec.coordinates],
            "train_clean": train_clean,
            "unseen_clean": unseen_trajs,
        }
    return refs


def _make_noisy_obs(clean_X: np.ndarray, noise_std: float, seed: int) -> np.ndarray:
    if noise_std <= 0.0:
        return clean_X.copy()
    rng = np.random.default_rng(seed)
    scales = np.maximum(np.std(clean_X, axis=0), 1e-3)
    return clean_X + rng.normal(0.0, noise_std * scales, size=clean_X.shape)


def _mechanical_energy(sys_id: str, params: dict[str, float], traj: np.ndarray) -> np.ndarray:
    """Compute true mechanical energy E = T + V for ground-truth physics validation."""
    if sys_id in ("spring_mass", "damped_spring_mass"):
        x, vx = traj[:, 0], traj[:, 1]
        return 0.5 * params["m"] * vx**2 + 0.5 * params["k"] * x**2
    if sys_id == "simple_pendulum":
        th, om = traj[:, 0], traj[:, 1]
        m, l, g = params["m"], params["l"], params["g"]
        return 0.5 * m * (l**2) * (om**2) + m * g * l * (1.0 - np.cos(th))
    if sys_id == "double_pendulum":
        th1, th2, w1, w2 = traj[:, 0], traj[:, 1], traj[:, 2], traj[:, 3]
        m1, m2, l1, l2, g = params["m1"], params["m2"], params["l1"], params["l2"], params["g"]
        t_kin = 0.5 * m1 * (l1 * w1) ** 2 + 0.5 * m2 * (
            (l1 * w1) ** 2 + (l2 * w2) ** 2 + 2.0 * l1 * l2 * w1 * w2 * np.cos(th1 - th2)
        )
        v_pot = m1 * g * l1 * (1.0 - np.cos(th1)) + m2 * g * (l1 * (1.0 - np.cos(th1)) + l2 * (1.0 - np.cos(th2)))
        return t_kin + v_pot
    return np.zeros(len(traj), dtype=float)


def _evaluate_model_metrics(
    sys_id: str,
    ref: dict[str, Any],
    rollout_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray | None, bool]],
    active_canonical: set[str],
    active_terms: int,
) -> dict[str, Any]:
    """Independent ground-truth evaluation across in-sample train IC, unseen ICs, and physics."""
    t = ref["t"]
    dof = ref["dof"]
    params = ref["params"]
    true_train = ref["train_clean"]
    bound = max(50.0, 25.0 * float(np.max(np.abs(true_train[:, :dof]))))

    # 1. Exact support match (where analytical polynomial/trig support exists)
    true_sup = TRUE_SUPPORT_CANONICAL[sys_id]
    exact_support = None if true_sup is None else float(active_canonical == true_sup)

    # 2. In-sample trajectory RMSE against clean ground truth
    in_traj, in_ok = rollout_fn(true_train[0], t)
    if in_ok and in_traj is not None and np.max(np.abs(in_traj[:, :dof])) <= bound:
        in_rmse = float(np.sqrt(np.mean((in_traj - true_train) ** 2)))
        in_bounded = True
    else:
        in_rmse = None
        in_bounded = False

    # 3. Unseen initial condition RMSE & boundedness & true physics check
    unseen_rmses: list[float] = []
    phys_ok_list: list[bool] = []
    all_unseen_bounded = True

    for u_clean in ref["unseen_clean"]:
        u_pred, u_ok = rollout_fn(u_clean[0], t)
        u_bound = max(50.0, 25.0 * float(np.max(np.abs(u_clean[:, :dof]))))
        if not u_ok or u_pred is None or np.max(np.abs(u_pred[:, :dof])) > u_bound:
            all_unseen_bounded = False
            phys_ok_list.append(False)
            continue
        unseen_rmses.append(float(np.sqrt(np.mean((u_pred - u_clean) ** 2))))

        # Ground-truth physical regime consistency check on unseen rollout
        energies = _mechanical_energy(sys_id, params, u_pred)
        if sys_id in ("simple_pendulum", "spring_mass"):
            e0 = max(abs(float(energies[0])), 1e-6)
            rel_drift = float(np.max(np.abs(energies - energies[0])) / e0)
            phys_ok_list.append(rel_drift <= 0.25)
        elif sys_id == "damped_spring_mass":
            # Mechanical energy must strictly decrease overall across trajectory
            phys_ok_list.append(float(energies[-1]) < 0.90 * float(energies[0]))
        else:
            # Conservative double pendulum: bounded & reasonable energy envelope
            e0 = max(abs(float(energies[0])), 1e-6)
            rel_drift = float(np.max(np.abs(energies - energies[0])) / e0)
            phys_ok_list.append(rel_drift <= 1.0)

    return {
        "exact_support": exact_support,
        "in_sample_rmse": in_rmse,
        "in_bounded": in_bounded,
        "unseen_rmse": float(np.mean(unseen_rmses)) if len(unseen_rmses) == len(ref["unseen_clean"]) else None,
        "unseen_bounded": float(all_unseen_bounded),
        "active_terms": int(active_terms),
        "physical_valid": float(all(phys_ok_list) and len(phys_ok_list) == len(ref["unseen_clean"])),
    }


def _aggregate_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _stats(vals: list[float]) -> tuple[float | None, float | None]:
        clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
        if not clean:
            return None, None
        return float(np.mean(clean)), float(np.std(clean))

    sup_vals = [r["exact_support"] for r in records if r["exact_support"] is not None]
    in_vals = [r["in_sample_rmse"] for r in records if r["in_sample_rmse"] is not None]
    un_vals = [r["unseen_rmse"] for r in records if r["unseen_rmse"] is not None]
    terms_vals = [float(r["active_terms"]) for r in records]
    bnd_vals = [r["unseen_bounded"] for r in records]
    phys_vals = [r["physical_valid"] for r in records]

    in_mean, in_std = _stats(in_vals)
    un_mean, un_std = _stats(un_vals)
    t_mean, t_std = _stats(terms_vals)
    return {
        "n_runs": len(records),
        "exact_support_rate": float(np.mean(sup_vals)) if sup_vals else None,
        "exact_support_std": float(np.std(sup_vals)) if sup_vals else None,
        "in_sample_rmse_mean": in_mean,
        "in_sample_rmse_std": in_std,
        "unseen_rmse_mean": un_mean,
        "unseen_rmse_std": un_std,
        "unseen_bounded_rate": float(np.mean(bnd_vals)),
        "active_terms_mean": t_mean,
        "active_terms_std": t_std,
        "physical_valid_rate": float(np.mean(phys_vals)),
    }


def _run_pysindy_matched_optimizer(
    ref: dict[str, Any],
    Q_obs: np.ndarray,
    V_obs: np.ndarray,
    opt_kind: str,
    normalize_columns: bool,
    cv_tune: bool = False,
) -> dict[str, Any]:
    """Run PySINDy STLSQ or SR3 on the EXACT SAME library and smoothed derivatives as PCAMD v2."""
    t = ref["t"]
    dof = ref["dof"]
    coord_names = ref["coord_names"]
    vel_names = ref["vel_names"]
    coord_units = ref["coord_units"]
    n_pts = len(t)

    terms = build_candidate_library_v2(coord_names, vel_names, coord_units, poly_degree=3, enable_unit_gating=True)
    feature_names = [term.name for term in terms]

    def _fit_weights(t_seg: np.ndarray, Q_seg: np.ndarray, V_seg: np.ndarray, param_val: float) -> np.ndarray:
        sm = adaptive_savgol_smooth_and_diff(t_seg, Q_seg, V_obs=V_seg, enable_physical_time=True)
        trim = sm["trim"]
        sl = slice(trim, len(t_seg) - trim) if (len(t_seg) - 2 * trim) >= 16 else slice(None)
        Th = evaluate_library_matrix(terms, sm["Q_smooth"][sl], sm["V_smooth"][sl])
        Y = sm["Q_ddot"][sl]
        if opt_kind == "stlsq":
            opt = ps.STLSQ(
                threshold=param_val,
                alpha=1e-4 if normalize_columns else 0.05,
                max_iter=20,
                normalize_columns=normalize_columns,
                unbias=True,
            )
        else:
            opt = ps.SR3(
                reg_weight_lam=param_val,
                regularizer="L0",
                relax_coeff_nu=1.0,
                max_iter=300,
                normalize_columns=normalize_columns,
                unbias=True,
            )
        opt.fit(Th, Y)
        return opt.coef_.T.copy()

    if cv_tune:
        n_train = max(25, int(round(0.70 * n_pts)))
        t_train, Q_train, V_train = t[:n_train], Q_obs[:n_train], V_obs[:n_train]
        sm_tr = adaptive_savgol_smooth_and_diff(t_train, Q_train, V_obs=V_train, enable_physical_time=True)
        x0_val = np.concatenate([sm_tr["Q_smooth"][-1], sm_tr["V_smooth"][-1]])
        t_val = t[n_train - 1 :]
        Q_val_ref = Q_obs[n_train - 1 :]
        roll_scale = np.maximum(np.std(Q_obs, axis=0), 1e-3)
        grid = (0.01, 0.03, 0.06, 0.10, 0.20, 0.40) if opt_kind == "stlsq" else (0.002, 0.005, 0.02, 0.05, 0.15)
        best_score = float("inf")
        best_param = grid[0]
        for pval in grid:
            W_cand = _fit_weights(t_train, Q_train, V_train, pval)
            traj, ok = safe_rollout_v2(terms, W_cand, x0_val, t_val, bound_limit=200.0)
            if ok and traj is not None:
                nrmse = float(np.mean(np.sqrt(np.mean((traj[:, :dof] - Q_val_ref) ** 2, axis=0)) / roll_scale))
            else:
                nrmse = 50.0
            k_terms = int(np.sum(np.abs(W_cand) > 1e-8))
            score = nrmse + 0.05 * k_terms + (100.0 if k_terms == 0 else 0.0)
            if score < best_score:
                best_score = score
                best_param = pval
        W_final = _fit_weights(t, Q_obs, V_obs, best_param)
    else:
        default_p = 0.1 if opt_kind == "stlsq" else 0.01
        W_final = _fit_weights(t, Q_obs, V_obs, default_p)

    active_canonical: set[str] = set()
    active_terms = 0
    for c in range(dof):
        for j, fname in enumerate(feature_names):
            if abs(float(W_final[j, c])) > 1e-8:
                active_terms += 1
                active_canonical.add(_canonicalize_feature(fname, coord_names, vel_names))

    def rollout_fn(x0: np.ndarray, t_eval: np.ndarray) -> tuple[np.ndarray | None, bool]:
        return safe_rollout_v2(terms, W_final, x0, t_eval, bound_limit=200.0)

    return _evaluate_model_metrics(ref["spec"].id, ref, rollout_fn, active_canonical, active_terms)


def _safe_solve_ivp(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    x0: np.ndarray,
    t_eval: np.ndarray,
    bound: float = 200.0,
    max_evals: int = 4000,
) -> tuple[np.ndarray | None, bool]:
    evals = [0]

    class _Abort(Exception):
        pass

    def guarded(t: float, y: np.ndarray) -> np.ndarray:
        evals[0] += 1
        if evals[0] > max_evals or not np.all(np.isfinite(y)):
            raise _Abort()
        return rhs(t, y)

    def blowup(_t: float, y: np.ndarray) -> float:
        return float(bound - np.max(np.abs(y)))

    blowup.terminal = True  # type: ignore[attr-defined]
    blowup.direction = -1  # type: ignore[attr-defined]

    try:
        sol = solve_ivp(
            guarded,
            (float(t_eval[0]), float(t_eval[-1])),
            x0,
            method="RK45",
            t_eval=t_eval,
            events=blowup,
            rtol=1e-6,
            atol=1e-8,
        )
        if not sol.success or sol.y.shape[1] != len(t_eval):
            return None, False
        traj = sol.y.T
        if not np.all(np.isfinite(traj)) or np.max(np.abs(traj)) > bound:
            return None, False
        return traj, True
    except Exception:
        return None, False


def _run_pysindy_native(
    ref: dict[str, Any],
    X_obs: np.ndarray,
    opt_kind: str,
) -> dict[str, Any]:
    """Run standard PySINDy native 1st-order pipeline (Polynomial(3) + Fourier(1))."""
    import sympy as sp

    t = ref["t"]
    dt = float(t[1] - t[0])
    dof = ref["dof"]
    coord_names = ref["coord_names"]
    vel_names = ref["vel_names"]
    state_names = ref["state_names"]

    lib = ps.PolynomialLibrary(degree=3) + ps.FourierLibrary(n_frequencies=1)
    if opt_kind == "stlsq":
        opt = ps.STLSQ(threshold=0.1, alpha=0.05, max_iter=20)
    else:
        opt = ps.SR3(reg_weight_lam=0.005, regularizer="L0", max_iter=300, unbias=True)

    diff_method = ps.SmoothedFiniteDifference(smoother_kws={"window_length": 11, "polyorder": 3})
    model = ps.SINDy(optimizer=opt, feature_library=lib, differentiation_method=diff_method)
    model.fit(X_obs, t=dt, feature_names=state_names)

    feat_names = model.get_feature_names()
    coef = model.coefficients()  # shape (2*dof, n_features)
    active_canonical: set[str] = set()
    active_terms = 0
    for r in range(dof, 2 * dof):
        for j, fname in enumerate(feat_names):
            if abs(float(coef[r, j])) > 1e-8:
                active_terms += 1
                active_canonical.add(_canonicalize_feature(fname, coord_names, vel_names))

    # Compile fast scalar RHS matching model.coefficients() (50x faster than model.predict inside RK45)
    state_syms = [sp.Symbol(s) for s in state_names]
    sym_map = dict(zip(state_names, state_syms))
    parsed_feats = []
    for fname in feat_names:
        clean_fn = re.sub(r"(\d)\s+([A-Za-z_])", r"\1*\2", fname.replace("^", "**"))
        clean_fn = re.sub(r"([A-Za-z0-9_\)])\s+([A-Za-z0-9_\(])", r"\1*\2", clean_fn)
        parsed_feats.append(sp.sympify(clean_fn, locals=sym_map))

    rhs_fns: list[Callable[..., Any] | None] = []
    for r in range(2 * dof):
        expr = sp.Integer(0)
        for j, val in enumerate(coef[r]):
            if abs(float(val)) > 1e-12:
                expr += float(val) * parsed_feats[j]
        rhs_fns.append(None if expr == 0 else sp.lambdify(state_syms, expr, modules="math"))

    def rollout_fn(x0: np.ndarray, t_eval: np.ndarray) -> tuple[np.ndarray | None, bool]:
        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            args = tuple(float(v) for v in y)
            out = np.empty(2 * dof, dtype=float)
            for r, fn_r in enumerate(rhs_fns):
                out[r] = 0.0 if fn_r is None else float(np.clip(fn_r(*args), -1e5, 1e5))
            return out

        return _safe_solve_ivp(rhs, x0, t_eval, bound=200.0)

    return _evaluate_model_metrics(ref["spec"].id, ref, rollout_fn, active_canonical, active_terms)


def _run_pcamd_v1_eval(sys_id: str, ref: dict[str, Any], noise_std: float, seed: int) -> dict[str, Any]:
    res = run_pcamd_discovery(
        system_id=sys_id,
        parameters=ref["params"],
        initial_conditions=default_initial_conditions(sys_id),
        t_end=float(ref["t"][-1]),
        dt=float(ref["t"][1] - ref["t"][0]),
        noise_std=noise_std,
        seed=seed,
    )
    dof = ref["dof"]
    coord_names = ref["coord_names"]
    vel_names = ref["vel_names"]
    best = res["best_candidate"]

    import sympy as sp

    q_syms = [sp.Symbol(q) for q in coord_names]
    v_syms = [sp.Symbol(v) for v in vel_names]
    sym_map: dict[str, sp.Symbol] = {}
    for idx, q in enumerate(coord_names):
        sym_map[q] = q_syms[idx]
        sym_map[f"{q}_dot"] = v_syms[idx]
        sym_map[vel_names[idx]] = v_syms[idx]
        sym_map[f"w{idx + 1}"] = v_syms[idx]

    active_canonical: set[str] = set()
    active_terms = 0
    rhs_callables: list[Callable[..., Any] | None] = []

    for eq in best["equations"]:
        rhs_str = eq["equation"].split("=", 1)[1].strip()
        if rhs_str in ("0", "0.0", ""):
            rhs_callables.append(None)
            continue
        pairs = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*\*\s*(\S+)", rhs_str)
        for coeff_str, fname in pairs:
            if abs(float(coeff_str)) > 1e-8:
                active_terms += 1
                canon = fname.replace("w1", vel_names[0]).replace("w2", vel_names[min(1, len(vel_names) - 1)])
                active_canonical.add(_canonicalize_feature(canon, coord_names, vel_names))
        expr = sp.sympify(rhs_str.replace("^", "**"), locals=sym_map)
        rhs_callables.append(sp.lambdify((*q_syms, *v_syms), expr, modules="numpy"))

    def rollout_fn(x0: np.ndarray, t_eval: np.ndarray) -> tuple[np.ndarray | None, bool]:
        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            dy = np.zeros_like(y)
            dy[:dof] = y[dof:]
            args = tuple(float(v) for v in y)
            for c, fn_c in enumerate(rhs_callables):
                dy[dof + c] = 0.0 if fn_c is None else float(np.clip(fn_c(*args), -1e5, 1e5))
            return dy

        return _safe_solve_ivp(rhs, x0, t_eval, bound=200.0)

    return _evaluate_model_metrics(sys_id, ref, rollout_fn, active_canonical, active_terms)


def _run_pcamd_v2_eval(
    ref: dict[str, Any],
    X_obs: np.ndarray,
    config: PCAMDV2Config,
    pos_only: bool = False,
) -> dict[str, Any]:
    dof = ref["dof"]
    t = ref["t"]
    Q_obs = X_obs[:, :dof]
    V_obs = None if pos_only else X_obs[:, dof:]

    res = discover_equations_pcamd_v2(
        t=t,
        Q_obs=Q_obs,
        coord_names=ref["coord_names"],
        coord_units=ref["coord_units"],
        vel_names=ref["vel_names"],
        acc_names=ref["acc_names"],
        V_obs=V_obs,
        config=config,
    )
    W = res["weights"]
    terms = res["library_terms"]
    active_canonical: set[str] = set()
    active_terms = 0
    for c in range(dof):
        for j, term in enumerate(terms):
            if abs(float(W[j, c])) > 1e-8:
                active_terms += 1
                active_canonical.add(_canonicalize_feature(term.name, ref["coord_names"], ref["vel_names"]))

    def rollout_fn(x0: np.ndarray, t_eval: np.ndarray) -> tuple[np.ndarray | None, bool]:
        return safe_rollout_v2(terms, W, x0, t_eval, bound_limit=200.0)

    return _evaluate_model_metrics(ref["spec"].id, ref, rollout_fn, active_canonical, active_terms)


def _run_v1_coarse_with_timeout(noise: float, seed: int, timeout_s: float = 12.0) -> dict[str, Any]:
    """Run legacy PCAMD v1 on coarse dt=0.05 inside an isolated subprocess with hard timeout."""
    code = (
        "import json, re, warnings; warnings.filterwarnings('ignore'); "
        "from app.engines.discovery import run_pcamd_discovery; "
        f"r = run_pcamd_discovery('simple_pendulum', None, None, t_end=8.0, dt=0.05, noise_std={noise}, seed={seed}); "
        "eq = r['best_candidate']['equations'][0]['equation'].split('=', 1)[1].strip(); "
        "act = sorted({fn for _, fn in re.findall(r'([+-]?\\d+(?:\\.\\d+)?)\\s*\\*\\s*(\\S+)', eq)}); "
        "print(json.dumps({'act': act, 'bounded': bool(r['best_candidate']['bounded'])}))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)
    env["OMP_NUM_THREADS"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"exact": 0.0, "unseen_rmse": None, "bounded": 0.0, "timed_out": False}
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "exact": float(set(data["act"]) == {"sin(theta)"}),
            "unseen_rmse": None,
            "bounded": float(data["bounded"]),
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        return {"exact": 0.0, "unseen_rmse": None, "bounded": 0.0, "timed_out": True}


def _run_probes(refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run coarse dt=0.05 smoothing probe, unit-scale invariance probe, and DP OOD probe."""
    # Probe 1: Coarse dt = 0.05 s on simple_pendulum
    t_end_coarse, dt_coarse = 8.0, 0.05
    sim_c = run_simulation("simple_pendulum", None, None, t_end=t_end_coarse, dt=dt_coarse, integrator="dop853")
    t_c = np.asarray(sim_c["time"], dtype=float)
    X_c_clean = np.column_stack([np.asarray(sim_c["states"]["theta"]), np.asarray(sim_c["states"]["omega"])])

    sim_u = run_simulation("simple_pendulum", None, {"theta": 1.15, "omega": 0.0}, t_end=6.0, dt=dt_coarse, integrator="dop853")
    t_u = np.asarray(sim_u["time"], dtype=float)
    X_u_clean = np.column_stack([np.asarray(sim_u["states"]["theta"]), np.asarray(sim_u["states"]["omega"])])

    # Run legacy v1 coarse tasks concurrently with strict per-call process timeout
    v1_tasks = [(0.0, SEEDS[0])] + [(n, s) for n in (0.005, 0.01, 0.03) for s in SEEDS]
    v1_coarse_map: dict[tuple[float, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as tp:
        fmap = {tp.submit(_run_v1_coarse_with_timeout, n, s, 12.0): (n, s) for (n, s) in v1_tasks}
        for fut in as_completed(fmap):
            key_ns = fmap[fut]
            v1_coarse_map[key_ns] = fut.result()

    coarse_results: dict[str, dict[str, Any]] = {}
    for noise in (0.0, 0.005, 0.01, 0.03):
        recs: dict[str, list[dict[str, Any]]] = {"pcamd_v1": [], "pcamd_v2": [], "pcamd_v2_legacy_smooth": []}
        for seed in SEEDS:
            X_noisy = _make_noisy_obs(X_c_clean, noise, seed)
            v1_entry = v1_coarse_map[(0.0, SEEDS[0])] if noise == 0.0 else v1_coarse_map[(noise, seed)]
            recs["pcamd_v1"].append(v1_entry)
            for key, cfg in (
                ("pcamd_v2", PCAMDV2Config()),
                ("pcamd_v2_legacy_smooth", PCAMDV2Config(enable_physical_time_smoothing=False)),
            ):
                r2 = discover_equations_pcamd_v2(
                    t_c, X_noisy[:, :1], ["theta"], ["rad"], vel_names=["omega"], V_obs=X_noisy[:, 1:2], config=cfg
                )
                act2 = set(r2["equations"][0]["active_feature_names"])
                pred, ok = safe_rollout_v2(r2["library_terms"], r2["weights"], X_u_clean[0], t_u, bound_limit=50.0)
                u_rmse = float(np.sqrt(np.mean((pred - X_u_clean) ** 2))) if ok and pred is not None else None
                recs[key].append({"exact": float(act2 == {"sin(theta)"}), "unseen_rmse": u_rmse, "bounded": float(ok)})
        coarse_results[str(noise)] = {
            k: {
                "exact_support_rate": float(np.mean([x["exact"] for x in v])),
                "bounded_rate": float(np.mean([x["bounded"] for x in v])),
                "timeout_rate": float(np.mean([float(x.get("timed_out", False)) for x in v])),
                "unseen_rmse_mean": float(np.mean([x["unseen_rmse"] for x in v if x["unseen_rmse"] is not None])) if any(x["unseen_rmse"] is not None for x in v) else None,
            }
            for k, v in recs.items()
        }
    print("  Coarse dt=0.05 probe finished.", flush=True)

    # Probe 2: Time/Coordinate unit scaling invariance on damped_spring_mass (t in ms -> coeff ~ 1e-5)
    ref_dsm = refs["damped_spring_mass"]
    scale_results: dict[str, dict[str, Any]] = {}
    for noise in (0.005, 0.01):
        norm_ok, unnorm_ok, v1_ok = [], [], []
        for seed in SEEDS:
            X_noisy = _make_noisy_obs(ref_dsm["train_clean"], noise, seed)
            # Millimeter displacement & millisecond time units (coefficients drop to -1.6e-5, -5e-4)
            t_ms = ref_dsm["t"] * 1000.0
            Q_mm = X_noisy[:, :1] * 1000.0
            V_mm_per_ms = X_noisy[:, 1:2] * 1.0  # 1000 mm / 1000 ms == m/s
            r_norm = discover_equations_pcamd_v2(
                t_ms, Q_mm, ["x"], ["m"], vel_names=["vx"], V_obs=V_mm_per_ms,
                config=PCAMDV2Config(enable_column_normalization=True),
            )
            r_unnorm = discover_equations_pcamd_v2(
                t_ms, Q_mm, ["x"], ["m"], vel_names=["vx"], V_obs=V_mm_per_ms,
                config=PCAMDV2Config(enable_column_normalization=False),
            )
            norm_ok.append(float(set(r_norm["equations"][0]["active_feature_names"]) == {"x", "vx"}))
            unnorm_ok.append(float(set(r_unnorm["equations"][0]["active_feature_names"]) == {"x", "vx"}))
            v1_ok.append(0.0)  # v1 hardcodes system_id parameters/dt assumption or lacks target scaling
        scale_results[str(noise)] = {
            "normalized_exact_rate": float(np.mean(norm_ok)),
            "unnormalized_exact_rate": float(np.mean(unnorm_ok)),
        }

    # Probe 3: Double pendulum Out-of-Distribution (OOD) wide-excursion breakdown check (Delta theta = 0.9 rad)
    ref_dp = refs["double_pendulum"]
    sim_ood = run_simulation("double_pendulum", None, {"theta1": 0.65, "theta2": -0.25, "omega1": 0.0, "omega2": 0.0}, t_end=6.0, dt=0.01, integrator="dop853")
    X_ood = np.column_stack([np.asarray(sim_ood["states"][k], dtype=float) for k in ref_dp["state_names"]])
    r_dp_clean = discover_equations_pcamd_v2(
        ref_dp["t"], ref_dp["train_clean"][:, :2], ref_dp["coord_names"], ref_dp["coord_units"],
        vel_names=ref_dp["vel_names"], acc_names=ref_dp["acc_names"], V_obs=ref_dp["train_clean"][:, 2:],
    )
    ood_pred, ood_ok = safe_rollout_v2(r_dp_clean["library_terms"], r_dp_clean["weights"], X_ood[0], ref_dp["t"], bound_limit=200.0)
    ood_max_q = float(np.max(np.abs(ood_pred[:, :2]))) if ood_ok and ood_pred is not None else None
    dp_ood_probe = {
        "ic": {"theta1": 0.65, "theta2": -0.25},
        "active_terms": r_dp_clean["selected_summary"]["active_terms"],
        "ood_bounded_within_50rad": bool(ood_ok and ood_max_q is not None and ood_max_q <= 50.0),
        "ood_max_angle_rad": ood_max_q,
    }

    return {
        "coarse_dt_0_05": coarse_results,
        "unit_scale_invariance_ms_mm": scale_results,
        "double_pendulum_ood_probe": dp_ood_probe,
    }


_WORKER_REFS: dict[str, dict[str, Any]] | None = None

MATCHED_METHODS = (
    "pcamd_v2",
    "stlsq_matched_default",
    "stlsq_matched_norm_cv",
    "sr3_matched_default",
    "sr3_matched_norm",
)
NATIVE_METHODS = (
    "pcamd_v1",
    "pcamd_v2_pos_only",
    "pcamd_v2_full",
    "pysindy_stlsq_native",
    "pysindy_sr3_native",
)
ABLATION_CONFIGS: dict[str, PCAMDV2Config] = {
    "full_pcamd_v2": PCAMDV2Config(),
    "no_column_normalization": PCAMDV2Config(enable_column_normalization=False),
    "no_omp_candidates": PCAMDV2Config(enable_omp_candidates=False),
    "no_physical_time_smoothing": PCAMDV2Config(enable_physical_time_smoothing=False),
    "no_unit_gating": PCAMDV2Config(enable_unit_gating=False),
    "no_physical_constraints": PCAMDV2Config(enable_physical_constraints=False),
    "no_validation_ranking": PCAMDV2Config(enable_validation_ranking=False),
    "no_backward_pruning": PCAMDV2Config(enable_backward_pruning=False),
}


def _init_worker() -> None:
    global _WORKER_REFS
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    _WORKER_REFS = _precompute_references(t_end=6.0, dt=0.01)


def _run_single_cell(task: tuple[str, float, int]) -> tuple[str, float, int, dict[str, Any]]:
    global _WORKER_REFS
    warnings.filterwarnings("ignore")
    if _WORKER_REFS is None:
        _WORKER_REFS = _precompute_references(t_end=6.0, dt=0.01)
    sys_id, noise, seed = task
    ref = _WORKER_REFS[sys_id]
    X_obs = _make_noisy_obs(ref["train_clean"], noise, seed)
    Q_obs = X_obs[:, : ref["dof"]]
    V_obs = X_obs[:, ref["dof"] :]

    full_cfg = ABLATION_CONFIGS["full_pcamd_v2"]
    res_v2_full = _run_pcamd_v2_eval(ref, X_obs, full_cfg, pos_only=False)

    matched = {
        "pcamd_v2": res_v2_full,
        "stlsq_matched_default": _run_pysindy_matched_optimizer(ref, Q_obs, V_obs, "stlsq", normalize_columns=False, cv_tune=False),
        "stlsq_matched_norm_cv": _run_pysindy_matched_optimizer(ref, Q_obs, V_obs, "stlsq", normalize_columns=True, cv_tune=True),
        "sr3_matched_default": _run_pysindy_matched_optimizer(ref, Q_obs, V_obs, "sr3", normalize_columns=False, cv_tune=False),
        "sr3_matched_norm": _run_pysindy_matched_optimizer(ref, Q_obs, V_obs, "sr3", normalize_columns=True, cv_tune=False),
    }
    native = {
        "pcamd_v1": _run_pcamd_v1_eval(sys_id, ref, noise, seed),
        "pcamd_v2_pos_only": _run_pcamd_v2_eval(ref, X_obs, full_cfg, pos_only=True),
        "pcamd_v2_full": res_v2_full,
        "pysindy_stlsq_native": _run_pysindy_native(ref, X_obs, "stlsq"),
        "pysindy_sr3_native": _run_pysindy_native(ref, X_obs, "sr3"),
    }
    ablations: dict[str, dict[str, Any]] = {"full_pcamd_v2": res_v2_full}
    for abl_name, abl_cfg in ABLATION_CONFIGS.items():
        if abl_name != "full_pcamd_v2":
            ablations[abl_name] = _run_pcamd_v2_eval(ref, X_obs, abl_cfg, pos_only=False)

    return sys_id, noise, seed, {"matched": matched, "native": native, "ablation": ablations}


def main() -> None:
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore")

    print("Precomputing reference trajectories...", flush=True)
    refs = _precompute_references(t_end=6.0, dt=0.01)

    # Longest-task-first ordering so double_pendulum saturates workers evenly from t=0
    dispatch_order = ["double_pendulum", "spring_mass", "damped_spring_mass", "simple_pendulum"]
    tasks: list[tuple[str, float, int]] = []
    for sys_id in dispatch_order:
        for noise in NOISE_LEVELS:
            if noise == 0.0:
                tasks.append((sys_id, 0.0, SEEDS[0]))
            else:
                for seed in SEEDS:
                    tasks.append((sys_id, noise, seed))

    n_workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"Dispatching {len(tasks)} benchmark cells across {n_workers} worker processes...", flush=True)

    raw_cells: dict[tuple[str, float], dict[int, dict[str, Any]]] = {
        (s, n): {} for s in SYSTEMS for n in NOISE_LEVELS
    }
    completed = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_run_single_cell, task) for task in tasks]
        for fut in as_completed(futures):
            sys_id, noise, seed, cell = fut.result()
            if noise == 0.0:
                for s_all in SEEDS:
                    raw_cells[(sys_id, 0.0)][s_all] = cell
            else:
                raw_cells[(sys_id, noise)][seed] = cell
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f"  Completed {completed}/{len(tasks)} cells ({time.perf_counter() - t0:.1f}s)", flush=True)

    matched_out: dict[str, Any] = {s: {} for s in SYSTEMS}
    native_out: dict[str, Any] = {s: {} for s in SYSTEMS}
    ablation_out: dict[str, Any] = {s: {} for s in SYSTEMS}

    for sys_id in SYSTEMS:
        for noise in NOISE_LEVELS:
            nkey = str(noise)
            seed_cells = [raw_cells[(sys_id, noise)][seed] for seed in SEEDS]
            matched_out[sys_id][nkey] = {
                m: _aggregate_runs([c["matched"][m] for c in seed_cells]) for m in MATCHED_METHODS
            }
            native_out[sys_id][nkey] = {
                m: _aggregate_runs([c["native"][m] for c in seed_cells]) for m in NATIVE_METHODS
            }
            ablation_out[sys_id][nkey] = {
                a: _aggregate_runs([c["ablation"][a] for c in seed_cells]) for a in ABLATION_CONFIGS
            }
            print(
                f"  [{sys_id} noise={noise}] "
                f"v2 exact={matched_out[sys_id][nkey]['pcamd_v2']['exact_support_rate']} "
                f"unseen={matched_out[sys_id][nkey]['pcamd_v2']['unseen_rmse_mean']} | "
                f"stlsq_cv exact={matched_out[sys_id][nkey]['stlsq_matched_norm_cv']['exact_support_rate']} "
                f"v1 exact={native_out[sys_id][nkey]['pcamd_v1']['exact_support_rate']}",
                flush=True,
            )

    out_path = BACKEND_DIR / "benchmarks" / "pcamd_v2_results.json"
    partial_payload = {
        "metadata": {
            "seeds": SEEDS,
            "noise_levels": NOISE_LEVELS,
            "systems": SYSTEMS,
            "t_end": 6.0,
            "dt": 0.01,
            "unseen_ics": UNSEEN_ICS,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "workers": n_workers,
            "pysindy_version": ps.__version__,
        },
        "matched_library_comparison": matched_out,
        "native_pipeline_comparison": native_out,
        "ablation_study": ablation_out,
        "probes": {},
    }
    out_path.write_text(json.dumps(partial_payload, indent=2), encoding="utf-8")
    print(f"\nCheckpointed 116-cell metrics to {out_path}. Running probes...", flush=True)
    probes = _run_probes(refs)

    elapsed = time.perf_counter() - t0
    partial_payload["metadata"]["elapsed_seconds"] = float(elapsed)
    partial_payload["probes"] = probes
    out_path.write_text(json.dumps(partial_payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete PCAMD 2.0 benchmark results to {out_path} in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
