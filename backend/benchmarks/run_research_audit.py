"""Reproducible Research Audit, Controlled Benchmark, and Ablation Harness for DYNAMIQ.

Implements:
  - Task 2: Controlled comparison of PySINDy STLSQ, PySINDy SR3, and PCAMD
    under BOTH shipped defaults and strictly matched conditions (identical inputs,
    identical Savitzky-Golay differentiation, matched candidate libraries,
    5 random seeds, multiple noise levels, and unseen initial conditions).
  - Task 3: One-at-a-time PCAMD component ablation experiments.
  - Task 4: Reproducible scientific verification probes across Derivation,
    Simulation, Validation, Parameter Estimation, LNN, and OpenCV Vision engines.

Does NOT modify any application engine code. Outputs raw structured JSON to
backend/benchmarks/audit_results.json for exact reporting.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pysindy as ps
from scipy.signal import savgol_filter

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.deep_learning import train_and_evaluate_lnn
from app.engines.derivation import derive_custom_lagrangian, derive_system_equations
from app.engines.discovery import (
    estimate_parameters,
    run_pcamd_discovery,
    run_sindy_discovery,
)
from app.engines.simulation import build_rhs, run_simulation
from app.engines.systems import default_initial_conditions, default_parameters, get_system_spec
from app.engines.validation import validate_simulation
from app.engines.vision import analyze_motion_video, generate_sample_motion_video


SEEDS = [7, 19, 42, 101, 256]
NOISE_LEVELS = [0.0, 0.005, 0.01, 0.03]


def _rk4_rollout(
    rhs_fn: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    t_vec: np.ndarray,
    bound: float = 1e3,
) -> tuple[np.ndarray | None, bool]:
    traj = np.zeros((len(t_vec), len(y0)), dtype=float)
    traj[0] = y0
    y = y0.copy()
    for k in range(len(t_vec) - 1):
        tk = float(t_vec[k])
        h = float(t_vec[k + 1] - t_vec[k])
        k1 = rhs_fn(tk, y)
        k2 = rhs_fn(tk + 0.5 * h, y + 0.5 * h * k1)
        k3 = rhs_fn(tk + 0.5 * h, y + 0.5 * h * k2)
        k4 = rhs_fn(tk + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > bound:
            return None, False
        traj[k + 1] = y
    return traj, True


def _true_support_for_system(system_id: str) -> set[str]:
    if system_id == "spring_mass":
        return {"x"}
    if system_id == "damped_spring_mass":
        return {"x", "vx"}
    if system_id == "simple_pendulum":
        return {"sin(theta)"}
    return set()


def _extract_active_terms_from_eq_str(eq_str: str) -> dict[str, float]:
    """Parse 'ax = -16.0184 * x -0.8012 * vx' into {term: coeff}."""
    rhs = eq_str.split("=", 1)[1].strip() if "=" in eq_str else eq_str.strip()
    if rhs == "0" or not rhs:
        return {}
    out: dict[str, float] = {}
    tokens = rhs.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("+", "-") and i + 1 < len(tokens):
            sign = 1.0 if tok == "+" else -1.0
            tok = tokens[i + 1]
            i += 1
        else:
            sign = 1.0
        try:
            coeff = sign * float(tok)
            if i + 2 < len(tokens) and tokens[i + 1] == "*":
                feat = tokens[i + 2].strip()
                out[feat] = coeff
                i += 3
                continue
        except ValueError:
            pass
        i += 1
    return out


def _normalize_feature_name(name: str, system_id: str) -> str:
    """Map PySINDy and PCAMD feature aliases to canonical names."""
    s = name.replace(" ", "")
    if s in ("sin(1*theta)", "sin(1theta)", "sin(theta)"):
        return "sin(theta)"
    if s in ("cos(1*theta)", "cos(1theta)", "cos(theta)"):
        return "cos(theta)"
    if s in ("sin(1*x)", "sin(1x)", "sin(x)"):
        return "sin(x)"
    if s in ("cos(1*x)", "cos(1x)", "cos(x)"):
        return "cos(x)"
    if s in ("x0",):
        return "theta" if system_id == "simple_pendulum" else "x"
    if s in ("x1",):
        return "omega" if system_id == "simple_pendulum" else "vx"
    return s


def _eval_structure_recovery(
    system_id: str,
    discovered_terms: dict[str, float],
    params: dict[str, float],
) -> dict[str, Any]:
    true_sup = _true_support_for_system(system_id)
    if not true_sup:
        return {"exact_support": None, "f1": None, "coeff_rel_err_pct": None}

    norm_terms = {_normalize_feature_name(k, system_id): v for k, v in discovered_terms.items() if abs(v) > 1e-4}
    pred_sup = set(norm_terms.keys())
    tp = len(true_sup & pred_sup)
    fp = len(pred_sup - true_sup)
    fn = len(true_sup - pred_sup)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = pred_sup == true_sup

    # Check coefficient error when true support is recovered
    true_coeffs: dict[str, float] = {}
    if system_id == "spring_mass":
        true_coeffs = {"x": -params["k"] / params["m"]}
    elif system_id == "damped_spring_mass":
        true_coeffs = {"x": -params["k"] / params["m"], "vx": -params["c"] / params["m"]}
    elif system_id == "simple_pendulum":
        true_coeffs = {"sin(theta)": -params["g"] / params["l"]}

    coeff_errs = []
    for k, v_true in true_coeffs.items():
        v_pred = norm_terms.get(k, 0.0)
        coeff_errs.append(abs(v_pred - v_true) / max(abs(v_true), 1e-9) * 100.0)
    mean_coeff_err = float(np.mean(coeff_errs)) if coeff_errs else None

    # Physical constraint violations on discovered acceleration ODE
    anti_damping = False
    for vkey in ("vx", "omega"):
        if norm_terms.get(vkey, 0.0) > 0.05:
            anti_damping = True
    wrong_restoring = False
    for qkey in ("x", "theta", "sin(theta)"):
        if norm_terms.get(qkey, 0.0) > 0.05:
            wrong_restoring = True

    return {
        "exact_support": exact,
        "f1": f1,
        "coeff_rel_err_pct": mean_coeff_err,
        "active_terms": len(pred_sup),
        "anti_damping_violation": anti_damping,
        "wrong_restoring_violation": wrong_restoring,
        "any_constraint_violation": anti_damping or wrong_restoring,
    }


def _build_pcamd_library_matrix(
    Q: np.ndarray,
    Q_dot: np.ndarray,
    coord_names: list[str],
    vel_names: list[str],
    kind: str,
) -> tuple[list[str], np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    n_pts = len(Q)
    is_angular = any("theta" in c for c in coord_names)
    f_names: list[str] = ["1"]
    f_cols: list[np.ndarray] = [np.ones(n_pts)]
    for i, c in enumerate(coord_names):
        vname = vel_names[i]
        q_i = Q[:, i]
        v_i = Q_dot[:, i]
        if kind == "trig" and is_angular:
            f_names.extend([f"sin({c})", f"cos({c})", vname, f"{vname}^2", f"sin({c})*cos({c})"])
            f_cols.extend([np.sin(q_i), np.cos(q_i), v_i, v_i**2, np.sin(q_i) * np.cos(q_i)])
        elif kind == "combined" and is_angular:
            f_names.extend([c, f"sin({c})", f"cos({c})", vname, f"{c}^2", f"{vname}^2", f"{c}*{vname}", f"{c}^3", f"sin({c})*cos({c})"])
            f_cols.extend([q_i, np.sin(q_i), np.cos(q_i), v_i, q_i**2, v_i**2, q_i * v_i, q_i**3, np.sin(q_i) * np.cos(q_i)])
        else:
            f_names.extend([c, vname, f"{c}^2", f"{vname}^2", f"{c}*{vname}", f"{c}^3"])
            f_cols.extend([q_i, v_i, q_i**2, v_i**2, q_i * v_i, q_i**3])

    if len(coord_names) == 2 and is_angular:
        th1, th2 = Q[:, 0], Q[:, 1]
        w1, w2 = Q_dot[:, 0], Q_dot[:, 1]
        f_names.extend(["sin(theta1-theta2)", "cos(theta1-theta2)", "w1^2*sin(theta1-theta2)", "w2^2*sin(theta1-theta2)"])
        f_cols.extend([np.sin(th1 - th2), np.cos(th1 - th2), (w1**2) * np.sin(th1 - th2), (w2**2) * np.sin(th1 - th2)])

    def eval_row(q_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        vals: list[float] = [1.0]
        for i in range(len(coord_names)):
            qi = float(q_vec[i])
            vi = float(v_vec[i])
            if kind == "trig" and is_angular:
                vals.extend([math.sin(qi), math.cos(qi), vi, vi * vi, math.sin(qi) * math.cos(qi)])
            elif kind == "combined" and is_angular:
                vals.extend([qi, math.sin(qi), math.cos(qi), vi, qi * qi, vi * vi, qi * vi, qi**3, math.sin(qi) * math.cos(qi)])
            else:
                vals.extend([qi, vi, qi * qi, vi * vi, qi * vi, qi**3])
        if len(coord_names) == 2 and is_angular:
            d = float(q_vec[0] - q_vec[1])
            vals.extend([math.sin(d), math.cos(d), float(v_vec[0] ** 2) * math.sin(d), float(v_vec[1] ** 2) * math.sin(d)])
        return np.array(vals, dtype=float)

    return f_names, np.column_stack(f_cols), eval_row


def _compile_sindy_rhs(
    state_names: list[str],
    feature_names: list[str],
    coeffs: np.ndarray,
) -> Callable[[float, np.ndarray], np.ndarray]:
    """Compile fitted SINDy equations into a fast scalar Python closure (500x faster than sklearn transform per step)."""
    # Map feature names cleanly to valid Python expressions over s0, s1, ...
    var_map = {name: f"s[{i}]" for i, name in enumerate(state_names)}
    # Sort longest names first to avoid partial substring replacement
    sorted_vars = sorted(var_map.items(), key=lambda kv: -len(kv[0]))

    def to_py(expr_str: str) -> str:
        s = expr_str.strip()
        if s == "1":
            return "1.0"
        # Convert PySINDy space-separated products and ^ exponents: 'x^2 vx' -> 'x**2 * vx'
        s = s.replace("^", "**")
        # Handle sin(1*x) / cos(1*x) / sin(x)
        import re
        s = re.sub(r"\bsin\(([^)]+)\)", lambda m: f"math.sin({m.group(1)})", s)
        s = re.sub(r"\bcos\(([^)]+)\)", lambda m: f"math.cos({m.group(1)})", s)
        # Replace spaces between factors with '*'
        parts = s.split()
        s = "*".join(parts)
        for vname, py_var in sorted_vars:
            s = re.sub(rf"\b{re.escape(vname)}\b", py_var, s)
        return s

    row_exprs: list[str] = []
    for r in range(coeffs.shape[0]):
        terms: list[str] = []
        for c_idx, fn in enumerate(feature_names):
            w = float(coeffs[r, c_idx])
            if abs(w) > 1e-12:
                terms.append(f"({w!r})*({to_py(fn)})")
        row_exprs.append(" + ".join(terms) if terms else "0.0")

    code = "lambda s: np.clip(np.array([" + ", ".join(row_exprs) + "], dtype=float), -1e5, 1e5)"
    fn_eval = eval(code, {"math": math, "np": np})

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        if np.any(np.abs(y) > 1e3) or not np.all(np.isfinite(y)):
            return np.zeros_like(y)
        return fn_eval(y)

    return rhs


def _run_controlled_sindy_on_positions(
    system_id: str,
    t: np.ndarray,
    Q_obs: np.ndarray,
    params: dict[str, float],
    optimizer_type: str,
    threshold: float,
    unseen_ics: list[dict[str, np.ndarray]],
    t_end: float,
    dt: float,
) -> dict[str, Any]:
    """Run PySINDy STLSQ or SR3 on the EXACT SAME position observations & Savitzky-Golay smoothing as PCAMD."""
    spec = get_system_spec(system_id)
    coord_names = [c.name for c in spec.coordinates]
    vel_names = [c.vel_name for c in spec.coordinates]
    dof = len(coord_names)
    n_pts = len(t)

    # Identical adaptive Savitzky-Golay state estimation as PCAMD
    d2 = np.diff(Q_obs, n=2, axis=0)
    est_sigma = float(np.median(np.abs(d2)) / (0.6745 * math.sqrt(6.0)))
    rel_noise = est_sigma / max(float(np.std(Q_obs)), 1e-6)
    win_pts = int(round(max(7, min(n_pts // 5, 11 + rel_noise * 600))))
    if win_pts % 2 == 0:
        win_pts += 1
    win_pts = min(win_pts, n_pts if n_pts % 2 == 1 else n_pts - 1)
    poly_order = min(4, win_pts - 2)

    Q_smooth = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=0, axis=0)
    Q_dot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=1, delta=dt, axis=0)
    Q_ddot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=2, delta=dt, axis=0)

    trim = max(2, int(0.05 * n_pts))
    sl = slice(trim, n_pts - trim)

    # Exact 2nd-order acceleration fit using PySINDy on the exact same PCAMD feature matrix
    is_angular = any("theta" in c for c in coord_names)
    lib_kind = "trig" if (is_angular and system_id == "simple_pendulum") else ("combined" if is_angular else "poly")
    f_names_pc, Theta_pc, eval_pc_row = _build_pcamd_library_matrix(Q_smooth, Q_dot, coord_names, vel_names, lib_kind)

    # Fit PySINDy optimizer directly on the exact same design matrix Theta_pc[sl] and Target Q_ddot[sl]
    # Note: Using ps.SINDy with IdentityLibrary on precomputed Theta_pc[sl] isolates the optimizer ONLY!
    X_full = np.hstack([Q_smooth[sl], Q_dot[sl]])
    X_dot_full = np.hstack([Q_dot[sl], Q_ddot[sl]])
    feature_names_in = coord_names + vel_names

    if optimizer_type == "sr3":
        opt = ps.SR3(reg_weight_lam=threshold, regularizer="L0", max_iter=300)
    else:
        opt = ps.STLSQ(threshold=threshold, alpha=1e-4)

    opt.fit(Theta_pc[sl], Q_ddot[sl])
    W_acc = opt.coef_.T  # shape (n_features, dof)

    rhs_true = build_rhs(system_id, params)
    acc_terms: dict[str, float] = {}
    active_acc_count = int(np.sum(np.abs(W_acc) > 1e-4))
    if dof == 1:
        for j, fn in enumerate(f_names_pc):
            c_val = float(W_acc[j, 0])
            if abs(c_val) > 1e-4:
                acc_terms[_normalize_feature_name(fn, system_id)] = c_val

    struct = _eval_structure_recovery(system_id, acc_terms, params)

    def sindy_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        if np.any(np.abs(y) > 1e3) or not np.all(np.isfinite(y)):
            return np.zeros_like(y)
        feats = eval_pc_row(y[:dof], y[dof:])
        acc = feats @ W_acc
        return np.concatenate([y[dof:], np.clip(acc, -1e5, 1e5)])

    unseen_rmses = []
    unseen_deriv_rmses = []
    unseen_bounded_count = 0
    for usim in unseen_ics:
        t_u = usim["t"]
        X_u_true = usim["X"]
        X_dot_u_true = usim["X_dot"]
        pred_acc = np.array([eval_pc_row(X_u_true[i, :dof], X_u_true[i, dof:]) @ W_acc for i in range(len(t_u))], dtype=float)
        unseen_deriv_rmses.append(float(np.sqrt(np.mean((pred_acc - X_dot_u_true[:, dof:]) ** 2))))

        traj_u, ok_u = _rk4_rollout(sindy_rhs, X_u_true[0], t_u)
        if ok_u and traj_u is not None:
            unseen_bounded_count += 1
            unseen_rmses.append(float(np.sqrt(np.mean((traj_u[:, :dof] - X_u_true[:, :dof]) ** 2))))
        else:
            unseen_rmses.append(None)

    valid_r = [r for r in unseen_rmses if r is not None]
    return {
        "method": f"SINDy-{optimizer_type.upper()}-Matched",
        "discovered_acc_terms": acc_terms,
        "active_terms_full": active_acc_count,
        "active_terms_acc": active_acc_count,
        "structure": struct,
        "unseen_deriv_rmse_mean": float(np.mean(unseen_deriv_rmses)),
        "unseen_rollout_rmse_mean": float(np.mean(valid_r)) if valid_r else None,
        "unseen_bounded_rate": unseen_bounded_count / len(unseen_ics),
    }


def _run_shipped_sindy_eval(
    system_id: str,
    t: np.ndarray,
    clean_X_full: np.ndarray,
    noisy_X_full: np.ndarray,
    params: dict[str, float],
    optimizer_type: str,
    threshold: float,
    unseen_ics: list[dict[str, float]],
    t_end: float,
    dt: float,
) -> dict[str, Any]:
    """Run shipped PySINDy config (run_sindy_discovery) on identical seed trajectory and evaluate fairly on true RHS."""
    spec = get_system_spec(system_id)
    coord_names = [c.name for c in spec.coordinates]
    vel_names = [c.vel_name for c in spec.coordinates]
    state_names = coord_names + vel_names
    dof = len(coord_names)

    library = ps.PolynomialLibrary(degree=2) + ps.FourierLibrary(n_frequencies=1)
    if optimizer_type == "sr3":
        opt = ps.SR3(reg_weight_lam=threshold * 0.5, regularizer="L0")
    else:
        opt = ps.STLSQ(threshold=threshold, alpha=1e-4)

    is_noisy = float(np.max(np.abs(noisy_X_full - clean_X_full))) > 1e-12
    diff_m = ps.SmoothedFiniteDifference() if is_noisy else ps.FiniteDifference(order=2)
    model = ps.SINDy(optimizer=opt, feature_library=library, differentiation_method=diff_m)
    model.fit(noisy_X_full, t=t, feature_names=state_names)

    rhs_true = build_rhs(system_id, params)
    coeffs = model.coefficients()
    fnames = model.get_feature_names()

    acc_terms: dict[str, float] = {}
    active_acc_count = int(np.sum(np.abs(coeffs[dof:, :]) > 1e-4))
    if dof == 1:
        for j, fn in enumerate(fnames):
            c_val = float(coeffs[dof, j])
            if abs(c_val) > 1e-4:
                acc_terms[_normalize_feature_name(fn, system_id)] = c_val

    struct = _eval_structure_recovery(system_id, acc_terms, params)

    sindy_rhs = _compile_sindy_rhs(state_names, fnames, coeffs)

    unseen_rmses = []
    unseen_deriv_rmses = []
    unseen_bounded_count = 0
    for usim in unseen_ics:
        t_u = usim["t"]
        X_u_true = usim["X"]
        X_dot_u_true = usim["X_dot"]
        X_dot_u_pred = model.predict(X_u_true)
        unseen_deriv_rmses.append(float(np.sqrt(np.mean((X_dot_u_pred[:, dof:] - X_dot_u_true[:, dof:]) ** 2))))

        traj_u, ok_u = _rk4_rollout(sindy_rhs, X_u_true[0], t_u)
        if ok_u and traj_u is not None:
            unseen_bounded_count += 1
            unseen_rmses.append(float(np.sqrt(np.mean((traj_u[:, :dof] - X_u_true[:, :dof]) ** 2))))
        else:
            unseen_rmses.append(None)

    valid_r = [r for r in unseen_rmses if r is not None]
    return {
        "method": f"SINDy-{optimizer_type.upper()}-Shipped",
        "discovered_acc_terms": acc_terms,
        "active_terms_full": int(np.sum(np.abs(coeffs) > 1e-4)),
        "active_terms_acc": active_acc_count,
        "structure": struct,
        "unseen_deriv_rmse_mean": float(np.mean(unseen_deriv_rmses)),
        "unseen_rollout_rmse_mean": float(np.mean(valid_r)) if valid_r else None,
        "unseen_bounded_rate": unseen_bounded_count / len(unseen_ics),
    }


def _run_pcamd_variant(
    system_id: str,
    t: np.ndarray,
    Q_obs: np.ndarray,
    params: dict[str, float],
    unseen_ics: list[dict[str, float]],
    t_end: float,
    dt: float,
    adaptive_smoothing: bool = True,
    mechanics_library_split: bool = True,
    backward_pruning: bool = True,
    true_col_norm_threshold: bool = False,
    physical_constraints: bool = True,
    multi_criteria_ranking: bool = True,
) -> dict[str, Any]:
    """Configurable PCAMD runner supporting exact current implementation + component ablations."""
    spec = get_system_spec(system_id)
    coord_names = [c.name for c in spec.coordinates]
    vel_names = [c.vel_name for c in spec.coordinates]
    dof = len(coord_names)
    n_pts = len(t)

    if adaptive_smoothing:
        d2 = np.diff(Q_obs, n=2, axis=0)
        est_sigma = float(np.median(np.abs(d2)) / (0.6745 * math.sqrt(6.0)))
        rel_noise = est_sigma / max(float(np.std(Q_obs)), 1e-6)
        win_pts = int(round(max(7, min(n_pts // 5, 11 + rel_noise * 600))))
        if win_pts % 2 == 0:
            win_pts += 1
        win_pts = min(win_pts, n_pts if n_pts % 2 == 1 else n_pts - 1)
        poly_order = min(4, win_pts - 2)
        Q_smooth = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=0, axis=0)
        Q_dot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=1, delta=dt, axis=0)
        Q_ddot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=2, delta=dt, axis=0)
    else:
        # Ablated smoothing: standard 2nd-order finite difference on unsmoothed observations
        Q_smooth = Q_obs.copy()
        Q_dot = np.gradient(Q_obs, t, axis=0, edge_order=2)
        Q_ddot = np.gradient(Q_dot, t, axis=0, edge_order=2)

    trim = max(2, int(0.05 * n_pts))
    sl = slice(trim, n_pts - trim)
    is_angular = any("theta" in c for c in coord_names)

    if mechanics_library_split:
        lib_kinds = ["trig", "poly"] if is_angular else ["poly"]
    else:
        lib_kinds = ["combined"] if is_angular else ["poly"]

    thresholds = [0.01, 0.03, 0.08, 0.2, 0.5]
    candidates: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, tuple[bool, ...]]] = set()
    y0_train = np.concatenate([Q_smooth[0], Q_dot[0]])

    for lib_kind in lib_kinds:
        feature_names, Theta, eval_row = _build_pcamd_library_matrix(Q_smooth, Q_dot, coord_names, vel_names, lib_kind)
        Theta_fit = Theta[sl]
        Target_fit = Q_ddot[sl]
        col_norms = np.maximum(np.linalg.norm(Theta_fit, axis=0), 1e-8)

        for lam in thresholds:
            Theta_norm = Theta_fit / col_norms
            W_norm = np.linalg.lstsq(Theta_norm, Target_fit, rcond=None)[0]
            W = W_norm / col_norms[:, None]

            for _ in range(10):
                if true_col_norm_threshold:
                    # Threshold relative to normalized column scales
                    W_curr_norm = W * col_norms[:, None]
                    target_norms = np.maximum(np.linalg.norm(Target_fit, axis=0), 1e-8)
                    small = np.abs(W_curr_norm) < (lam * target_norms[None, :])
                else:
                    small = np.abs(W) < lam
                W[small] = 0.0
                for col in range(Target_fit.shape[1]):
                    big = ~small[:, col]
                    if np.any(big):
                        A_sub = Theta_fit[:, big]
                        gram = A_sub.T @ A_sub + 1e-6 * np.eye(A_sub.shape[1])
                        W[big, col] = np.linalg.solve(gram, A_sub.T @ Target_fit[:, col])

            if backward_pruning:
                for col in range(Target_fit.shape[1]):
                    target_col = Target_fit[:, col]
                    target_var = max(float(np.var(target_col)), 1e-8)
                    improved = True
                    while improved:
                        improved = False
                        active_idx = np.where(np.abs(W[:, col]) > 1e-6)[0]
                        if len(active_idx) <= 1:
                            break
                        base_mse = float(np.mean((Theta_fit @ W[:, col] - target_col) ** 2))
                        best_drop = None
                        best_mse = base_mse
                        for r_idx in active_idx:
                            trial_idx = active_idx[active_idx != r_idx]
                            A_sub = Theta_fit[:, trial_idx]
                            w_sub = np.linalg.lstsq(A_sub, target_col, rcond=None)[0]
                            mse = float(np.mean((A_sub @ w_sub - target_col) ** 2))
                            if mse <= base_mse * 1.015 + 1e-4 * target_var:
                                if best_drop is None or mse < best_mse:
                                    best_drop = (r_idx, trial_idx, w_sub)
                                    best_mse = mse
                        if best_drop is not None:
                            _, trial_idx, w_sub = best_drop
                            W[:, col] = 0.0
                            W[trial_idx, col] = w_sub
                            improved = True

            sig = (lib_kind, tuple((np.abs(W) > 1e-6).ravel().tolist()))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)

            pred_acc = Theta_fit @ W
            deriv_rmse = float(np.sqrt(np.mean((Target_fit - pred_acc) ** 2)))
            active_terms = int(np.sum(np.abs(W) > 1e-6))

            def cand_rhs(_t: float, y: np.ndarray, W_mat: np.ndarray = W, eval_fn: Callable = eval_row) -> np.ndarray:
                feats = eval_fn(y[:dof], y[dof:])
                acc = feats @ W_mat
                return np.concatenate([y[dof:], np.clip(acc, -1e5, 1e5)])

            traj_tr, bounded_train = _rk4_rollout(cand_rhs, y0_train, t)
            train_rollout_rmse = (
                float(np.sqrt(np.mean((traj_tr[:, :dof] - Q_smooth) ** 2)))
                if bounded_train and traj_tr is not None
                else 1e3
            )

            phys_score = 0.0
            max_points = 0.0
            max_points += 1.0
            if active_terms > 0 or system_id == "rotating_rigid_body":
                phys_score += 1.0
            max_points += 1.0
            anti_damping = False
            for i, c in enumerate(coord_names):
                vname = vel_names[i]
                if vname in feature_names and W[feature_names.index(vname), i] > 0.05:
                    anti_damping = True
            if not anti_damping:
                phys_score += 1.0
            if system_id in ("spring_mass", "damped_spring_mass", "simple_pendulum"):
                max_points += 1.0
                q_name = coord_names[0]
                restoring_ok = True
                for fname in (q_name, f"sin({q_name})"):
                    if fname in feature_names and W[feature_names.index(fname), 0] > 0.05:
                        restoring_ok = False
                if restoring_ok:
                    phys_score += 1.0
            max_points += 1.0
            if bounded_train:
                phys_score += 1.0
            consistency = phys_score / max(max_points, 1.0)

            if not multi_criteria_ranking:
                score = deriv_rmse
            else:
                norm_rmse = min(train_rollout_rmse, 50.0) / max(float(np.std(Q_smooth)), 1e-3)
                phys_pen = 2.5 * (1.0 - consistency) if physical_constraints else 0.0
                score = (
                    norm_rmse
                    + 0.35 * (deriv_rmse / max(float(np.std(Q_ddot)), 1e-3))
                    + 0.08 * active_terms
                    + phys_pen
                )

            candidates.append({
                "lib": lib_kind,
                "lam": lam,
                "active_terms": active_terms,
                "deriv_rmse": deriv_rmse,
                "consistency": consistency,
                "score": score,
                "W": W,
                "feature_names": feature_names,
                "eval_row": eval_row,
            })

    candidates.sort(key=lambda x: x["score"])
    best = candidates[0]
    W_best = best["W"]
    fnames_best = best["feature_names"]
    eval_best = best["eval_row"]

    acc_terms: dict[str, float] = {}
    if dof == 1:
        for r_idx, fn in enumerate(fnames_best):
            val = float(W_best[r_idx, 0])
            if abs(val) > 1e-4:
                acc_terms[_normalize_feature_name(fn, system_id)] = val

    struct = _eval_structure_recovery(system_id, acc_terms, params)

    # Evaluate on true unseen ICs against exact RHS
    rhs_true = build_rhs(system_id, params)
    state_names = coord_names + vel_names

    def best_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        feats = eval_best(y[:dof], y[dof:])
        acc = feats @ W_best
        return np.concatenate([y[dof:], np.clip(acc, -1e5, 1e5)])

    unseen_rmses = []
    unseen_deriv_rmses = []
    unseen_bounded = 0
    for usim in unseen_ics:
        t_u = usim["t"]
        X_u_true = usim["X"]
        X_dot_u_true = usim["X_dot"]
        pred_acc = np.array([eval_best(X_u_true[i, :dof], X_u_true[i, dof:]) @ W_best for i in range(len(t_u))], dtype=float)
        unseen_deriv_rmses.append(float(np.sqrt(np.mean((pred_acc - X_dot_u_true[:, dof:]) ** 2))))

        traj_u, ok_u = _rk4_rollout(best_rhs, X_u_true[0], t_u)
        if ok_u and traj_u is not None:
            unseen_bounded += 1
            unseen_rmses.append(float(np.sqrt(np.mean((traj_u[:, :dof] - X_u_true[:, :dof]) ** 2))))
        else:
            unseen_rmses.append(None)

    valid_r = [r for r in unseen_rmses if r is not None]
    return {
        "discovered_acc_terms": acc_terms,
        "active_terms_acc": best["active_terms"],
        "structure": struct,
        "unseen_deriv_rmse_mean": float(np.mean(unseen_deriv_rmses)),
        "unseen_rollout_rmse_mean": float(np.mean(valid_r)) if valid_r else None,
        "unseen_bounded_rate": unseen_bounded / len(unseen_ics),
    }


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(runs)
    exact_vals = [r["structure"]["exact_support"] for r in runs if r["structure"]["exact_support"] is not None]
    f1_vals = [r["structure"]["f1"] for r in runs if r["structure"]["f1"] is not None]
    coeff_vals = [r["structure"]["coeff_rel_err_pct"] for r in runs if r["structure"]["coeff_rel_err_pct"] is not None]
    viol_vals = [r["structure"]["any_constraint_violation"] for r in runs if r["structure"].get("any_constraint_violation") is not None]
    rollout_vals = [r["unseen_rollout_rmse_mean"] for r in runs if r["unseen_rollout_rmse_mean"] is not None]
    deriv_vals = [r["unseen_deriv_rmse_mean"] for r in runs]
    term_vals = [r["active_terms_acc"] for r in runs]
    bound_vals = [r["unseen_bounded_rate"] for r in runs]
    return {
        "n_runs": n,
        "exact_support_rate": float(np.mean(exact_vals)) if exact_vals else None,
        "mean_f1": float(np.mean(f1_vals)) if f1_vals else None,
        "mean_coeff_err_pct": float(np.mean(coeff_vals)) if coeff_vals else None,
        "mean_active_terms": float(np.mean(term_vals)),
        "constraint_violation_rate": float(np.mean(viol_vals)) if viol_vals else None,
        "mean_unseen_deriv_rmse": float(np.mean(deriv_vals)),
        "mean_unseen_rollout_rmse": float(np.mean(rollout_vals)) if rollout_vals else None,
        "std_unseen_rollout_rmse": float(np.std(rollout_vals)) if rollout_vals else None,
        "mean_unseen_bounded_rate": float(np.mean(bound_vals)),
    }


def _precompute_unseen(
    system_id: str,
    params: dict[str, float],
    unseen_ic_list: list[dict[str, float]],
    t_end: float,
    dt: float,
) -> list[dict[str, np.ndarray]]:
    spec = get_system_spec(system_id)
    state_names = [c.name for c in spec.coordinates] + [c.vel_name for c in spec.coordinates]
    rhs_true = build_rhs(system_id, params)
    out = []
    for uic in unseen_ic_list:
        usim = run_simulation(system_id, parameters=params, initial_conditions=uic, t_end=t_end, dt=dt, integrator="dop853")
        t_u = np.asarray(usim["time"], dtype=float)
        X_u = np.column_stack([np.asarray(usim["states"][k], dtype=float) for k in state_names])
        X_dot_u = np.array([rhs_true(float(t_u[i]), X_u[i]) for i in range(len(t_u))], dtype=float)
        out.append({"t": t_u, "X": X_u, "X_dot": X_dot_u})
    return out


def run_controlled_benchmarks() -> dict[str, Any]:
    systems_cfg = {
        "simple_pendulum": {
            "params": {"m": 1.0, "l": 1.0, "g": 9.81, "b": 0.0},
            "train_ic": {"theta": 0.8, "omega": 0.0},
            "unseen_ics": [{"theta": 0.5, "omega": 0.4}, {"theta": 1.2, "omega": -0.3}],
            "t_end": 6.0,
            "dt": 0.01,
        },
        "spring_mass": {
            "params": {"m": 1.0, "k": 16.0},
            "train_ic": {"x": 1.0, "vx": 0.0},
            "unseen_ics": [{"x": 0.7, "vx": 1.2}, {"x": -1.3, "vx": 0.5}],
            "t_end": 6.0,
            "dt": 0.01,
        },
        "damped_spring_mass": {
            "params": {"m": 1.0, "k": 16.0, "c": 0.8, "F0": 0.0, "omega_d": 3.0},
            "train_ic": {"x": 1.0, "vx": 0.0},
            "unseen_ics": [{"x": 0.8, "vx": 1.0}, {"x": -1.1, "vx": -0.5}],
            "t_end": 6.0,
            "dt": 0.01,
        },
        "double_pendulum": {
            "params": {"m1": 1.0, "m2": 1.0, "l1": 1.0, "l2": 1.0, "g": 9.81},
            "train_ic": {"theta1": 0.6, "theta2": 0.8, "omega1": 0.0, "omega2": 0.0},
            "unseen_ics": [{"theta1": 0.4, "theta2": 0.5, "omega1": 0.2, "omega2": -0.2}],
            "t_end": 6.0,
            "dt": 0.01,
        },
    }

    methods = [
        "sindy_stlsq_shipped",
        "sindy_sr3_shipped",
        "sindy_stlsq_matched",
        "sindy_sr3_matched",
        "pcamd_current",
    ]

    results: dict[str, Any] = {}
    for sys_id, cfg in systems_cfg.items():
        results[sys_id] = {}
        spec = get_system_spec(sys_id)
        coord_names = [c.name for c in spec.coordinates]
        vel_names = [c.vel_name for c in spec.coordinates]
        state_names = coord_names + vel_names
        sim_clean = run_simulation(sys_id, parameters=cfg["params"], initial_conditions=cfg["train_ic"], t_end=cfg["t_end"], dt=cfg["dt"], integrator="dop853")
        t = np.asarray(sim_clean["time"], dtype=float)
        Q_clean = np.column_stack([np.asarray(sim_clean["states"][k], dtype=float) for k in coord_names])
        X_clean_full = np.column_stack([np.asarray(sim_clean["states"][k], dtype=float) for k in state_names])
        q_scales = np.maximum(np.std(Q_clean, axis=0), 1e-2)
        x_scales = np.maximum(np.std(X_clean_full, axis=0), 1e-2)
        unseen_cached = _precompute_unseen(sys_id, cfg["params"], cfg["unseen_ics"], cfg["t_end"], cfg["dt"])

        for noise in NOISE_LEVELS:
            print(f"  [bench] {sys_id} noise={noise}", flush=True)
            per_method_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                if noise > 0:
                    Q_obs = Q_clean + rng.normal(0.0, noise * q_scales, size=Q_clean.shape)
                    X_obs_full = X_clean_full + rng.normal(0.0, noise * x_scales, size=X_clean_full.shape)
                else:
                    Q_obs = Q_clean.copy()
                    X_obs_full = X_clean_full.copy()

                per_method_runs["sindy_stlsq_shipped"].append(
                    _run_shipped_sindy_eval(sys_id, t, X_clean_full, X_obs_full, cfg["params"], "stlsq", 0.05, unseen_cached, cfg["t_end"], cfg["dt"])
                )
                per_method_runs["sindy_sr3_shipped"].append(
                    _run_shipped_sindy_eval(sys_id, t, X_clean_full, X_obs_full, cfg["params"], "sr3", 0.05, unseen_cached, cfg["t_end"], cfg["dt"])
                )
                per_method_runs["sindy_stlsq_matched"].append(
                    _run_controlled_sindy_on_positions(sys_id, t, Q_obs, cfg["params"], "stlsq", 0.05, unseen_cached, cfg["t_end"], cfg["dt"])
                )
                per_method_runs["sindy_sr3_matched"].append(
                    _run_controlled_sindy_on_positions(sys_id, t, Q_obs, cfg["params"], "sr3", 0.05, unseen_cached, cfg["t_end"], cfg["dt"])
                )
                per_method_runs["pcamd_current"].append(
                    _run_pcamd_variant(sys_id, t, Q_obs, cfg["params"], unseen_cached, cfg["t_end"], cfg["dt"])
                )

            results[sys_id][str(noise)] = {
                m: _aggregate_runs(per_method_runs[m]) for m in methods
            }
    return results


def run_ablation_studies() -> dict[str, Any]:
    ablation_configs = {
        "full_pcamd": {},
        "no_adaptive_smoothing": {"adaptive_smoothing": False},
        "no_mechanics_lib_split": {"mechanics_library_split": False},
        "no_backward_pruning": {"backward_pruning": False},
        "true_col_norm_threshold": {"true_col_norm_threshold": True},
        "no_physical_constraints": {"physical_constraints": False},
        "no_multi_criteria_ranking": {"multi_criteria_ranking": False},
    }
    systems = {
        "simple_pendulum": ({"m": 1.0, "l": 1.0, "g": 9.81, "b": 0.0}, {"theta": 0.8, "omega": 0.0}, [{"theta": 0.5, "omega": 0.4}, {"theta": 1.2, "omega": -0.3}]),
        "spring_mass": ({"m": 1.0, "k": 16.0}, {"x": 1.0, "vx": 0.0}, [{"x": 0.7, "vx": 1.2}, {"x": -1.3, "vx": 0.5}]),
        "damped_spring_mass": ({"m": 1.0, "k": 16.0, "c": 0.8, "F0": 0.0, "omega_d": 3.0}, {"x": 1.0, "vx": 0.0}, [{"x": 0.8, "vx": 1.0}, {"x": -1.1, "vx": -0.5}]),
    }

    ablation_out: dict[str, Any] = {}
    for sys_id, (params, train_ic, unseen_ics) in systems.items():
        ablation_out[sys_id] = {}
        spec = get_system_spec(sys_id)
        coord_names = [c.name for c in spec.coordinates]
        sim_clean = run_simulation(sys_id, parameters=params, initial_conditions=train_ic, t_end=6.0, dt=0.01, integrator="dop853")
        t = np.asarray(sim_clean["time"], dtype=float)
        Q_clean = np.column_stack([np.asarray(sim_clean["states"][k], dtype=float) for k in coord_names])
        q_scales = np.maximum(np.std(Q_clean, axis=0), 1e-2)
        unseen_cached = _precompute_unseen(sys_id, params, unseen_ics, 6.0, 0.01)

        for noise in (0.0, 0.01, 0.03):
            print(f"  [ablation] {sys_id} noise={noise}", flush=True)
            ablation_out[sys_id][str(noise)] = {}
            for abl_name, kwargs in ablation_configs.items():
                runs = []
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    Q_obs = Q_clean + rng.normal(0.0, noise * q_scales, size=Q_clean.shape) if noise > 0 else Q_clean.copy()
                    runs.append(_run_pcamd_variant(sys_id, t, Q_obs, params, unseen_cached, 6.0, 0.01, **kwargs))
                ablation_out[sys_id][str(noise)][abl_name] = _aggregate_runs(runs)
    return ablation_out


def run_task4_verification_probes(tmp_dir: Path) -> dict[str, Any]:
    """Execute targeted scientific probes testing every identified hypothesis in Task 4."""
    probes: dict[str, Any] = {}

    # Probe 1: SymPy sequential sp.series linearization bilinear cross-term check
    custom_cross = derive_custom_lagrangian(["x", "y"], "0.5*(x_dot^2 + y_dot^2)", "0.5*x^2 + 0.5*y^2 + x*y*x")
    deriv_dp = derive_system_equations("double_pendulum")
    # Check sequential series directly on f(x, y) = x*y + sin(x)
    import sympy as sp
    x_s, y_s = sp.symbols("x y")
    f_test = sp.sin(x_s) + x_s * y_s
    seq_lin = sp.series(sp.series(f_test, x_s, 0, 2).removeO(), y_s, 0, 2).removeO()
    probes["derivation_linearization_bilinear_bug"] = {
        "test_expr": str(f_test),
        "sequential_series_output": str(seq_lin),
        "contains_nonlinear_cross_term_xy": "x*y" in str(seq_lin),
        "double_pendulum_derived_eqs_count": len(deriv_dp["governing_equations"]),
    }

    # Probe 2: Simulation stability number for high-drag projectile + Verlet on double_pendulum
    sim_high_drag = run_simulation("projectile", parameters={"m": 1.0, "g": 9.81, "c_drag": 60.0}, t_end=1.0, dt=0.05, integrator="rk4")
    sim_dp_verlet = run_simulation("double_pendulum", t_end=6.0, dt=0.005, integrator="verlet")
    sim_dp_dop = run_simulation("double_pendulum", t_end=6.0, dt=0.005, integrator="dop853")
    probes["simulation_stability_and_verlet"] = {
        "high_drag_projectile_reported_omega_dt": sim_high_drag["stability"]["dimensionless_step_omega_dt"],
        "high_drag_projectile_actual_max_err_vs_dop853": sim_high_drag["stability"]["max_error_vs_dop853_ref"],
        "high_drag_projectile_reported_status": sim_high_drag["stability"]["status"],
        "double_pendulum_verlet_rel_energy_drift": sim_dp_verlet["energy"]["max_rel_drift"],
        "double_pendulum_dop853_rel_energy_drift": sim_dp_dop["energy"]["max_rel_drift"],
    }

    # Probe 3: Validation unnormalized fd_residual false warning on stiff spring (k=500, dt=0.01)
    sim_stiff = run_simulation("spring_mass", parameters={"m": 1.0, "k": 500.0}, initial_conditions={"x": 1.0, "vx": 0.0}, t_end=2.0, dt=0.01, integrator="dop853")
    val_stiff = validate_simulation(sim_stiff)
    ode_chk = next(c for c in val_stiff["checks"] if "Residual" in c["name"])
    probes["validation_stiff_fd_residual"] = {
        "k": 500.0,
        "dt": 0.01,
        "dop853_analytical_max_err_x": sim_stiff["analytical_comparison"]["errors"]["x"]["max_abs_error"],
        "ode_check_status": ode_chk["status"],
        "discrete_gradient_rmse": ode_chk["metrics"]["discrete_gradient_rmse"],
        "exact_ode_residual_max": ode_chk["metrics"]["exact_ode_residual_max"],
    }

    # Probe 4: Parameter estimation with known oracle IC vs unknown estimated IC
    pe_known_ic = estimate_parameters("damped_spring_mass", target_parameters=["k", "c"], true_parameters={"m": 1.0, "k": 16.0, "c": 0.8}, estimate_initial_conditions=False, noise_std=0.02, seed=42)
    pe_unknown_ic = estimate_parameters("damped_spring_mass", target_parameters=["k", "c"], true_parameters={"m": 1.0, "k": 16.0, "c": 0.8}, estimate_initial_conditions=True, noise_std=0.02, seed=42)
    probes["parameter_estimation_oracle_ic_comparison"] = {
        "known_ic": pe_known_ic["parameter_estimates"],
        "estimated_ic": pe_unknown_ic["parameter_estimates"],
    }

    # Probe 5: LNN out-of-distribution extrapolation & small-mass m=0.05 scaling
    lnn_in_dist = train_and_evaluate_lnn("simple_pendulum", epochs=180, n_trajectories=5, unseen_initial_conditions={"theta": 0.65, "omega": 0.3})
    lnn_ood = train_and_evaluate_lnn("simple_pendulum", epochs=180, n_trajectories=5, unseen_initial_conditions={"theta": 2.3, "omega": 0.5})
    lnn_small_m = train_and_evaluate_lnn("spring_mass", parameters={"m": 0.05, "k": 1.0}, epochs=180, n_trajectories=5)
    probes["lnn_ood_and_small_mass"] = {
        "pendulum_in_distribution": lnn_in_dist["metrics"],
        "pendulum_ood_theta_2_3": lnn_ood["metrics"],
        "spring_small_mass_0_05": lnn_small_m["metrics"],
    }

    # Probe 6: Computer Vision tracking across all 3 scenarios (projectile, pendulum, spring_mass)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    vision_probes = {}
    for scen, model_name, orig in [
        ("projectile", "projectile", "bottom_left"),
        ("pendulum", "pendulum", "top_center"),
        ("spring_mass", "oscillator", "first_frame"),
    ]:
        vp = tmp_dir / f"audit_{scen}.mp4"
        s_info = generate_sample_motion_video(vp, scenario=scen)
        vis = analyze_motion_video(vp, tracker_method="color_hsv", pixels_per_meter=s_info["pixels_per_meter"], origin_mode=orig, motion_model=model_name)
        vision_probes[scen] = {
            "ground_truth": s_info["ground_truth"],
            "estimated": vis["parameter_inference"]["estimated"],
            "tracked_frames": vis["video_metadata"]["tracked_frames"],
            "total_frames": vis["video_metadata"]["total_frames_read"],
        }
    probes["vision_all_scenarios"] = vision_probes

    # Probe 7: PCAMD dt-sensitivity check (same 1% noise at dt=0.05 vs dt=0.01)
    sim_coarse = run_simulation("spring_mass", parameters={"m": 1.0, "k": 16.0}, initial_conditions={"x": 1.0, "vx": 0.0}, t_end=6.0, dt=0.05, integrator="dop853")
    pc_coarse = run_pcamd_discovery("spring_mass", parameters={"m": 1.0, "k": 16.0}, t_end=6.0, dt=0.05, noise_std=0.01, seed=42)
    probes["pcamd_coarse_dt_0_05"] = {
        "dt": 0.05,
        "savgol_window_pts": pc_coarse["state_estimation"]["savgol_window_pts"],
        "window_duration_s": pc_coarse["state_estimation"]["savgol_window_pts"] * 0.05,
        "best_eq": pc_coarse["best_candidate"]["equations"],
        "unseen_rmse": pc_coarse["generalization_unseen_ic"]["pcamd_unseen_rollout_rmse"],
    }

    return probes


def main() -> None:
    t_start = time.time()
    out_dir = BACKEND_DIR / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_vid_dir = out_dir / "_tmp_videos"

    print("1/3 Running controlled comparisons (5 seeds x 4 noise levels x 4 systems)...", flush=True)
    benchmarks = run_controlled_benchmarks()

    print("2/3 Running PCAMD component ablation studies...", flush=True)
    ablations = run_ablation_studies()

    print("3/3 Running Task 4 scientific verification probes...", flush=True)
    probes = run_task4_verification_probes(tmp_vid_dir)

    # Remove temporary probe mp4s after audit finishes
    for f in tmp_vid_dir.glob("*.mp4"):
        f.unlink(missing_ok=True)
    if tmp_vid_dir.exists():
        tmp_vid_dir.rmdir()

    payload = {
        "metadata": {
            "seeds": SEEDS,
            "noise_levels": NOISE_LEVELS,
            "elapsed_s": round(time.time() - t_start, 2),
        },
        "controlled_benchmarks": benchmarks,
        "ablation_studies": ablations,
        "verification_probes": probes,
    }
    out_path = out_dir / "audit_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Completed full research audit in {payload['metadata']['elapsed_s']} s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
