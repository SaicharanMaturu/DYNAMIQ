"""Core Engine 3: Machine Learning and Equation Discovery (PyTorch + PySINDy + SymPy).

Implements:
  A. Sparse Identification of Nonlinear Dynamics (SINDy via PySINDy)
  B. Gradient & Nonlinear Least-Squares Physical Parameter Estimation (PyTorch + SciPy)
  C. Physics-Constrained Adaptive Mechanics Discovery (PCAMD) research pipeline
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

import numpy as np
import pysindy as ps
import sympy as sp
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from app.engines.simulation import run_simulation
from app.engines.systems import default_initial_conditions, default_parameters, get_system_spec


def _ground_truth_equations(system_id: str, params: dict[str, float]) -> list[str]:
    if system_id == "projectile":
        c_m = params["c_drag"] / params["m"]
        eqs = [f"vx_dot = {-c_m:.4f} * vx" if c_m > 0 else "vx_dot = 0"]
        eqs.append(f"vy_dot = {-params['g']:.4f}" + (f" + {-c_m:.4f} * vy" if c_m > 0 else ""))
        return eqs
    if system_id == "spring_mass":
        w2 = params["k"] / params["m"]
        return [f"vx_dot = {-w2:.4f} * x"]
    if system_id == "damped_spring_mass":
        w2 = params["k"] / params["m"]
        cm = params["c"] / params["m"]
        eq = f"vx_dot = {-w2:.4f} * x" + (f" + {-cm:.4f} * vx" if cm > 0 else "")
        if params.get("F0", 0.0) != 0.0:
            eq += f" + ({params['F0']/params['m']:.4f}) * cos({params['omega_d']:.4f}*t)"
        return [eq]
    if system_id == "simple_pendulum":
        gl = params["g"] / params["l"]
        bm = params["b"] / (params["m"] * params["l"] ** 2)
        eq = f"omega_dot = {-gl:.4f} * sin(theta)" + (f" + {-bm:.4f} * omega" if bm > 0 else "")
        return [eq]
    if system_id == "rotating_rigid_body":
        tau_I = params["tau"] / params["I"]
        b_I = params["b_rot"] / params["I"]
        terms = []
        if tau_I != 0:
            terms.append(f"{tau_I:.4f}")
        if b_I != 0:
            terms.append(f"{-b_I:.4f} * omega")
        return [f"omega_dot = {' + '.join(terms) if terms else '0'}"]
    if system_id == "euler_rigid_body":
        I1, I2, I3 = params["I1"], params["I2"], params["I3"]
        return [
            f"wx_dot = {(I2 - I3)/I1:.4f} * wy * wz",
            f"wy_dot = {(I3 - I1)/I2:.4f} * wx * wz",
            f"wz_dot = {(I1 - I2)/I3:.4f} * wx * wy",
        ]
    return ["Coupled nonlinear 2-DoF multibody Euler-Lagrange ODE"]


def _generate_training_data(
    system_id: str,
    parameters: dict[str, float] | None,
    initial_conditions: dict[str, float] | None,
    t_end: float,
    dt: float,
    noise_std: float,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sim = run_simulation(
        system_id=system_id,
        parameters=parameters,
        initial_conditions=initial_conditions,
        t_end=t_end,
        dt=dt,
        integrator="dop853",
    )
    t = np.asarray(sim["time"], dtype=float)
    state_names = list(sim["states"].keys())
    clean_X = np.column_stack([np.asarray(sim["states"][k], dtype=float) for k in state_names])
    if noise_std > 0:
        scales = np.maximum(np.std(clean_X, axis=0), 1e-3)
        noisy_X = clean_X + rng.normal(0.0, noise_std * scales, size=clean_X.shape)
    else:
        noisy_X = clean_X.copy()
    return {
        "t": t,
        "state_names": state_names,
        "clean_X": clean_X,
        "noisy_X": noisy_X,
        "parameters": sim["parameters"],
        "initial_conditions": sim["initial_conditions"],
    }


def _safe_rollout_sindy(
    model: ps.SINDy,
    x0: np.ndarray,
    t_eval: np.ndarray,
    bound_limit: float = 1e4,
) -> tuple[np.ndarray | None, bool]:
    """Integrate a discovered SINDy ODE forward safely with divergence protection."""

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        if np.any(np.abs(y) > bound_limit) or not np.all(np.isfinite(y)):
            return np.zeros_like(y)
        pred = model.predict(y.reshape(1, -1))[0]
        return np.clip(pred, -1e5, 1e5)

    try:
        sol = solve_ivp(
            rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            x0,
            method="RK45",
            t_eval=t_eval,
            rtol=1e-6,
            atol=1e-8,
        )
        if not sol.success or sol.y.shape[1] != len(t_eval):
            return None, False
        traj = sol.y.T
        if not np.all(np.isfinite(traj)) or np.max(np.abs(traj)) > bound_limit:
            return None, False
        return traj, True
    except Exception:
        return None, False


def _latex_symbol_dot(target: str) -> str:
    """Format state time-derivative LHS accurately in LaTeX (e.g., theta1 -> \\dot{\\theta}_{1})."""
    greek = {"theta": r"\theta", "omega": r"\omega", "alpha": r"\alpha", "phi": r"\phi", "psi": r"\psi"}
    m = re.fullmatch(r"([a-zA-Z]+?)(\d+)", target)
    if m:
        base, idx = m.group(1), m.group(2)
        base_tex = greek.get(base, sp.latex(sp.Symbol(base)))
        return rf"\dot{{{base_tex}}}_{{{idx}}}"
    if "_" in target:
        return rf"\frac{{d({sp.latex(sp.Symbol(target))})}}{{dt}}"
    base_tex = greek.get(target, sp.latex(sp.Symbol(target)))
    return rf"\dot{{{base_tex}}}"


def _format_equation_terms_latex(
    state_names: list[str],
    feature_names: list[str],
    coeffs: np.ndarray,
    tol: float = 1e-4,
) -> list[dict[str, Any]]:
    """Convert SINDy coefficient matrix into clean equations and SymPy-formatted LaTeX."""
    sym_map = {fn: sp.Symbol(fn.replace(" ", "*").replace("^", "**")) for fn in feature_names}
    equations: list[dict[str, Any]] = []
    for row_idx, target in enumerate(state_names):
        terms_text: list[str] = []
        expr = sp.Integer(0)
        active = 0
        for col_idx, fname in enumerate(feature_names):
            c = float(coeffs[row_idx, col_idx])
            if abs(c) > tol:
                active += 1
                terms_text.append(f"{c:+.4f} * {fname}")
                try:
                    parsed_term = sp.sympify(fname.replace("^", "**").replace(" ", "*"))
                    expr += sp.Float(round(c, 4)) * parsed_term
                except Exception:
                    expr += sp.Float(round(c, 4)) * sym_map[fname]
        rhs_text = " ".join(terms_text).lstrip("+ ") if terms_text else "0"
        latex_lhs = _latex_symbol_dot(target)
        try:
            latex_rhs = sp.latex(expr)
        except Exception:
            latex_rhs = rhs_text
        equations.append({
            "state": target,
            "equation": f"d({target})/dt = {rhs_text}",
            "latex": f"{latex_lhs} = {latex_rhs}",
            "active_terms": active,
        })
    return equations


def run_sindy_discovery(
    system_id: str,
    parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    t_end: float = 8.0,
    dt: float = 0.01,
    noise_std: float = 0.0,
    library_type: str = "trig_poly",
    threshold: float = 0.05,
    poly_degree: int = 2,
    optimizer_type: str = "stlsq",
    observed_t: list[float] | None = None,
    observed_states: dict[str, list[float]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Sparse Identification of Nonlinear Dynamics (PySINDy) on trajectory data."""
    spec = get_system_spec(system_id)
    if observed_t is not None and observed_states is not None:
        t = np.asarray(observed_t, dtype=float)
        state_names = list(observed_states.keys())
        X_train = np.column_stack([np.asarray(observed_states[k], dtype=float) for k in state_names])
        clean_X = X_train.copy()
        params = parameters or default_parameters(system_id)
        ic = {k: float(X_train[0, i]) for i, k in enumerate(state_names)}
    else:
        data = _generate_training_data(system_id, parameters, initial_conditions, t_end, dt, noise_std, seed=seed)
        t = data["t"]
        state_names = data["state_names"]
        X_train = data["noisy_X"]
        clean_X = data["clean_X"]
        params = data["parameters"]
        ic = data["initial_conditions"]

    # Build PySINDy feature library
    lib_key = library_type.lower().strip()
    if lib_key == "polynomial":
        library = ps.PolynomialLibrary(degree=poly_degree)
    elif lib_key == "fourier":
        library = ps.FourierLibrary(n_frequencies=1)
    elif lib_key == "trig_poly":
        library = ps.PolynomialLibrary(degree=poly_degree) + ps.FourierLibrary(n_frequencies=1)
    else:
        library = ps.PolynomialLibrary(degree=poly_degree) + ps.FourierLibrary(n_frequencies=1)

    if optimizer_type.lower() == "sr3":
        optimizer = ps.SR3(reg_weight_lam=threshold * 0.5, regularizer="L0")
    else:
        optimizer = ps.STLSQ(threshold=threshold, alpha=1e-4)

    diff_method = ps.SmoothedFiniteDifference() if noise_std > 0 else ps.FiniteDifference(order=2)

    model = ps.SINDy(
        optimizer=optimizer,
        feature_library=library,
        differentiation_method=diff_method,
    )
    model.fit(X_train, t=t, feature_names=state_names)

    feature_names = model.get_feature_names()
    coeffs = model.coefficients()
    discovered_eqs = _format_equation_terms_latex(state_names, feature_names, coeffs)

    # Evaluate derivative prediction accuracy on clean data
    x_dot_true = model.differentiation_method(clean_X, t)
    x_dot_pred = model.predict(clean_X)
    deriv_rmse = float(np.sqrt(np.mean((x_dot_true - x_dot_pred) ** 2)))
    ss_res = float(np.sum((x_dot_true - x_dot_pred) ** 2))
    ss_tot = float(np.sum((x_dot_true - np.mean(x_dot_true, axis=0)) ** 2))
    deriv_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    # Forward rollout on training IC
    rollout_train, train_bounded = _safe_rollout_sindy(model, clean_X[0], t)
    train_rollout_rmse = (
        float(np.sqrt(np.mean((rollout_train - clean_X) ** 2)))
        if rollout_train is not None
        else float("inf")
    )

    # Generalization rollout on perturbed unseen IC
    unseen_ic = dict(ic)
    first_coord = spec.coordinates[0].name
    if first_coord in unseen_ic:
        unseen_ic[first_coord] = float(unseen_ic[first_coord]) * 0.75 + 0.2
    unseen_sim = run_simulation(
        system_id=system_id,
        parameters=params,
        initial_conditions=unseen_ic,
        t_end=float(t[-1]),
        dt=float(t[1] - t[0]) if len(t) > 1 else dt,
        integrator="dop853",
    )
    unseen_X = np.column_stack([np.asarray(unseen_sim["states"][k], dtype=float) for k in state_names])
    rollout_unseen, unseen_bounded = _safe_rollout_sindy(model, unseen_X[0], np.asarray(unseen_sim["time"], dtype=float))
    unseen_rollout_rmse = (
        float(np.sqrt(np.mean((rollout_unseen - unseen_X) ** 2)))
        if rollout_unseen is not None
        else float("inf")
    )

    return {
        "method": "PySINDy",
        "system_id": system_id,
        "library_type": lib_key,
        "optimizer": optimizer_type,
        "threshold": threshold,
        "noise_std": noise_std,
        "state_names": state_names,
        "feature_names": feature_names,
        "coefficients": np.round(coeffs, 6).tolist(),
        "discovered_equations": discovered_eqs,
        "ground_truth_equations": _ground_truth_equations(system_id, params),
        "metrics": {
            "derivative_r2": deriv_r2,
            "derivative_rmse": deriv_rmse,
            "train_rollout_rmse": train_rollout_rmse if math.isfinite(train_rollout_rmse) else None,
            "train_rollout_bounded": train_bounded,
            "unseen_ic_rollout_rmse": unseen_rollout_rmse if math.isfinite(unseen_rollout_rmse) else None,
            "unseen_ic_bounded": unseen_bounded,
            "total_active_terms": int(sum(eq["active_terms"] for eq in discovered_eqs)),
        },
        "trajectories": {
            "time": t.tolist(),
            "observed": {k: X_train[:, i].tolist() for i, k in enumerate(state_names)},
            "ground_truth": {k: clean_X[:, i].tolist() for i, k in enumerate(state_names)},
            "discovered_rollout": (
                {k: rollout_train[:, i].tolist() for i, k in enumerate(state_names)}
                if rollout_train is not None
                else None
            ),
            "unseen_time": unseen_sim["time"],
            "unseen_ground_truth": {k: unseen_X[:, i].tolist() for i, k in enumerate(state_names)},
            "unseen_discovered_rollout": (
                {k: rollout_unseen[:, i].tolist() for i, k in enumerate(state_names)}
                if rollout_unseen is not None
                else None
            ),
        },
    }


def estimate_parameters(
    system_id: str,
    target_parameters: list[str] | None = None,
    true_parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    estimate_initial_conditions: bool = False,
    t_end: float = 6.0,
    dt: float = 0.02,
    noise_std: float = 0.01,
    observed_t: list[float] | None = None,
    observed_positions: dict[str, list[float]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate unknown physical parameters (and optional ICs) from noisy observations.

    Uses both SciPy nonlinear least-squares trajectory shooting and PyTorch
    gradient-based differentiable RK4 shooting to cross-verify estimates.
    """
    spec = get_system_spec(system_id)
    known_params = dict(default_parameters(system_id))
    if true_parameters:
        known_params.update({k: float(v) for k, v in true_parameters.items() if k in known_params})

    # Choose default identifiable parameter subsets per system
    if not target_parameters:
        defaults = {
            "projectile": ["g", "c_drag"],
            "spring_mass": ["k"],
            "damped_spring_mass": ["k", "c"],
            "simple_pendulum": ["l", "b"],
            "double_pendulum": ["l1", "l2"],
            "rotating_rigid_body": ["tau", "b_rot"],
            "euler_rigid_body": ["I1", "I2"],
        }
        target_parameters = defaults.get(system_id, [spec.parameters[0].name])

    identifiability_note = (
        "Mass m cancels in unforced conservative equations (e.g. x'' + (k/m)x = 0 or theta'' + (g/l)sin(theta) = 0); "
        "keep m fixed or apply known forcing F0 != 0 when identifying stiffness/damping uniquely."
    )

    if observed_t is not None and observed_positions is not None:
        t_obs = np.asarray(observed_t, dtype=float)
        obs_keys = list(observed_positions.keys())
        Y_obs = np.column_stack([np.asarray(observed_positions[k], dtype=float) for k in obs_keys])
        Y_clean = Y_obs.copy()
        ic_ref = dict(default_initial_conditions(system_id))
        if initial_conditions:
            ic_ref.update({k: float(v) for k, v in initial_conditions.items() if k in ic_ref})
        for c in spec.coordinates:
            if c.name in observed_positions:
                ic_ref[c.name] = float(observed_positions[c.name][0])
    else:
        sim = run_simulation(
            system_id=system_id,
            parameters=known_params,
            initial_conditions=initial_conditions,
            t_end=t_end,
            dt=dt,
            integrator="dop853",
        )
        t_obs = np.asarray(sim["time"], dtype=float)
        obs_keys = [c.name for c in spec.coordinates]
        Y_clean = np.column_stack([np.asarray(sim["states"][k], dtype=float) for k in obs_keys])
        rng = np.random.default_rng(seed)
        scales = np.maximum(np.std(Y_clean, axis=0), 1e-2)
        Y_obs = Y_clean + rng.normal(0.0, noise_std * scales, size=Y_clean.shape)
        ic_ref = sim["initial_conditions"]

    # Parameter bounds & intelligent warm-start (avoids cycle-skipping local minima in oscillatory systems)
    param_specs = {p.name: p for p in spec.parameters}
    lb: list[float] = []
    ub: list[float] = []
    for pname in target_parameters:
        pspec = param_specs[pname]
        lb.append(max(pspec.min_val, 1e-4 if pspec.min_val > 0 else -100.0))
        ub.append(pspec.max_val)

    # Compute spectral / regression warm-start from observed trajectory (never uses truth!)
    dt_obs = float(np.median(np.diff(t_obs))) if len(t_obs) > 1 else dt
    warm_guess: dict[str, float] = {}
    if len(t_obs) >= 12:
        win_w = min(15, len(t_obs) if len(t_obs) % 2 == 1 else len(t_obs) - 1)
        win_w = max(5, win_w)
        q0_obs = Y_obs[:, 0]
        q0_s = savgol_filter(q0_obs, win_w, min(3, win_w - 2))
        v0_s = savgol_filter(q0_obs, win_w, min(3, win_w - 2), deriv=1, delta=dt_obs)
        a0_s = savgol_filter(q0_obs, win_w, min(3, win_w - 2), deriv=2, delta=dt_obs)
        sl_w = slice(2, max(3, len(t_obs) - 2))

        if system_id in ("spring_mass", "damped_spring_mass"):
            # Fit a = -(k/m)*x - (c/m)*v directly via least squares on smoothed derivatives
            A_w = np.column_stack([-q0_s[sl_w], -v0_s[sl_w]])
            sol_w, _, _, _ = np.linalg.lstsq(A_w, a0_s[sl_w], rcond=None)
            m_fixed = known_params["m"]
            if "k" in target_parameters:
                warm_guess["k"] = float(np.clip(sol_w[0] * m_fixed, lb[target_parameters.index("k")], ub[target_parameters.index("k")]))
            if "c" in target_parameters:
                warm_guess["c"] = float(np.clip(max(0.0, sol_w[1] * m_fixed), lb[target_parameters.index("c")], ub[target_parameters.index("c")]))
        elif system_id == "simple_pendulum":
            sin_q = np.sin(q0_s[sl_w])
            A_w = np.column_stack([-sin_q, -v0_s[sl_w]])
            sol_w, _, _, _ = np.linalg.lstsq(A_w, a0_s[sl_w], rcond=None)
            g_fixed = known_params["g"]
            m_fixed = known_params["m"]
            if "l" in target_parameters and sol_w[0] > 1e-2:
                l_est = g_fixed / float(sol_w[0])
                warm_guess["l"] = float(np.clip(l_est, lb[target_parameters.index("l")], ub[target_parameters.index("l")]))
            if "b" in target_parameters:
                l_val = warm_guess.get("l", known_params["l"])
                warm_guess["b"] = float(np.clip(max(0.0, sol_w[1] * m_fixed * l_val * l_val), lb[target_parameters.index("b")], ub[target_parameters.index("b")]))
        elif system_id == "projectile" and Y_obs.shape[1] >= 2:
            y_s = savgol_filter(Y_obs[:, 1], win_w, min(3, win_w - 2))
            vy_s = savgol_filter(Y_obs[:, 1], win_w, min(3, win_w - 2), deriv=1, delta=dt_obs)
            ay_s = savgol_filter(Y_obs[:, 1], win_w, min(3, win_w - 2), deriv=2, delta=dt_obs)
            A_w = np.column_stack([-np.ones_like(vy_s[sl_w]), -vy_s[sl_w]])
            sol_w, _, _, _ = np.linalg.lstsq(A_w, ay_s[sl_w], rcond=None)
            if "g" in target_parameters:
                warm_guess["g"] = float(np.clip(sol_w[0], lb[target_parameters.index("g")], ub[target_parameters.index("g")]))
            if "c_drag" in target_parameters:
                warm_guess["c_drag"] = float(np.clip(max(0.0, sol_w[1] * known_params["m"]), lb[target_parameters.index("c_drag")], ub[target_parameters.index("c_drag")]))
        elif system_id == "rotating_rigid_body":
            A_w = np.column_stack([np.ones_like(v0_s[sl_w]), -v0_s[sl_w]])
            sol_w, _, _, _ = np.linalg.lstsq(A_w, a0_s[sl_w], rcond=None)
            I_val = known_params["I"]
            if "tau" in target_parameters:
                warm_guess["tau"] = float(np.clip(sol_w[0] * I_val, lb[target_parameters.index("tau")], ub[target_parameters.index("tau")]))
            if "b_rot" in target_parameters:
                warm_guess["b_rot"] = float(np.clip(max(0.0, sol_w[1] * I_val), lb[target_parameters.index("b_rot")], ub[target_parameters.index("b_rot")]))

    p_init: list[float] = []
    for idx, pname in enumerate(target_parameters):
        pspec = param_specs[pname]
        if pname in warm_guess:
            guess = warm_guess[pname]
        else:
            guess = 0.5 * (pspec.min_val + min(pspec.max_val, pspec.default * 1.8 + 1.0))
        p_init.append(float(np.clip(guess, lb[idx] + 1e-4, ub[idx] - 1e-4)))

    ic_keys_to_opt: list[str] = []
    if estimate_initial_conditions:
        for c in spec.coordinates:
            ic_keys_to_opt.extend([c.name, c.vel_name])
            p_init.extend([ic_ref[c.name] * 0.9, ic_ref[c.vel_name] * 0.9])
            lb.extend([-50.0, -100.0])
            ub.extend([50.0, 100.0])

    # 1. SciPy Nonlinear Least-Squares Shooting
    def residuals(vec: np.ndarray) -> np.ndarray:
        trial_params = dict(known_params)
        for idx, pname in enumerate(target_parameters):
            trial_params[pname] = float(vec[idx])
        trial_ic = dict(ic_ref)
        offset = len(target_parameters)
        for j, kname in enumerate(ic_keys_to_opt):
            trial_ic[kname] = float(vec[offset + j])

        try:
            sim_trial = run_simulation(
                system_id=system_id,
                parameters=trial_params,
                initial_conditions=trial_ic,
                t_end=float(t_obs[-1]),
                dt=float(t_obs[1] - t_obs[0]) if len(t_obs) > 1 else dt,
                integrator="rk45",
            )
            # Interpolate onto t_obs if slight grid difference
            t_sim = np.asarray(sim_trial["time"], dtype=float)
            preds = []
            for k in obs_keys:
                preds.append(np.interp(t_obs, t_sim, np.asarray(sim_trial["states"][k], dtype=float)))
            Y_pred = np.column_stack(preds)
            return (Y_pred - Y_obs).ravel()
        except Exception:
            return np.full(Y_obs.size, 1e3, dtype=float)

    opt = least_squares(residuals, x0=np.array(p_init, dtype=float), bounds=(lb, ub), max_nfev=120)
    est_params = dict(known_params)
    for idx, pname in enumerate(target_parameters):
        est_params[pname] = float(opt.x[idx])
    est_ic = dict(ic_ref)
    for j, kname in enumerate(ic_keys_to_opt):
        est_ic[kname] = float(opt.x[len(target_parameters) + j])

    # 2. PyTorch gradient-based cross-verification on differentiable systems
    torch_estimates: dict[str, float] = {}
    if system_id in ("spring_mass", "damped_spring_mass", "simple_pendulum", "projectile", "rotating_rigid_body"):
        torch_estimates = _torch_parameter_refine(
            system_id=system_id,
            t_obs=t_obs,
            Y_obs=Y_obs,
            obs_keys=obs_keys,
            target_parameters=target_parameters,
            base_params=known_params,
            init_guess={p: float(p_init[i]) for i, p in enumerate(target_parameters)},
            ic_ref=est_ic,
        )

    # Final fit trajectory
    fit_sim = run_simulation(
        system_id=system_id,
        parameters=est_params,
        initial_conditions=est_ic,
        t_end=float(t_obs[-1]),
        dt=float(t_obs[1] - t_obs[0]) if len(t_obs) > 1 else dt,
        integrator="dop853",
    )
    t_fit = np.asarray(fit_sim["time"], dtype=float)
    Y_fit = np.column_stack([
        np.interp(t_obs, t_fit, np.asarray(fit_sim["states"][k], dtype=float))
        for k in obs_keys
    ])
    fit_rmse = float(np.sqrt(np.mean((Y_fit - Y_obs) ** 2)))
    clean_rmse = float(np.sqrt(np.mean((Y_fit - Y_clean) ** 2)))

    param_comparison: list[dict[str, Any]] = []
    for pname in target_parameters:
        true_val = known_params[pname]
        est_val = est_params[pname]
        abs_err = abs(est_val - true_val)
        has_nonzero_ref = abs(true_val) > 1e-6
        rel_err_pct = (abs_err / abs(true_val)) * 100.0 if has_nonzero_ref else 0.0
        param_comparison.append({
            "parameter": pname,
            "true_value": true_val,
            "estimated_scipy": est_val,
            "estimated_pytorch": torch_estimates.get(pname),
            "abs_error": abs_err,
            "rel_error_pct": rel_err_pct,
            "rel_error_defined": has_nonzero_ref,
        })

    ic_comparison: list[dict[str, Any]] = []
    for kname in ic_keys_to_opt:
        true_val = ic_ref[kname]
        est_val = est_ic[kname]
        ic_comparison.append({
            "initial_condition": kname,
            "true_value": true_val,
            "estimated_value": est_val,
            "abs_error": abs(est_val - true_val),
        })

    return {
        "system_id": system_id,
        "noise_std": noise_std,
        "identifiability_note": identifiability_note,
        "parameter_estimates": param_comparison,
        "initial_condition_estimates": ic_comparison,
        "metrics": {
            "observation_fit_rmse": fit_rmse,
            "noise_free_trajectory_rmse": clean_rmse,
            "optimizer_nfev": int(opt.nfev),
            "optimizer_success": bool(opt.success),
        },
        "trajectories": {
            "time": t_obs.tolist(),
            "observed": {k: Y_obs[:, i].tolist() for i, k in enumerate(obs_keys)},
            "fitted": {k: Y_fit[:, i].tolist() for i, k in enumerate(obs_keys)},
            "ground_truth": {k: Y_clean[:, i].tolist() for i, k in enumerate(obs_keys)},
        },
    }


def _torch_parameter_refine(
    system_id: str,
    t_obs: np.ndarray,
    Y_obs: np.ndarray,
    obs_keys: list[str],
    target_parameters: list[str],
    base_params: dict[str, float],
    init_guess: dict[str, float],
    ic_ref: dict[str, float],
    epochs: int = 120,
) -> dict[str, float]:
    """Differentiable PyTorch RK4 trajectory shooting for parameter estimation."""
    torch.manual_seed(0)
    # Subsample up to 45 points for fast differentiable RK4 shooting
    stride = max(1, len(t_obs) // 45)
    t_sub = torch.tensor(t_obs[::stride], dtype=torch.float64)
    y_target = torch.tensor(Y_obs[::stride], dtype=torch.float64)

    learnable = {
        k: torch.nn.Parameter(torch.tensor(float(v), dtype=torch.float64))
        for k, v in init_guess.items()
    }
    opt = torch.optim.Adam(list(learnable.values()), lr=0.12)
    epochs = min(epochs, 45)

    def get_p(name: str) -> torch.Tensor:
        if name in learnable:
            if name in ("c", "c_drag", "b", "b_rot"):
                return torch.clamp(learnable[name], min=0.0)
            return torch.clamp(learnable[name], min=1e-3)
        return torch.tensor(base_params[name], dtype=torch.float64)

    for _ in range(epochs):
        opt.zero_grad()
        if system_id == "projectile":
            state = torch.stack([
                torch.tensor(ic_ref["x"], dtype=torch.float64),
                torch.tensor(ic_ref["y"], dtype=torch.float64),
                torch.tensor(ic_ref["vx"], dtype=torch.float64),
                torch.tensor(ic_ref["vy"], dtype=torch.float64),
            ])
            m, g, cd = get_p("m"), get_p("g"), get_p("c_drag")
            preds = [state[:2]]
            for i in range(len(t_sub) - 1):
                dt_i = t_sub[i + 1] - t_sub[i]
                def f(s):
                    return torch.stack([s[2], s[3], -(cd / m) * s[2], -g - (cd / m) * s[3]])
                k1 = f(state)
                k2 = f(state + 0.5 * dt_i * k1)
                k3 = f(state + 0.5 * dt_i * k2)
                k4 = f(state + dt_i * k3)
                state = state + (dt_i / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                preds.append(state[:2])
        elif system_id in ("spring_mass", "damped_spring_mass"):
            state = torch.stack([
                torch.tensor(ic_ref["x"], dtype=torch.float64),
                torch.tensor(ic_ref["vx"], dtype=torch.float64),
            ])
            m, k = get_p("m"), get_p("k")
            c = get_p("c") if system_id == "damped_spring_mass" else torch.tensor(0.0, dtype=torch.float64)
            F0 = get_p("F0") if system_id == "damped_spring_mass" else torch.tensor(0.0, dtype=torch.float64)
            wd = get_p("omega_d") if system_id == "damped_spring_mass" else torch.tensor(1.0, dtype=torch.float64)
            preds = [state[:1]]
            for i in range(len(t_sub) - 1):
                ti = t_sub[i]
                dt_i = t_sub[i + 1] - t_sub[i]
                def f(t_val, s):
                    return torch.stack([s[1], (-k * s[0] - c * s[1] + F0 * torch.cos(wd * t_val)) / m])
                k1 = f(ti, state)
                k2 = f(ti + 0.5 * dt_i, state + 0.5 * dt_i * k1)
                k3 = f(ti + 0.5 * dt_i, state + 0.5 * dt_i * k2)
                k4 = f(ti + dt_i, state + dt_i * k3)
                state = state + (dt_i / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                preds.append(state[:1])
        elif system_id == "simple_pendulum":
            state = torch.stack([
                torch.tensor(ic_ref["theta"], dtype=torch.float64),
                torch.tensor(ic_ref["omega"], dtype=torch.float64),
            ])
            m, l, g, b = get_p("m"), get_p("l"), get_p("g"), get_p("b")
            preds = [state[:1]]
            for i in range(len(t_sub) - 1):
                dt_i = t_sub[i + 1] - t_sub[i]
                def f(s):
                    return torch.stack([s[1], -(g / l) * torch.sin(s[0]) - (b / (m * l * l)) * s[1]])
                k1 = f(state)
                k2 = f(state + 0.5 * dt_i * k1)
                k3 = f(state + 0.5 * dt_i * k2)
                k4 = f(state + dt_i * k3)
                state = state + (dt_i / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                preds.append(state[:1])
        else:  # rotating_rigid_body
            state = torch.stack([
                torch.tensor(ic_ref["theta"], dtype=torch.float64),
                torch.tensor(ic_ref["omega"], dtype=torch.float64),
            ])
            I_val, tau, b_rot = get_p("I"), get_p("tau"), get_p("b_rot")
            preds = [state[:1]]
            for i in range(len(t_sub) - 1):
                dt_i = t_sub[i + 1] - t_sub[i]
                def f(s):
                    return torch.stack([s[1], (tau - b_rot * s[1]) / I_val])
                k1 = f(state)
                k2 = f(state + 0.5 * dt_i * k1)
                k3 = f(state + 0.5 * dt_i * k2)
                k4 = f(state + dt_i * k3)
                state = state + (dt_i / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                preds.append(state[:1])

        pred_tensor = torch.stack(preds)
        loss = torch.mean((pred_tensor - y_target) ** 2)
        loss.backward()
        opt.step()

    return {k: float(get_p(k).detach().item()) for k in target_parameters}


def run_pcamd_discovery(
    system_id: str,
    parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    t_end: float = 8.0,
    dt: float = 0.01,
    noise_std: float = 0.02,
    observed_t: list[float] | None = None,
    observed_positions: dict[str, list[float]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Experimental Physics-Constrained Adaptive Mechanics Discovery (PCAMD) pipeline.

    Pipeline stages:
      1. Receive observed position/motion data.
      2. Estimate state variables (q, q_dot, q_ddot) via noise-adaptive Savitzky-Golay smoothing.
      3. Construct mechanics-aware candidate libraries (coordinate parity & trig/polynomial terms).
      4. Sweep sparse regression thresholds to generate candidate ODEs.
      5. Evaluate physical constraints (stability/restoring sign, parity, rollout boundedness).
      6. Rank candidates via composite Accuracy + Physical Consistency + Parsimony score.
      7. Compare top PCAMD equation against baseline SINDy on unseen initial conditions.
    """
    spec = get_system_spec(system_id)
    if spec.supports_3d_euler or spec.dof > 2:
        raise ValueError("PCAMD v1.0 currently targets 1-DoF and 2-DoF second-order coordinate systems.")

    # Stage 1: Receive observations
    if observed_t is not None and observed_positions is not None:
        t = np.asarray(observed_t, dtype=float)
        coord_names = list(observed_positions.keys())
        Q_obs = np.column_stack([np.asarray(observed_positions[k], dtype=float) for k in coord_names])
        params = parameters or default_parameters(system_id)
        ic_base = default_initial_conditions(system_id)
        clean_sim = None
    else:
        clean_sim = run_simulation(
            system_id=system_id,
            parameters=parameters,
            initial_conditions=initial_conditions,
            t_end=t_end,
            dt=dt,
            integrator="dop853",
        )
        t = np.asarray(clean_sim["time"], dtype=float)
        coord_names = [c.name for c in spec.coordinates]
        Q_clean = np.column_stack([np.asarray(clean_sim["states"][k], dtype=float) for k in coord_names])
        rng = np.random.default_rng(seed)
        scales = np.maximum(np.std(Q_clean, axis=0), 1e-2)
        Q_obs = Q_clean + rng.normal(0.0, noise_std * scales, size=Q_clean.shape)
        params = clean_sim["parameters"]
        ic_base = clean_sim["initial_conditions"]

    dt_eff = float(np.median(np.diff(t)))
    n_pts = len(t)

    # Stage 2: Noise-adaptive Savitzky-Golay state estimation (q, q_dot, q_ddot)
    # Estimate noise floor via second-difference median absolute deviation
    d2 = np.diff(Q_obs, n=2, axis=0)
    est_sigma = float(np.median(np.abs(d2)) / (0.6745 * math.sqrt(6.0)))
    rel_noise = est_sigma / max(float(np.std(Q_obs)), 1e-6)
    win_pts = int(round(max(7, min(n_pts // 5, 11 + rel_noise * 600))))
    if win_pts % 2 == 0:
        win_pts += 1
    win_pts = min(win_pts, n_pts if n_pts % 2 == 1 else n_pts - 1)
    poly_order = min(4, win_pts - 2)

    Q_smooth = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=0, axis=0)
    Q_dot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=1, delta=dt_eff, axis=0)
    Q_ddot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=2, delta=dt_eff, axis=0)

    # Exclude edge boundary transient (first/last 5%) from regression
    trim = max(2, int(0.05 * n_pts))
    sl = slice(trim, n_pts - trim)

    # Stage 3: Mechanics-aware candidate libraries (non-redundant libraries prevent collinearity)
    is_angular = any("theta" in c for c in coord_names)

    def build_library(kind: str) -> tuple[list[str], np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        f_names: list[str] = ["1"]
        f_cols: list[np.ndarray] = [np.ones(n_pts)]
        for i, c in enumerate(coord_names):
            vname = spec.coordinates[i].vel_name if i < len(spec.coordinates) else f"{c}_dot"
            q_i = Q_smooth[:, i]
            v_i = Q_dot[:, i]
            if kind == "trig" and is_angular:
                f_names.extend([f"sin({c})", f"cos({c})", vname, f"{vname}^2", f"sin({c})*cos({c})"])
                f_cols.extend([np.sin(q_i), np.cos(q_i), v_i, v_i**2, np.sin(q_i) * np.cos(q_i)])
            else:
                f_names.extend([c, vname, f"{c}^2", f"{vname}^2", f"{c}*{vname}", f"{c}^3"])
                f_cols.extend([q_i, v_i, q_i**2, v_i**2, q_i * v_i, q_i**3])
        if len(coord_names) == 2 and is_angular:
            th1, th2 = Q_smooth[:, 0], Q_smooth[:, 1]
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
                else:
                    vals.extend([qi, vi, qi * qi, vi * vi, qi * vi, qi**3])
            if len(coord_names) == 2 and is_angular:
                d = float(q_vec[0] - q_vec[1])
                vals.extend([math.sin(d), math.cos(d), float(v_vec[0] ** 2) * math.sin(d), float(v_vec[1] ** 2) * math.sin(d)])
            return np.array(vals, dtype=float)

        return f_names, np.column_stack(f_cols), eval_row

    library_kinds = ["trig", "poly"] if is_angular else ["poly"]

    # Stage 4 & 5: Adaptive sparsity sweep + backward pruning + physical constraint evaluation
    thresholds = [0.01, 0.03, 0.08, 0.2, 0.5]
    candidates: list[dict[str, Any]] = []
    seen_signatures: set[tuple[str, tuple[bool, ...]]] = set()
    dof = len(coord_names)
    y0_train = np.concatenate([Q_smooth[0], Q_dot[0]])

    def rk4_rollout(rhs_fn: Callable[[float, np.ndarray], np.ndarray], y0_vec: np.ndarray, t_vec: np.ndarray) -> tuple[np.ndarray | None, bool]:
        traj = np.zeros((len(t_vec), len(y0_vec)), dtype=float)
        traj[0] = y0_vec
        y_curr = y0_vec.copy()
        for k in range(len(t_vec) - 1):
            tk = float(t_vec[k])
            h = float(t_vec[k + 1] - t_vec[k])
            k1 = rhs_fn(tk, y_curr)
            k2 = rhs_fn(tk + 0.5 * h, y_curr + 0.5 * h * k1)
            k3 = rhs_fn(tk + 0.5 * h, y_curr + 0.5 * h * k2)
            k4 = rhs_fn(tk + h, y_curr + h * k3)
            y_curr = y_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(y_curr)) or np.max(np.abs(y_curr)) > 1e3:
                return None, False
            traj[k + 1] = y_curr
        return traj, True

    for lib_kind in library_kinds:
        feature_names, Theta, eval_library_row = build_library(lib_kind)
        Theta_fit = Theta[sl]
        Target_fit = Q_ddot[sl]
        col_norms = np.maximum(np.linalg.norm(Theta_fit, axis=0), 1e-8)

        for lam in thresholds:
            # Column-normalized STLSQ
            Theta_norm = Theta_fit / col_norms
            W_norm = np.linalg.lstsq(Theta_norm, Target_fit, rcond=None)[0]
            W = W_norm / col_norms[:, None]

            for _ in range(10):
                small = np.abs(W) < lam
                W[small] = 0.0
                for col in range(Target_fit.shape[1]):
                    big = ~small[:, col]
                    if np.any(big):
                        A_sub = Theta_fit[:, big]
                        gram = A_sub.T @ A_sub + 1e-6 * np.eye(A_sub.shape[1])
                        W[big, col] = np.linalg.solve(gram, A_sub.T @ Target_fit[:, col])

            # Backward stepwise pruning: drop terms whose removal barely raises residual (< 1.5% relative MSE increase)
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
                        r_idx, trial_idx, w_sub = best_drop
                        W[:, col] = 0.0
                        W[trial_idx, col] = w_sub
                        improved = True

            sig = (lib_kind, tuple((np.abs(W) > 1e-6).ravel().tolist()))
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

            pred_acc = Theta_fit @ W
            deriv_rmse = float(np.sqrt(np.mean((Target_fit - pred_acc) ** 2)))
            active_terms = int(np.sum(np.abs(W) > 1e-6))

            def cand_rhs(_t: float, y: np.ndarray, W_mat: np.ndarray = W, eval_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] = eval_library_row) -> np.ndarray:
                feats = eval_fn(y[:dof], y[dof:])
                acc = feats @ W_mat
                return np.concatenate([y[dof:], np.clip(acc, -1e5, 1e5)])

            traj_tr, bounded_train = rk4_rollout(cand_rhs, y0_train, t)
            train_rollout_rmse = (
                float(np.sqrt(np.mean((traj_tr[:, :dof] - Q_smooth) ** 2)))
                if bounded_train and traj_tr is not None
                else 1e3
            )

            # Physical Constraints Evaluation
            constraint_details: list[dict[str, Any]] = []
            phys_score = 0.0
            max_points = 0.0

            max_points += 1.0
            has_terms = active_terms > 0 or system_id == "rotating_rigid_body"
            if has_terms:
                phys_score += 1.0
            constraint_details.append({"constraint": "Non-trivial sparse dynamics", "satisfied": has_terms})

            max_points += 1.0
            anti_damping = False
            for i, c in enumerate(coord_names):
                vname = spec.coordinates[i].vel_name if i < len(spec.coordinates) else f"{c}_dot"
                if vname in feature_names:
                    v_idx = feature_names.index(vname)
                    if W[v_idx, i] > 0.05:
                        anti_damping = True
            if not anti_damping:
                phys_score += 1.0
            constraint_details.append({"constraint": "Dissipativity / non-positive velocity feedback", "satisfied": not anti_damping})

            if system_id in ("spring_mass", "damped_spring_mass", "simple_pendulum"):
                max_points += 1.0
                q_name = coord_names[0]
                restoring_ok = True
                for fname in (q_name, f"sin({q_name})"):
                    if fname in feature_names:
                        fidx = feature_names.index(fname)
                        if W[fidx, 0] > 0.05:
                            restoring_ok = False
                if restoring_ok:
                    phys_score += 1.0
                constraint_details.append({"constraint": "Negative restoring stiffness / gravity sign", "satisfied": restoring_ok})

            max_points += 1.0
            if bounded_train:
                phys_score += 1.0
            constraint_details.append({"constraint": "Forward numerical rollout boundedness", "satisfied": bounded_train})

            physical_consistency_score = phys_score / max(max_points, 1.0)

            norm_rmse = min(train_rollout_rmse, 50.0) / max(float(np.std(Q_smooth)), 1e-3)
            composite_score = (
                norm_rmse
                + 0.35 * (deriv_rmse / max(float(np.std(Q_ddot)), 1e-3))
                + 0.08 * active_terms
                + 2.5 * (1.0 - physical_consistency_score)
            )

            eq_strs: list[dict[str, str]] = []
            for col in range(dof):
                terms = []
                for r_idx, fname in enumerate(feature_names):
                    val = float(W[r_idx, col])
                    if abs(val) > 1e-5:
                        terms.append(f"{val:+.4f} * {fname}")
                rhs_s = " ".join(terms).lstrip("+ ") if terms else "0"
                acc_sym = spec.coordinates[col].acc_name if col < len(spec.coordinates) else f"{coord_names[col]}_ddot"
                eq_strs.append({
                    "coordinate": coord_names[col],
                    "equation": f"{acc_sym} = {rhs_s}",
                    "latex": rf"\ddot{{{spec.coordinates[col].symbol_latex}}} = {rhs_s.replace('*', r'\cdot ')}",
                })

            candidates.append({
                "library": lib_kind,
                "threshold": lam,
                "active_terms": active_terms,
                "derivative_rmse": deriv_rmse,
                "train_rollout_rmse": train_rollout_rmse if bounded_train else None,
                "bounded": bounded_train,
                "physical_consistency_score": round(physical_consistency_score, 4),
                "composite_rank_score": round(composite_score, 5),
                "equations": eq_strs,
                "constraints": constraint_details,
                "_W": W,
                "_eval_fn": eval_library_row,
            })

    candidates.sort(key=lambda item: item["composite_rank_score"])
    best = candidates[0]
    best_W = best["_W"]
    best_eval_fn = best["_eval_fn"]

    # Stage 7: Unseen initial conditions generalization test + SINDy baseline comparison
    unseen_ic = dict(ic_base)
    c0 = spec.coordinates[0]
    unseen_ic[c0.name] = float(unseen_ic.get(c0.name, 0.5)) * 0.7 + 0.25
    unseen_sim = run_simulation(
        system_id=system_id,
        parameters=params,
        initial_conditions=unseen_ic,
        t_end=float(t[-1]),
        dt=dt_eff,
        integrator="dop853",
    )
    t_unseen = np.asarray(unseen_sim["time"], dtype=float)
    Q_unseen_true = np.column_stack([np.asarray(unseen_sim["states"][k], dtype=float) for k in coord_names])
    y0_unseen = np.concatenate([
        [unseen_ic[c.name] for c in spec.coordinates[:len(coord_names)]],
        [unseen_ic[c.vel_name] for c in spec.coordinates[:len(coord_names)]],
    ])

    def best_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        feats = best_eval_fn(y[:dof], y[dof:])
        acc = feats @ best_W
        return np.concatenate([y[dof:], np.clip(acc, -1e5, 1e5)])

    traj_unseen, unseen_ok = rk4_rollout(best_rhs, y0_unseen, t_unseen)
    pcamd_unseen_rmse = (
        float(np.sqrt(np.mean((traj_unseen[:, :dof] - Q_unseen_true) ** 2)))
        if unseen_ok and traj_unseen is not None
        else None
    )

    sindy_baseline = run_sindy_discovery(
        system_id=system_id,
        parameters=params,
        initial_conditions=ic_base,
        t_end=float(t[-1]),
        dt=dt_eff,
        noise_std=noise_std,
        seed=seed,
    )

    ranked_public = [{k: v for k, v in cand.items() if not k.startswith("_")} for cand in candidates]

    return {
        "method": "PCAMD (Experimental Physics-Constrained Adaptive Mechanics Discovery)",
        "research_disclaimer": (
            "PCAMD is an experimental multi-criteria discovery pipeline combining smoothed state estimation, "
            "mechanics-aware candidate libraries, physical sign/boundedness checks, and parsimony ranking. "
            "Empirical metrics are compared directly against standard PySINDy without unverified novelty claims."
        ),
        "system_id": system_id,
        "noise_std": noise_std,
        "state_estimation": {
            "savgol_window_pts": win_pts,
            "savgol_polyorder": poly_order,
            "estimated_noise_sigma": est_sigma,
        },
        "best_candidate": ranked_public[0],
        "ranked_candidates": ranked_public,
        "ground_truth_equations": _ground_truth_equations(system_id, params),
        "generalization_unseen_ic": {
            "unseen_initial_conditions": unseen_ic,
            "pcamd_unseen_rollout_rmse": pcamd_unseen_rmse,
            "pcamd_unseen_bounded": unseen_ok,
            "baseline_sindy_unseen_rollout_rmse": sindy_baseline["metrics"]["unseen_ic_rollout_rmse"],
            "time": t_unseen.tolist(),
            "ground_truth": {k: Q_unseen_true[:, i].tolist() for i, k in enumerate(coord_names)},
            "pcamd_rollout": (
                {k: traj_unseen[:, i].tolist() for i, k in enumerate(coord_names)}
                if unseen_ok and traj_unseen is not None
                else None
            ),
        },
    }
