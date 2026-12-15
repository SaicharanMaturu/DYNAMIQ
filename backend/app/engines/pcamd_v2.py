"""PCAMD 2.0: Physics-Constrained Adaptive Mechanics Discovery (Scientific Improvement Module).

Completely separated from DYNAMIQ v1.0 (`app.engines.discovery.run_pcamd_discovery`) so v1.0
behavior and baseline results remain untouched.

Key Scientific Improvements over v1.0:
  1. Mathematically consistent column-normalized sparse regression:
     - Thresholding and ridge stabilization occur strictly in unit-norm feature/target space.
     - Zero / near-zero columns are safely masked before division.
     - Unbiased physical-unit refit occurs strictly after discrete support convergence.
     - Normalized Orthogonal Matching Pursuit (OMP) is combined with normalized STLSQ
       to mitigate single-orbit energy-manifold collinearities (e.g., x vs x^3 + x*vx^2).
  2. Zero `system_id` leakage:
     - `discover_equations_pcamd_v2` accepts no `system_id`, no physical parameter ground
       truth, and imports no analytical equation oracle.
     - Clean separation between experimental setup metadata (`coord_units`),
       observation-inferred physical priors, and external ground-truth evaluation.
  3. Observation-conditional, representation-agnostic physical constraint checks:
     - Dimensional & transcendental-argument validity (`sin`/`cos` only on dimensionless angles).
     - Equilibrium acceleration check (evaluated only when oscillatory equilibrium is inferred).
     - Stability & envelope-scaled forward boundedness.
     - Model-Jacobian restoring force and damping sign checks (evaluated only when inferred).
     - Energy-behavior consistency (distinguishing conservative vs dissipative regimes; never
       assuming energy conservation on damped or forced trajectories).
  4. Physical-time adaptive Savitzky-Golay smoothing calibrated via spectral dominant period
     so coarse time steps (e.g. dt = 0.05 s) preserve dynamic curvature.
  5. Causal train/validation temporal splitting before smoothing for out-of-sample model selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

_ANGULAR_UNITS = {"rad", "radian", "radians", "1", "dimensionless"}
_NORM_THRESHOLDS = (0.005, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.32, 0.45)


@dataclass(frozen=True)
class PCAMDV2Config:
    """Configuration and ablation switches for PCAMD 2.0."""

    poly_degree: int = 3
    val_split_ratio: float = 0.30
    ridge_alpha: float = 1e-6
    backward_prune_tol: float = 1.012
    omp_max_terms: int = 6
    norm_thresholds: tuple[float, ...] = _NORM_THRESHOLDS
    rank_weight_val: float = 1.0
    rank_weight_deriv: float = 0.25
    rank_weight_complexity: float = 0.05
    rank_weight_physics: float = 2.5
    refit_full_on_winner: bool = True
    # Ablation switches (all True in full PCAMD 2.0)
    enable_column_normalization: bool = True
    enable_physical_time_smoothing: bool = True
    enable_unit_gating: bool = True
    enable_physical_constraints: bool = True
    enable_validation_ranking: bool = True
    enable_backward_pruning: bool = True
    enable_omp_candidates: bool = True


@dataclass(frozen=True)
class LibraryTerm:
    """Single candidate basis function with evaluation closure and dimensional metadata."""

    name: str
    expr: sp.Expr
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    dim: tuple[int, int, int]  # (Mass M, Length L, Time T)
    is_transcendental: bool = False
    is_transcendental_valid: bool = True
    scalar_fn: Callable[[np.ndarray, int], float] | None = None


def _is_angular_unit(unit: str) -> bool:
    return unit.strip().lower() in _ANGULAR_UNITS


def _coord_dim(unit: str) -> tuple[int, int, int]:
    """Map setup coordinate unit to (M, L, T) dimension tuple."""
    if _is_angular_unit(unit):
        return (0, 0, 0)
    return (0, 1, 0)


def _format_dim(dim: tuple[int, int, int]) -> str:
    labels = ("M", "L", "T")
    parts = [f"{lbl}^{p}" if p != 1 else lbl for lbl, p in zip(labels, dim) if p != 0]
    return " ".join(parts) if parts else "1"


def build_candidate_library_v2(
    coord_names: list[str],
    vel_names: list[str],
    coord_units: list[str],
    poly_degree: int = 3,
    enable_unit_gating: bool = True,
) -> list[LibraryTerm]:
    """Construct mechanics-aware basis library using only coordinate setup metadata."""
    d = len(coord_names)
    q_syms = [sp.Symbol(q) for q in coord_names]
    v_syms = [sp.Symbol(v) for v in vel_names]
    q_dims = [_coord_dim(u) for u in coord_units]
    v_dims = [(dim[0], dim[1], dim[2] - 1) for dim in q_dims]

    terms: list[LibraryTerm] = []
    seen_names: set[str] = set()

    def _add(term: LibraryTerm) -> None:
        if term.name not in seen_names:
            seen_names.add(term.name)
            terms.append(term)

    # Bias term: shape matches N samples
    _add(
        LibraryTerm(
            name="1",
            expr=sp.Integer(1),
            fn=lambda Q, V: np.ones(Q.shape[0], dtype=float),
            dim=(0, 0, 0),
            scalar_fn=lambda y, dof: 1.0,
        )
    )

    if d == 1:
        qn, vn = coord_names[0], vel_names[0]
        qs, vs = q_syms[0], v_syms[0]
        dq, dv = q_dims[0], v_dims[0]

        def _pow_term(pq: int, pv: int) -> LibraryTerm:
            parts: list[str] = []
            if pq == 1:
                parts.append(qn)
            elif pq > 1:
                parts.append(f"{qn}^{pq}")
            if pv == 1:
                parts.append(vn)
            elif pv > 1:
                parts.append(f"{vn}^{pv}")
            name = "*".join(parts)
            dim = (
                pq * dq[0] + pv * dv[0],
                pq * dq[1] + pv * dv[1],
                pq * dq[2] + pv * dv[2],
            )
            return LibraryTerm(
                name=name,
                expr=(qs**pq) * (vs**pv),
                fn=lambda Q, V, pq_=pq, pv_=pv: (Q[:, 0] ** pq_) * (V[:, 0] ** pv_),
                dim=dim,
                scalar_fn=lambda y, dof, pq_=pq, pv_=pv: (float(y[0]) ** pq_) * (float(y[1]) ** pv_),
            )

        for total_deg in range(1, max(1, poly_degree) + 1):
            for pq in range(total_deg, -1, -1):
                pv = total_deg - pq
                _add(_pow_term(pq, pv))

        valid_trig = _is_angular_unit(coord_units[0])
        if valid_trig or not enable_unit_gating:
            _add(
                LibraryTerm(
                    name=f"sin({qn})",
                    expr=sp.sin(qs),
                    fn=lambda Q, V: np.sin(Q[:, 0]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=valid_trig,
                    scalar_fn=lambda y, dof: math.sin(float(y[0])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"cos({qn})",
                    expr=sp.cos(qs),
                    fn=lambda Q, V: np.cos(Q[:, 0]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=valid_trig,
                    scalar_fn=lambda y, dof: math.cos(float(y[0])),
                )
            )
        return terms

    # Multi-DoF systems (d >= 2)
    # Linear state features
    for i in range(d):
        _add(
            LibraryTerm(
                name=coord_names[i],
                expr=q_syms[i],
                fn=lambda Q, V, idx=i: Q[:, idx],
                dim=q_dims[i],
                scalar_fn=lambda y, dof, idx=i: float(y[idx]),
            )
        )
        _add(
            LibraryTerm(
                name=vel_names[i],
                expr=v_syms[i],
                fn=lambda Q, V, idx=i: V[:, idx],
                dim=v_dims[i],
                scalar_fn=lambda y, dof, idx=i: float(y[dof + idx]),
            )
        )

    # Quadratic state polynomials up to min(poly_degree, 2) for multi-DoF conditioning
    if poly_degree >= 2:
        state_items: list[tuple[str, sp.Expr, tuple[int, int, int], bool, int]] = []
        for i in range(d):
            state_items.append((coord_names[i], q_syms[i], q_dims[i], True, i))
        for i in range(d):
            state_items.append((vel_names[i], v_syms[i], v_dims[i], False, i))

        for a_idx, (na, ea, da, is_qa, ia) in enumerate(state_items):
            for b_idx in range(a_idx, len(state_items)):
                nb, eb, db, is_qb, ib = state_items[b_idx]
                name = f"{na}^2" if a_idx == b_idx else f"{na}*{nb}"
                dim = (da[0] + db[0], da[1] + db[1], da[2] + db[2])

                def _make_quad(qa_flag: bool, idx_a: int, qb_flag: bool, idx_b: int) -> tuple[
                    Callable[[np.ndarray, np.ndarray], np.ndarray], Callable[[np.ndarray, int], float]
                ]:
                    def _fn(Q: np.ndarray, V: np.ndarray) -> np.ndarray:
                        xa = Q[:, idx_a] if qa_flag else V[:, idx_a]
                        xb = Q[:, idx_b] if qb_flag else V[:, idx_b]
                        return xa * xb

                    def _sfn(y: np.ndarray, dof: int) -> float:
                        xa = float(y[idx_a] if qa_flag else y[dof + idx_a])
                        xb = float(y[idx_b] if qb_flag else y[dof + idx_b])
                        return xa * xb

                    return _fn, _sfn

                vec_fn, sc_fn = _make_quad(is_qa, ia, is_qb, ib)
                _add(
                    LibraryTerm(
                        name=name,
                        expr=ea * eb,
                        fn=vec_fn,
                        dim=dim,
                        scalar_fn=sc_fn,
                    )
                )

    # Single-coordinate trig features for angular DoFs (or all if unit gating disabled)
    for i in range(d):
        valid_trig = _is_angular_unit(coord_units[i])
        if valid_trig or not enable_unit_gating:
            qn = coord_names[i]
            qs = q_syms[i]
            _add(
                LibraryTerm(
                    name=f"sin({qn})",
                    expr=sp.sin(qs),
                    fn=lambda Q, V, idx=i: np.sin(Q[:, idx]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=valid_trig,
                    scalar_fn=lambda y, dof, idx=i: math.sin(float(y[idx])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"cos({qn})",
                    expr=sp.cos(qs),
                    fn=lambda Q, V, idx=i: np.cos(Q[:, idx]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=valid_trig,
                    scalar_fn=lambda y, dof, idx=i: math.cos(float(y[idx])),
                )
            )

    # Coupled rigid-body angular interaction terms for 2-DoF angular systems
    if d == 2:
        both_angular = _is_angular_unit(coord_units[0]) and _is_angular_unit(coord_units[1])
        if both_angular or not enable_unit_gating:
            q0n, q1n = coord_names[0], coord_names[1]
            v0n, v1n = vel_names[0], vel_names[1]
            q0s, q1s = q_syms[0], q_syms[1]
            v0s, v1s = v_syms[0], v_syms[1]
            dv0 = v_dims[0]
            dv1 = v_dims[1]
            _add(
                LibraryTerm(
                    name=f"sin({q0n}-{q1n})",
                    expr=sp.sin(q0s - q1s),
                    fn=lambda Q, V: np.sin(Q[:, 0] - Q[:, 1]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: math.sin(float(y[0]) - float(y[1])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"cos({q0n}-{q1n})",
                    expr=sp.cos(q0s - q1s),
                    fn=lambda Q, V: np.cos(Q[:, 0] - Q[:, 1]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: math.cos(float(y[0]) - float(y[1])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"sin({q0n}-{q1n})*cos({q0n}-{q1n})",
                    expr=sp.sin(q0s - q1s) * sp.cos(q0s - q1s),
                    fn=lambda Q, V: np.sin(Q[:, 0] - Q[:, 1]) * np.cos(Q[:, 0] - Q[:, 1]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: math.sin(float(y[0]) - float(y[1])) * math.cos(float(y[0]) - float(y[1])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"{v0n}^2*sin({q0n}-{q1n})",
                    expr=(v0s**2) * sp.sin(q0s - q1s),
                    fn=lambda Q, V: (V[:, 0] ** 2) * np.sin(Q[:, 0] - Q[:, 1]),
                    dim=(2 * dv0[0], 2 * dv0[1], 2 * dv0[2]),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: (float(y[dof]) ** 2) * math.sin(float(y[0]) - float(y[1])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"{v1n}^2*sin({q0n}-{q1n})",
                    expr=(v1s**2) * sp.sin(q0s - q1s),
                    fn=lambda Q, V: (V[:, 1] ** 2) * np.sin(Q[:, 0] - Q[:, 1]),
                    dim=(2 * dv1[0], 2 * dv1[1], 2 * dv1[2]),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: (float(y[dof + 1]) ** 2) * math.sin(float(y[0]) - float(y[1])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"sin({q0n})*cos({q0n}-{q1n})",
                    expr=sp.sin(q0s) * sp.cos(q0s - q1s),
                    fn=lambda Q, V: np.sin(Q[:, 0]) * np.cos(Q[:, 0] - Q[:, 1]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: math.sin(float(y[0])) * math.cos(float(y[0]) - float(y[1])),
                )
            )
            _add(
                LibraryTerm(
                    name=f"sin({q1n})*cos({q0n}-{q1n})",
                    expr=sp.sin(q1s) * sp.cos(q0s - q1s),
                    fn=lambda Q, V: np.sin(Q[:, 1]) * np.cos(Q[:, 0] - Q[:, 1]),
                    dim=(0, 0, 0),
                    is_transcendental=True,
                    is_transcendental_valid=both_angular,
                    scalar_fn=lambda y, dof: math.sin(float(y[1])) * math.cos(float(y[0]) - float(y[1])),
                )
            )
    return terms


def evaluate_library_matrix(
    terms: list[LibraryTerm], Q: np.ndarray, V: np.ndarray
) -> np.ndarray:
    """Evaluate candidate basis matrix Theta with shape (N, n_terms)."""
    n_pts = Q.shape[0]
    Theta = np.empty((n_pts, len(terms)), dtype=float)
    for idx, term in enumerate(terms):
        Theta[:, idx] = term.fn(Q, V)
    return Theta


def _build_candidate_rhs(
    terms: list[LibraryTerm],
    W: np.ndarray,
    bound_limit: float = 1e4,
) -> Callable[[float, np.ndarray], np.ndarray]:
    """Compile a fast 2nd-order state-space RHS y' = [v, f(q, v)] from weights W (p, dof)."""
    dof = W.shape[1]
    scalar_terms_per_dof: list[list[tuple[Callable[[np.ndarray, int], float] | None, Callable[[np.ndarray, np.ndarray], np.ndarray], float]]] = []
    for c in range(dof):
        scalar_terms_per_dof.append(
            [(terms[j].scalar_fn, terms[j].fn, float(W[j, c])) for j in range(len(terms)) if abs(W[j, c]) > 1e-12]
        )

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > bound_limit:
            return np.zeros_like(y)
        dy = np.empty_like(y)
        dy[:dof] = y[dof:]
        Q_pt = None
        V_pt = None
        for c in range(dof):
            s = 0.0
            for sfn, fn, coeff in scalar_terms_per_dof[c]:
                if sfn is not None:
                    s += coeff * sfn(y, dof)
                else:
                    if Q_pt is None:
                        Q_pt = y[:dof].reshape(1, dof)
                        V_pt = y[dof:].reshape(1, dof)
                    s += coeff * float(fn(Q_pt, V_pt)[0])
            if s > 1e6:
                s = 1e6
            elif s < -1e6:
                s = -1e6
            dy[dof + c] = s
        return dy

    return rhs


class _StiffRolloutAbort(Exception):
    """Internal guard to halt stiff/diverging spurious polynomial candidates."""


def safe_rollout_v2(
    terms: list[LibraryTerm],
    W: np.ndarray,
    x0: np.ndarray,
    t_eval: np.ndarray,
    bound_limit: float = 1e4,
    max_rhs_evals: int = 4000,
) -> tuple[np.ndarray | None, bool]:
    """Integrate discovered 2nd-order ODE safely with RK45, terminal blowup, and stiffness guard."""
    base_rhs = _build_candidate_rhs(terms, W, bound_limit=bound_limit)
    eval_counter = [0]

    def guarded_rhs(t: float, y: np.ndarray) -> np.ndarray:
        eval_counter[0] += 1
        if eval_counter[0] > max_rhs_evals:
            raise _StiffRolloutAbort()
        return base_rhs(t, y)

    def _blowup(_t: float, y: np.ndarray) -> float:
        return float(bound_limit - np.max(np.abs(y)))

    _blowup.terminal = True  # type: ignore[attr-defined]
    _blowup.direction = -1  # type: ignore[attr-defined]

    try:
        sol = solve_ivp(
            guarded_rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            np.asarray(x0, dtype=float),
            method="RK45",
            t_eval=t_eval,
            events=_blowup,
            rtol=1e-6,
            atol=1e-8,
        )
        if not sol.success or sol.y.shape[1] != len(t_eval):
            return None, False
        traj = sol.y.T
        if not np.all(np.isfinite(traj)) or np.max(np.abs(traj)) > bound_limit:
            return None, False
        return traj, True
    except _StiffRolloutAbort:
        return None, False
    except Exception:
        return None, False


def _estimate_dominant_period(t: np.ndarray, sig: np.ndarray) -> float:
    """Estimate dominant physical period (seconds) via FFT power spectrum peak."""
    n = len(t)
    dt = float(np.median(np.diff(t)))
    duration = max(float(t[-1] - t[0]), dt)
    if n < 12:
        return duration
    centered = sig - np.mean(sig, axis=0, keepdims=True)
    power = np.sum(np.abs(np.fft.rfft(centered, axis=0)) ** 2, axis=1)
    freqs = np.fft.rfftfreq(n, d=dt)
    if len(power) <= 1:
        return duration
    # Ignore DC bin and look for dominant oscillatory mode
    peak_idx = int(np.argmax(power[1:]) + 1)
    peak_freq = float(freqs[peak_idx])
    if peak_freq <= 1.0 / max(duration, 1e-6):
        return duration
    return min(duration, 1.0 / peak_freq)


def adaptive_savgol_smooth_and_diff(
    t: np.ndarray,
    Q_obs: np.ndarray,
    V_obs: np.ndarray | None = None,
    enable_physical_time: bool = True,
) -> dict[str, Any]:
    """Estimate smoothed states (Q, V) and accelerations (Q_ddot) strictly on supplied segment."""
    n_pts, dof = Q_obs.shape
    dt = float(np.median(np.diff(t)))
    ref_sig = Q_obs if V_obs is None else np.hstack([Q_obs, V_obs])

    # Estimate noise from 4th finite differences when physical-time mode is active (4th-diff rejects smooth curvature O(dt^4))
    if enable_physical_time and n_pts >= 10:
        d4 = np.diff(Q_obs, n=4, axis=0)
        est_sigma_q = float(np.median(np.abs(d4)) / (0.6745 * math.sqrt(70.0)))
    else:
        d2 = np.diff(Q_obs, n=2, axis=0)
        est_sigma_q = float(np.median(np.abs(d2)) / (0.6745 * math.sqrt(6.0)))
    rel_noise = est_sigma_q / max(float(np.std(Q_obs)), 1e-6)

    if enable_physical_time:
        tau_dom = _estimate_dominant_period(t, Q_obs)
        # Keep physical smoothing window <= 0.25 * dominant period so peaks are preserved
        max_phys_win = max(5 * dt, 0.25 * tau_dom)
        if rel_noise < 1e-4:
            target_phys_win = 5 * dt
        else:
            # Scales smoothly with sqrt(rel_noise) bounded by 0.25 * tau_dom
            target_phys_win = min(max_phys_win, max(5 * dt, (0.04 + 1.8 * math.sqrt(rel_noise)) * tau_dom * 0.45))
        win_pts = int(round(target_phys_win / max(dt, 1e-8)))
        win_pts = max(5, win_pts)
    else:
        # Legacy index-based heuristic (for controlled ablation comparison)
        win_pts = int(round(max(7, min(max(7, n_pts // 5), 11 + rel_noise * 600))))
        tau_dom = float(t[-1] - t[0])

    max_allowed = n_pts if n_pts % 2 == 1 else max(3, n_pts - 1)
    win_pts = min(win_pts, max(3, max_allowed // 2 if n_pts > 14 else max_allowed))
    if win_pts % 2 == 0:
        win_pts += 1
    if win_pts > max_allowed:
        win_pts = max_allowed
    if enable_physical_time and win_pts == 5 and rel_noise < 1e-4:
        poly_order = 4
    else:
        poly_order = min(4, win_pts - 2) if win_pts >= 7 else max(1, min(3, win_pts - 1))

    if rel_noise < 1e-5 and win_pts <= 5:
        Q_smooth = Q_obs.copy()
        if V_obs is not None:
            V_smooth = V_obs.copy()
            Q_ddot = np.gradient(V_smooth, t, axis=0, edge_order=2 if n_pts >= 4 else 1)
        else:
            V_smooth = np.gradient(Q_smooth, t, axis=0, edge_order=2 if n_pts >= 4 else 1)
            Q_ddot = np.gradient(V_smooth, t, axis=0, edge_order=2 if n_pts >= 4 else 1)
    else:
        Q_smooth = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=0, axis=0)
        if V_obs is not None:
            V_smooth = savgol_filter(V_obs, window_length=win_pts, polyorder=poly_order, deriv=0, axis=0)
            Q_ddot = savgol_filter(V_obs, window_length=win_pts, polyorder=poly_order, deriv=1, delta=dt, axis=0)
        else:
            V_smooth = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=1, delta=dt, axis=0)
            Q_ddot = savgol_filter(Q_obs, window_length=win_pts, polyorder=poly_order, deriv=2, delta=dt, axis=0)

    return {
        "Q_smooth": Q_smooth,
        "V_smooth": V_smooth,
        "Q_ddot": Q_ddot,
        "dt": dt,
        "est_rel_noise": rel_noise,
        "dominant_period": tau_dom,
        "window_pts": int(win_pts),
        "window_seconds": float(win_pts * dt),
        "poly_order": int(poly_order),
        "trim": min(2, max(0, n_pts // 25)) if rel_noise >= 1e-5 else 0,
    }


def normalized_stlsq_column(
    Theta: np.ndarray,
    y: np.ndarray,
    threshold: float,
    ridge_alpha: float = 1e-6,
    max_iter: int = 15,
    enable_normalization: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve sparse regression for one target vector with thresholding strictly in normalized space.

    Mathematical Formulation (Priority 1):
      Let s_j = ||Theta[:, j]||_2 for non-zero columns (s_j > zero_tol), and s_y = ||y||_2.
      Define normalized design matrix Theta_tilde[:, j] = Theta[:, j] / s_j and y_tilde = y / s_y.
      At each STLSQ iteration on active support S:
        1. Solve ridge-stabilized fit in normalized space:
             w_tilde_S = argmin_u ||Theta_tilde[:, S] u - y_tilde||_2^2 + alpha ||u||_2^2
        2. Threshold strictly in dimensionless normalized space:
             S_next = { j in S : |w_tilde_j| >= threshold }
      ONLY after support S^* converges:
        Convert back to physical units via unbiased OLS refit in normalized space:
          u_phys_S^* = lstsq(Theta_tilde[:, S^*], y)
          w_phys[j] = u_phys[j] / s_j   for j in S^*
    """
    n_samples, n_features = Theta.shape
    w_phys = np.zeros(n_features, dtype=float)

    y_norm = float(np.linalg.norm(y))
    if y_norm <= 1e-12 or n_samples == 0 or n_features == 0:
        return w_phys, {"zero_target": True, "zero_columns": 0, "converged_iters": 0}

    col_norms = np.linalg.norm(Theta, axis=0)
    zero_tol = 1e-12
    valid_mask = col_norms > zero_tol
    n_zero_cols = int(np.sum(~valid_mask))
    if not np.any(valid_mask):
        return w_phys, {"zero_target": False, "zero_columns": n_zero_cols, "converged_iters": 0}

    if enable_normalization:
        Theta_work = np.zeros_like(Theta, dtype=float)
        Theta_work[:, valid_mask] = Theta[:, valid_mask] / col_norms[valid_mask]
        y_work = y / y_norm
    else:
        Theta_work = Theta.copy()
        y_work = y.copy()

    active = valid_mask.copy()
    w_work = np.zeros(n_features, dtype=float)
    iters = 0

    for it in range(max_iter):
        iters = it + 1
        if not np.any(active):
            break
        A_sub = Theta_work[:, active]
        gram = A_sub.T @ A_sub + ridge_alpha * np.eye(A_sub.shape[1])
        rhs_vec = A_sub.T @ y_work
        try:
            coef_sub = np.linalg.solve(gram, rhs_vec)
        except np.linalg.LinAlgError:
            coef_sub = np.linalg.lstsq(A_sub, y_work, rcond=None)[0]

        w_next = np.zeros(n_features, dtype=float)
        w_next[active] = coef_sub

        new_active = active & (np.abs(w_next) >= threshold)
        if np.array_equal(new_active, active):
            w_work = w_next
            break
        active = new_active
        w_work = w_next

    if np.any(active):
        if enable_normalization:
            # Unbiased refit on converged discrete support using well-conditioned unit columns
            A_sel = Theta_work[:, active]
            u_phys = np.linalg.lstsq(A_sel, y, rcond=None)[0]
            w_phys[active] = u_phys / col_norms[active]
        else:
            A_sel = Theta[:, active]
            w_phys[active] = np.linalg.lstsq(A_sel, y, rcond=None)[0]

    return w_phys, {
        "zero_target": False,
        "zero_columns": n_zero_cols,
        "converged_iters": iters,
        "active_count": int(np.sum(active)),
    }


def normalized_omp_column(
    Theta: np.ndarray,
    y: np.ndarray,
    max_terms: int = 5,
    enable_normalization: bool = True,
) -> list[np.ndarray]:
    """Generate greedy parsimonious support path (1..max_terms) via Normalized OMP."""
    n_samples, n_features = Theta.shape
    y_norm = float(np.linalg.norm(y))
    if y_norm <= 1e-12 or n_features == 0:
        return [np.zeros(n_features, dtype=float)]

    col_norms = np.linalg.norm(Theta, axis=0)
    valid_idx = np.where(col_norms > 1e-12)[0]
    if len(valid_idx) == 0:
        return [np.zeros(n_features, dtype=float)]

    Theta_norm = np.zeros_like(Theta, dtype=float)
    if enable_normalization:
        Theta_norm[:, valid_idx] = Theta[:, valid_idx] / col_norms[valid_idx]
    else:
        Theta_norm = Theta.copy()

    selected: list[int] = []
    residual = y.copy()
    path: list[np.ndarray] = []

    for _ in range(min(max_terms, len(valid_idx))):
        remaining = [idx for idx in valid_idx if idx not in selected]
        if not remaining:
            break
        corrs = np.abs(Theta_norm[:, remaining].T @ residual)
        best_j = remaining[int(np.argmax(corrs))]
        selected.append(best_j)

        A_sel = Theta_norm[:, selected]
        u_sel = np.linalg.lstsq(A_sel, y, rcond=None)[0]
        w_phys = np.zeros(n_features, dtype=float)
        if enable_normalization:
            w_phys[selected] = u_sel / col_norms[selected]
        else:
            w_phys[selected] = u_sel
        path.append(w_phys)
        residual = y - A_sel @ u_sel
        if float(np.linalg.norm(residual)) <= 1e-10 * y_norm:
            break

    return path


def _backward_prune_column(
    Theta: np.ndarray,
    y: np.ndarray,
    w_init: np.ndarray,
    rel_tol: float = 1.012,
    enable_normalization: bool = True,
) -> np.ndarray:
    """Drop weakly contributing terms if dropping increases residual RMSE below rel_tol."""
    w = w_init.copy()
    active = list(np.where(np.abs(w) > 1e-12)[0])
    if len(active) <= 1:
        return w

    col_norms = np.linalg.norm(Theta, axis=0)
    Theta_ref = np.zeros_like(Theta, dtype=float)
    valid = col_norms > 1e-12
    if enable_normalization:
        Theta_ref[:, valid] = Theta[:, valid] / col_norms[valid]
    else:
        Theta_ref = Theta

    def _refit(indices: list[int]) -> tuple[np.ndarray, float]:
        w_out = np.zeros_like(w)
        if not indices:
            return w_out, float(np.sqrt(np.mean(y**2)))
        A_sel = Theta_ref[:, indices]
        u = np.linalg.lstsq(A_sel, y, rcond=None)[0]
        pred = A_sel @ u
        if enable_normalization:
            w_out[indices] = u / col_norms[indices]
        else:
            w_out[indices] = u
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        return w_out, rmse

    w, rmse_curr = _refit(active)
    while len(active) > 1:
        best_drop: int | None = None
        best_drop_rmse = float("inf")
        best_drop_w = w
        for j in active:
            trial = [k for k in active if k != j]
            w_try, rmse_try = _refit(trial)
            if rmse_try < best_drop_rmse:
                best_drop_rmse = rmse_try
                best_drop = j
                best_drop_w = w_try
        if best_drop is not None and best_drop_rmse / max(rmse_curr, 1e-12) <= rel_tol:
            active.remove(best_drop)
            w = best_drop_w
            rmse_curr = best_drop_rmse
        else:
            break
    return w


def infer_physical_priors_from_observations(
    t: np.ndarray,
    Q_smooth: np.ndarray,
    V_smooth: np.ndarray,
    Q_ddot: np.ndarray,
    coord_units: list[str],
) -> dict[str, Any]:
    """Infer physical regimes strictly from observed smoothed training states and setup units.

    Does NOT inspect any `system_id` or ground-truth equations.
    """
    n_pts, dof = Q_smooth.shape
    is_oscillatory: list[bool] = []
    q_eq: list[float] = []
    eq_centered: list[bool] = []
    restoring_corr: list[float] = []
    inferred_restoring: list[bool] = []
    half_cycles: list[int] = []
    max_amp: list[float] = []

    for i in range(dof):
        qi = Q_smooth[:, i]
        vi = V_smooth[:, i]
        ai = Q_ddot[:, i]

        # Count interior velocity sign crossings to detect oscillations
        v_scale = max(float(np.std(vi)), 1e-6)
        significant_v = np.abs(vi) > 0.05 * v_scale
        signs = np.sign(vi[significant_v])
        n_cross = int(np.sum(np.diff(signs) != 0)) if len(signs) >= 2 else 0
        half_cycles.append(n_cross)
        osc = n_cross >= 2
        is_oscillatory.append(osc)

        # Estimate candidate equilibrium position from affine fit a ~ c0 + c1 * q
        q_std = max(float(np.std(qi)), 1e-6)
        a_std = float(np.std(ai))
        if osc and q_std > 1e-5 and a_std > 1e-6:
            slope, intercept = np.polyfit(qi, ai, 1)
            if slope < -1e-4:
                q_star = float(-intercept / slope)
                # Keep estimate within observed range if sensible
                if float(np.min(qi)) <= q_star <= float(np.max(qi)):
                    eq_val = q_star
                else:
                    eq_val = float(0.5 * (np.max(qi) + np.min(qi)))
            else:
                eq_val = float(0.5 * (np.max(qi) + np.min(qi)))
        else:
            eq_val = float(np.median(qi))

        q_eq.append(eq_val)
        eq_centered.append(osc and abs(eq_val) <= 0.12 * q_std)
        max_amp.append(float(np.max(np.abs(qi - eq_val))))

        # Pearson correlation r(q - q_eq, a)
        dq = qi - eq_val
        dq_std = float(np.std(dq))
        if dq_std > 1e-6 and a_std > 1e-6:
            corr = float(np.corrcoef(dq, ai)[0, 1])
            if not np.isfinite(corr):
                corr = 0.0
        else:
            corr = 0.0
        restoring_corr.append(corr)
        inferred_restoring.append(bool(osc and corr < -0.50))

    # Infer dissipation / energy regime using kinetic proxy envelope across cycle windows
    v_energy = np.sum(V_smooth**2, axis=1)
    q_disp_norm = np.sum(
        ((Q_smooth - np.asarray(q_eq)) / np.maximum(np.std(Q_smooth, axis=0), 1e-6)) ** 2,
        axis=1,
    )
    phase_amp = np.sqrt(
        v_energy / max(float(np.mean(v_energy)), 1e-8)
        + q_disp_norm / max(float(np.mean(q_disp_norm)), 1e-8)
    )
    max_half_cycles = max(half_cycles) if half_cycles else 0

    regime = "non_oscillatory_or_insufficient"
    envelope_rel_change = 0.0
    envelope_log_slope = 0.0
    if max_half_cycles >= 3 and n_pts >= 20:
        # Compare root-mean-square phase amplitude in 1st third vs final third of training window
        seg = max(5, n_pts // 3)
        rms_early = float(np.sqrt(np.mean(phase_amp[:seg] ** 2)))
        rms_late = float(np.sqrt(np.mean(phase_amp[-seg:] ** 2)))
        envelope_rel_change = (rms_late - rms_early) / max(rms_early, 1e-8)
        dt_centers = max(float(t[-seg // 2] - t[seg // 2]), 1e-6)
        envelope_log_slope = float(math.log(max(rms_late, 1e-8) / max(rms_early, 1e-8)) / dt_centers)

        if envelope_rel_change <= -0.08:
            regime = "dissipative"
        elif envelope_rel_change >= 0.08:
            regime = "growing_or_forced"
        else:
            regime = "near_conservative"

    return {
        "coord_units": list(coord_units),
        "is_angular": [_is_angular_unit(u) for u in coord_units],
        "is_oscillatory": is_oscillatory,
        "half_cycles": half_cycles,
        "q_eq": q_eq,
        "eq_centered": eq_centered,
        "max_obs_amp": max_amp,
        "restoring_corr": restoring_corr,
        "inferred_restoring": inferred_restoring,
        "dissipation_regime": regime,
        "envelope_rel_change": float(envelope_rel_change),
        "envelope_log_slope": float(envelope_log_slope),
    }


def evaluate_physical_constraints_v2(
    terms: list[LibraryTerm],
    W: np.ndarray,
    priors: dict[str, Any],
    Q_ddot_scale: np.ndarray,
    rollout_traj: np.ndarray | None,
    rollout_bounded: bool,
) -> dict[str, Any]:
    """Evaluate 5 independent physical consistency checks without any `system_id` access.

    Checks are applied ONLY where physical assumptions hold:
      1. Dimensional & transcendental validity (always applicable given setup units).
      2. Equilibrium consistency (applied only when oscillatory equilibrium is inferred).
      3. Stability & envelope-scaled boundedness (always applicable).
      4. Jacobian restoring-force & damping sign (applied only when inferred from observations).
      5. Energy-envelope consistency (applied only for near-conservative or dissipative regimes).
    """
    n_terms, dof = W.shape
    coord_units: list[str] = priors["coord_units"]
    rhs = _build_candidate_rhs(terms, W)

    checks: dict[str, dict[str, Any]] = {}
    applicable_scores: list[float] = []
    violations: list[str] = []

    # Active sparsity safeguard
    active_count = int(np.sum(np.abs(W) > 1e-12))

    # --- Check 1: Dimensional & Transcendental Validity + Symmetry Bias ---
    dim_ok = True
    implied_units: list[dict[str, str]] = []
    bias_violation = False
    for c in range(dof):
        dq = _coord_dim(coord_units[c])
        da = (dq[0], dq[1], dq[2] - 2)
        for j, term in enumerate(terms):
            coeff = float(W[j, c])
            if abs(coeff) <= 1e-12:
                continue
            if term.is_transcendental and not term.is_transcendental_valid:
                dim_ok = False
                violations.append(f"Transcendental term '{term.name}' applied to non-angular unit '{coord_units[c]}'.")
            coeff_dim = (da[0] - term.dim[0], da[1] - term.dim[1], da[2] - term.dim[2])
            implied_units.append({
                "dof": str(c),
                "term": term.name,
                "coeff": f"{coeff:.4g}",
                "implied_coeff_dim": _format_dim(coeff_dim),
            })
            if term.name == "1" and priors["eq_centered"][c]:
                if abs(coeff) > 0.08 * max(float(Q_ddot_scale[c]), 1e-3):
                    bias_violation = True
                    violations.append(
                        f"Large constant acceleration bias ({coeff:.3g}) on zero-centered oscillation (DoF {c})."
                    )

    dim_score = 1.0 if (dim_ok and not bias_violation and active_count > 0) else (0.5 if (dim_ok and active_count > 0) else 0.0)
    checks["dimensional_validity"] = {
        "applicable": True,
        "passed": dim_ok and not bias_violation and active_count > 0,
        "score": dim_score,
        "implied_coefficient_units": implied_units,
    }
    applicable_scores.append(dim_score)

    # --- Check 2: Equilibrium Acceleration Consistency (oscillatory only) ---
    osc_dofs = [c for c in range(dof) if priors["is_oscillatory"][c]]
    if osc_dofs:
        y_eq = np.zeros(2 * dof, dtype=float)
        for c in range(dof):
            y_eq[c] = float(priors["q_eq"][c])
        acc_eq = rhs(0.0, y_eq)[dof:]
        eq_ok = True
        max_rel_eq = 0.0
        for c in osc_dofs:
            rel = abs(float(acc_eq[c])) / max(float(Q_ddot_scale[c]), 1e-3)
            max_rel_eq = max(max_rel_eq, rel)
            if rel > 0.15:
                eq_ok = False
                violations.append(f"Non-zero equilibrium residual {rel:.2f} at q_eq={y_eq[c]:.3f} (DoF {c}).")
        eq_score = 1.0 if eq_ok else max(0.0, 1.0 - max_rel_eq)
        checks["equilibrium_consistency"] = {
            "applicable": True,
            "passed": eq_ok,
            "score": float(eq_score),
            "max_relative_residual": float(max_rel_eq),
        }
        applicable_scores.append(float(eq_score))
    else:
        checks["equilibrium_consistency"] = {"applicable": False, "passed": None, "score": None}

    # --- Check 3: Stability & Envelope-Scaled Boundedness ---
    bounded_ok = bool(rollout_bounded and rollout_traj is not None)
    if bounded_ok and rollout_traj is not None:
        for c in osc_dofs:
            amp_rollout = float(np.max(np.abs(rollout_traj[:, c] - priors["q_eq"][c])))
            limit = 3.0 * max(float(priors["max_obs_amp"][c]), 0.1) + 0.5
            if amp_rollout > limit:
                bounded_ok = False
                violations.append(
                    f"Validation rollout amplitude ({amp_rollout:.2f}) exceeded oscillatory bound ({limit:.2f}) on DoF {c}."
                )
    bnd_score = 1.0 if bounded_ok else 0.0
    checks["stability_boundedness"] = {"applicable": True, "passed": bounded_ok, "score": bnd_score}
    applicable_scores.append(bnd_score)

    # --- Check 4: Model-Jacobian Restoring Force & Damping Sign ---
    restoring_dofs = [c for c in range(dof) if priors["inferred_restoring"][c]]
    regime = priors["dissipation_regime"]
    if restoring_dofs:
        y_eq = np.zeros(2 * dof, dtype=float)
        for c in range(dof):
            y_eq[c] = float(priors["q_eq"][c])
        eps = 1e-4
        restoring_ok = True
        damping_ok = True
        jac_details: list[dict[str, float]] = []

        for c in restoring_dofs:
            yp, ym = y_eq.copy(), y_eq.copy()
            yp[c] += eps
            ym[c] -= eps
            kappa_eff = float((rhs(0.0, yp)[dof + c] - rhs(0.0, ym)[dof + c]) / (2.0 * eps))

            vp, vm = y_eq.copy(), y_eq.copy()
            vp[dof + c] += eps
            vm[dof + c] -= eps
            gamma_eff = float((rhs(0.0, vp)[dof + c] - rhs(0.0, vm)[dof + c]) / (2.0 * eps))
            jac_details.append({"dof": c, "da_dq": kappa_eff, "da_dv": gamma_eff})

            if kappa_eff >= -1e-3:
                restoring_ok = False
                violations.append(f"Missing restoring stiffness da/dq={kappa_eff:.3f} >= 0 at equilibrium (DoF {c}).")

            if regime == "dissipative" and gamma_eff >= -1e-4:
                damping_ok = False
                violations.append(f"Dissipative observations require da/dv < 0, got {gamma_eff:.4f} (DoF {c}).")
            elif regime == "near_conservative" and (gamma_eff > 0.03 or gamma_eff < -0.15):
                damping_ok = False
                violations.append(f"Conservative observations contradict da/dv={gamma_eff:.4f} (DoF {c}).")

        jac_score = (0.5 if restoring_ok else 0.0) + (0.5 if damping_ok else 0.0)
        checks["restoring_and_damping"] = {
            "applicable": True,
            "passed": restoring_ok and damping_ok,
            "score": jac_score,
            "jacobians": jac_details,
        }
        applicable_scores.append(jac_score)
    else:
        checks["restoring_and_damping"] = {"applicable": False, "passed": None, "score": None}

    # --- Check 5: Observation-Conditional Energy / Envelope Behavior ---
    if regime in ("near_conservative", "dissipative") and rollout_bounded and rollout_traj is not None and len(rollout_traj) >= 12:
        q_roll = rollout_traj[:, :dof]
        v_roll = rollout_traj[:, dof:]
        v_e = np.sum(v_roll**2, axis=1)
        q_e = np.sum(((q_roll - np.asarray(priors["q_eq"])) / np.maximum(priors["max_obs_amp"], 1e-4)) ** 2, axis=1)
        amp_roll = np.sqrt(v_e / max(float(np.mean(v_e)), 1e-8) + q_e / max(float(np.mean(q_e)), 1e-8))
        seg = max(4, len(rollout_traj) // 3)
        rms_start = float(np.sqrt(np.mean(amp_roll[:seg] ** 2)))
        rms_end = float(np.sqrt(np.mean(amp_roll[-seg:] ** 2)))
        roll_rel_change = (rms_end - rms_start) / max(rms_start, 1e-8)

        if regime == "near_conservative":
            env_ok = abs(roll_rel_change) <= 0.15
            if not env_ok:
                violations.append(
                    f"Near-conservative observations contradict rollout envelope drift ({roll_rel_change:+.1%})."
                )
        else:  # dissipative
            env_ok = roll_rel_change < -0.02
            if not env_ok:
                violations.append(
                    f"Dissipative observations require decaying rollout envelope, got {roll_rel_change:+.1%}."
                )
        env_score = 1.0 if env_ok else 0.0
        checks["energy_envelope_consistency"] = {
            "applicable": True,
            "regime": regime,
            "passed": env_ok,
            "score": env_score,
            "rollout_envelope_rel_change": float(roll_rel_change),
        }
        applicable_scores.append(env_score)
    else:
        checks["energy_envelope_consistency"] = {"applicable": False, "regime": regime, "passed": None, "score": None}

    overall_score = float(np.mean(applicable_scores)) if applicable_scores else 1.0
    return {
        "consistency_score": overall_score,
        "checks": checks,
        "violations": violations,
    }


def _format_equations_v2(
    acc_names: list[str],
    terms: list[LibraryTerm],
    W: np.ndarray,
    tol: float = 1e-6,
) -> list[dict[str, Any]]:
    equations: list[dict[str, Any]] = []
    for c, acc_name in enumerate(acc_names):
        expr = sp.Integer(0)
        text_parts: list[str] = []
        active_indices: list[int] = []
        for j, term in enumerate(terms):
            coeff = float(W[j, c])
            if abs(coeff) > tol:
                active_indices.append(j)
                text_parts.append(f"{coeff:+.4f} * {term.name}")
                expr += sp.Float(round(coeff, 5)) * term.expr
        rhs_text = " ".join(text_parts).lstrip("+ ") if text_parts else "0"
        equations.append(
            {
                "acceleration": acc_name,
                "equation": f"{acc_name} = {rhs_text}",
                "latex": f"{sp.latex(sp.Symbol(acc_name))} = {sp.latex(expr)}",
                "active_terms": len(active_indices),
                "active_feature_names": [terms[j].name for j in active_indices],
                "coefficients": {terms[j].name: float(W[j, c]) for j in active_indices},
            }
        )
    return equations


def _generate_dof_candidates(
    Theta_fit: np.ndarray,
    target_col: np.ndarray,
    cfg: PCAMDV2Config,
) -> list[np.ndarray]:
    """Produce deduplicated discrete sparse candidate coefficient vectors for one DoF."""
    raw_candidates: list[np.ndarray] = []

    # 1. Normalized STLSQ sweep
    for lam in cfg.norm_thresholds:
        w, _ = normalized_stlsq_column(
            Theta_fit,
            target_col,
            threshold=lam,
            ridge_alpha=cfg.ridge_alpha,
            enable_normalization=cfg.enable_column_normalization,
        )
        if np.any(np.abs(w) > 1e-12):
            raw_candidates.append(w)
            if cfg.enable_backward_pruning:
                w_pruned = _backward_prune_column(
                    Theta_fit,
                    target_col,
                    w,
                    rel_tol=cfg.backward_prune_tol,
                    enable_normalization=cfg.enable_column_normalization,
                )
                raw_candidates.append(w_pruned)

    # 2. Normalized OMP greedy path (breaks single-orbit collinearity cleanly)
    if cfg.enable_omp_candidates:
        omp_path = normalized_omp_column(
            Theta_fit,
            target_col,
            max_terms=cfg.omp_max_terms,
            enable_normalization=cfg.enable_column_normalization,
        )
        raw_candidates.extend(omp_path)

    # Deduplicate by active support mask, retaining lowest training residual per unique support
    best_by_support: dict[tuple[bool, ...], tuple[float, np.ndarray]] = {}
    for w in raw_candidates:
        support = tuple(bool(abs(val) > 1e-12) for val in w)
        if not any(support):
            continue
        res = float(np.mean((Theta_fit @ w - target_col) ** 2))
        prev = best_by_support.get(support)
        if prev is None or res < prev[0]:
            best_by_support[support] = (res, w.copy())

    return [pair[1] for pair in best_by_support.values()]


def discover_equations_pcamd_v2(
    t: np.ndarray,
    Q_obs: np.ndarray,
    coord_names: list[str],
    coord_units: list[str],
    vel_names: list[str] | None = None,
    acc_names: list[str] | None = None,
    V_obs: np.ndarray | None = None,
    config: PCAMDV2Config | None = None,
) -> dict[str, Any]:
    """Run PCAMD 2.0 equation discovery without any `system_id` or ground-truth leakage.

    Args:
        t: Monotonically increasing 1D timestamp array of shape (N,).
        Q_obs: Observed generalized coordinates of shape (N, dof).
        coord_names: Experimental coordinate names from apparatus setup (length dof).
        coord_units: Coordinate units (`"m"`, `"rad"`, etc.) from experimental setup.
        vel_names: Optional velocity names (defaults to `f"{q}_dot"`).
        acc_names: Optional acceleration names (defaults to `f"{q}_ddot"`).
        V_obs: Optional observed generalized velocities of shape (N, dof).
        config: Optional `PCAMDV2Config` with hyperparameters and ablation flags.

    Returns:
        Dictionary with discovered equations, active supports, weights, inferred priors,
        physical constraint audit, validation diagnostics, and top candidate table.
    """
    cfg = config or PCAMDV2Config()
    t = np.asarray(t, dtype=float)
    Q_obs = np.asarray(Q_obs, dtype=float)
    if Q_obs.ndim == 1:
        Q_obs = Q_obs.reshape(-1, 1)
    n_pts, dof = Q_obs.shape

    if vel_names is None:
        vel_names = [f"{q}_dot" for q in coord_names]
    if acc_names is None:
        acc_names = [f"{q}_ddot" for q in coord_names]
    if V_obs is not None:
        V_obs = np.asarray(V_obs, dtype=float)
        if V_obs.ndim == 1:
            V_obs = V_obs.reshape(-1, 1)

    # 1. Causal Train / Validation Split BEFORE any smoothing or derivative estimation
    if cfg.enable_validation_ranking and n_pts >= 40:
        n_train = max(25, int(round((1.0 - cfg.val_split_ratio) * n_pts)))
        n_train = min(n_train, n_pts - 12)
    else:
        n_train = n_pts

    t_train = t[:n_train]
    Q_train = Q_obs[:n_train]
    V_train = V_obs[:n_train] if V_obs is not None else None

    # 2. Adaptive smoothing & differentiation strictly on training segment
    smooth_info = adaptive_savgol_smooth_and_diff(
        t_train,
        Q_train,
        V_obs=V_train,
        enable_physical_time=cfg.enable_physical_time_smoothing,
    )
    Q_smooth = smooth_info["Q_smooth"]
    V_smooth = smooth_info["V_smooth"]
    Q_ddot = smooth_info["Q_ddot"]
    trim = smooth_info["trim"]
    sl = slice(trim, n_train - trim) if (n_train - 2 * trim) >= 16 else slice(None)

    Q_fit = Q_smooth[sl]
    V_fit = V_smooth[sl]
    Target_fit = Q_ddot[sl]

    # 3. Infer physical regimes strictly from smoothed training segment & setup units
    priors = infer_physical_priors_from_observations(t_train, Q_smooth, V_smooth, Q_ddot, coord_units)

    # 4. Construct mechanics-aware candidate library
    terms = build_candidate_library_v2(
        coord_names=coord_names,
        vel_names=vel_names,
        coord_units=coord_units,
        poly_degree=cfg.poly_degree,
        enable_unit_gating=cfg.enable_unit_gating,
    )
    feature_names = [term.name for term in terms]
    Theta_fit = evaluate_library_matrix(terms, Q_fit, V_fit)

    # 5. Generate normalized sparse candidate vectors per DoF and form joint combinations
    per_dof_candidates: list[list[np.ndarray]] = [
        _generate_dof_candidates(Theta_fit, Target_fit[:, c], cfg) for c in range(dof)
    ]
    # Complexity-stratified retention for dof >= 2 so parsimonious sparse models compete fairly
    if dof >= 2:
        n_fit = max(2, Theta_fit.shape[0])
        for c in range(dof):
            cands = per_dof_candidates[c]
            if len(cands) > 6:
                scored_cands = []
                for idx_c, w in enumerate(cands):
                    k = int(np.sum(np.abs(w) > 1e-12))
                    mse = float(np.mean((Theta_fit @ w - Target_fit[:, c]) ** 2))
                    bic = float(n_fit * math.log(max(mse, 1e-12)) + k * math.log(n_fit))
                    scored_cands.append((idx_c, k, mse, bic, w))

                selected_indices: list[int] = []
                for k_lo, k_hi in ((1, 2), (3, 4), (5, 6), (7, 10)):
                    bucket = [item for item in scored_cands if k_lo <= item[1] <= k_hi and item[0] not in selected_indices]
                    if bucket:
                        bucket.sort(key=lambda item: item[2])  # best train fit within sparsity tier
                        selected_indices.append(bucket[0][0])

                # Fill remaining slots up to 6 using best overall Training BIC
                scored_cands.sort(key=lambda item: item[3])
                for item in scored_cands:
                    if len(selected_indices) >= 6:
                        break
                    if item[0] not in selected_indices:
                        selected_indices.append(item[0])

                per_dof_candidates[c] = [cands[idx_c] for idx_c in selected_indices]

    joint_W_list: list[np.ndarray] = []
    if dof == 1:
        for w0 in per_dof_candidates[0]:
            joint_W_list.append(w0.reshape(-1, 1))
    else:
        import itertools
        for combo in itertools.product(*per_dof_candidates):
            joint_W_list.append(np.column_stack(combo))

    if not joint_W_list:
        joint_W_list = [np.zeros((len(terms), dof), dtype=float)]

    # 6. Prepare evaluation slice (validation rollout when enabled, else in-sample rollout)
    has_val = cfg.enable_validation_ranking and n_train < n_pts
    if has_val:
        t_roll = t[n_train - 1 :]
        x0_roll = np.concatenate([Q_smooth[-1], V_smooth[-1]])
        Q_ref_roll = Q_obs[n_train - 1 :]
        roll_scale = np.maximum(np.std(Q_obs, axis=0), 1e-3)
    else:
        t_roll = t_train
        x0_roll = np.concatenate([Q_smooth[0], V_smooth[0]])
        Q_ref_roll = Q_smooth
        roll_scale = np.maximum(np.std(Q_smooth, axis=0), 1e-3)

    q_ddot_scale = np.maximum(np.std(Target_fit, axis=0), 1e-3)
    bound_limit = max(50.0, 25.0 * float(np.max(np.abs(Q_train))))

    evaluated: list[dict[str, Any]] = []
    for W in joint_W_list:
        deriv_pred = Theta_fit @ W
        deriv_nrmse = float(np.mean(np.sqrt(np.mean((deriv_pred - Target_fit) ** 2, axis=0)) / q_ddot_scale))

        roll_traj, bounded = safe_rollout_v2(terms, W, x0_roll, t_roll, bound_limit=bound_limit)
        if bounded and roll_traj is not None:
            roll_rmse_per_dof = np.sqrt(np.mean((roll_traj[:, :dof] - Q_ref_roll) ** 2, axis=0))
            roll_nrmse = float(min(np.mean(roll_rmse_per_dof / roll_scale), 50.0))
        else:
            roll_nrmse = 50.0

        if cfg.enable_physical_constraints:
            phys_eval = evaluate_physical_constraints_v2(
                terms=terms,
                W=W,
                priors=priors,
                Q_ddot_scale=q_ddot_scale,
                rollout_traj=roll_traj,
                rollout_bounded=bounded,
            )
            consistency = float(phys_eval["consistency_score"])
        else:
            phys_eval = {"consistency_score": 1.0, "checks": {}, "violations": []}
            consistency = 1.0

        active_terms = int(np.sum(np.abs(W) > 1e-12))
        composite_score = (
            cfg.rank_weight_val * roll_nrmse
            + cfg.rank_weight_deriv * deriv_nrmse
            + cfg.rank_weight_complexity * active_terms
            + (cfg.rank_weight_physics * (1.0 - consistency) if cfg.enable_physical_constraints else 0.0)
        )

        evaluated.append(
            {
                "W": W,
                "rollout_nrmse": roll_nrmse,
                "train_deriv_nrmse": deriv_nrmse,
                "active_terms": active_terms,
                "physical_consistency_score": consistency,
                "physical_checks": phys_eval["checks"],
                "violations": phys_eval["violations"],
                "bounded": bounded,
                "composite_score": float(composite_score),
            }
        )

    evaluated.sort(key=lambda item: item["composite_score"])
    best = evaluated[0]
    W_final = best["W"].copy()

    # 7. Refit ONLY selected discrete support on full observed trajectory for coefficient accuracy
    # Model selection & hyperparameter decisions are already finalized above (zero validation/test leakage).
    if cfg.refit_full_on_winner and n_train < n_pts:
        full_smooth = adaptive_savgol_smooth_and_diff(
            t,
            Q_obs,
            V_obs=V_obs,
            enable_physical_time=cfg.enable_physical_time_smoothing,
        )
        full_trim = full_smooth["trim"]
        fsl = slice(full_trim, n_pts - full_trim) if (n_pts - 2 * full_trim) >= 16 else slice(None)
        Theta_full = evaluate_library_matrix(terms, full_smooth["Q_smooth"][fsl], full_smooth["V_smooth"][fsl])
        Target_full = full_smooth["Q_ddot"][fsl]
        col_norms_full = np.linalg.norm(Theta_full, axis=0)

        W_refit = np.zeros_like(W_final)
        for c in range(dof):
            sel = np.where((np.abs(W_final[:, c]) > 1e-12) & (col_norms_full > 1e-12))[0]
            if len(sel) > 0:
                if cfg.enable_column_normalization:
                    A_sel = Theta_full[:, sel] / col_norms_full[sel]
                    u = np.linalg.lstsq(A_sel, Target_full[:, c], rcond=None)[0]
                    W_refit[sel, c] = u / col_norms_full[sel]
                else:
                    W_refit[sel, c] = np.linalg.lstsq(Theta_full[:, sel], Target_full[:, c], rcond=None)[0]

        # Accept refit if forward full-window rollout remains bounded
        x0_full = np.concatenate([full_smooth["Q_smooth"][0], full_smooth["V_smooth"][0]])
        _, refit_bounded = safe_rollout_v2(terms, W_refit, x0_full, t, bound_limit=bound_limit)
        if refit_bounded or not best["bounded"]:
            W_final = W_refit

    discovered_equations = _format_equations_v2(acc_names, terms, W_final)
    return {
        "method": "PCAMD 2.0",
        "coord_names": list(coord_names),
        "coord_units": list(coord_units),
        "vel_names": list(vel_names),
        "acc_names": list(acc_names),
        "feature_names": feature_names,
        "weights": W_final,
        "library_terms": terms,
        "equations": discovered_equations,
        "selected_summary": {
            "active_terms": int(np.sum(np.abs(W_final) > 1e-12)),
            "val_rollout_nrmse": float(best["rollout_nrmse"]),
            "train_deriv_nrmse": float(best["train_deriv_nrmse"]),
            "physical_consistency_score": float(best["physical_consistency_score"]),
            "physical_checks": best["physical_checks"],
            "violations": best["violations"],
            "bounded": bool(best["bounded"]),
            "composite_score": float(best["composite_score"]),
            "validation_used": bool(has_val),
        },
        "smoothing": {
            k: v for k, v in smooth_info.items() if k not in ("Q_smooth", "V_smooth", "Q_ddot")
        },
        "inferred_priors": priors,
        "candidate_ranking": [
            {
                "active_terms": c["active_terms"],
                "rollout_nrmse": float(c["rollout_nrmse"]),
                "train_deriv_nrmse": float(c["train_deriv_nrmse"]),
                "physical_consistency_score": float(c["physical_consistency_score"]),
                "bounded": bool(c["bounded"]),
                "composite_score": float(c["composite_score"]),
                "equations": [eq["equation"] for eq in _format_equations_v2(acc_names, terms, c["W"])],
            }
            for c in evaluated[:6]
        ],
    }
