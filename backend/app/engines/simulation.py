"""Core Engine 2: Numerical Physics Simulation Engine (NumPy + SciPy).

Supports custom fixed-step RK4, symplectic Velocity Verlet, and SciPy
adaptive solvers (RK45, DOP853, Radau), alongside analytical solution
comparisons, energy/momentum evaluation, and numerical stability diagnostics.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp

from app.engines.systems import default_initial_conditions, default_parameters, get_system_spec


SUPPORTED_INTEGRATORS = ("rk4", "verlet", "rk45", "dop853", "radau")


def _merge_params(system_id: str, parameters: dict[str, float] | None) -> dict[str, float]:
    merged = default_parameters(system_id)
    if parameters:
        for k, v in parameters.items():
            if k in merged:
                merged[k] = float(v)
    return merged


def _merge_ic(system_id: str, initial_conditions: dict[str, float] | None) -> dict[str, float]:
    merged = default_initial_conditions(system_id)
    if initial_conditions:
        for k, v in initial_conditions.items():
            if k in merged:
                merged[k] = float(v)
    return merged


def _validate_positive_params(system_id: str, params: dict[str, float]) -> None:
    spec = get_system_spec(system_id)
    for p in spec.parameters:
        val = params[p.name]
        if p.min_val > 0 and val <= 0:
            raise ValueError(f"Parameter '{p.name}' must be strictly positive (got {val}).")
        if val < 0 and p.min_val >= 0:
            raise ValueError(f"Parameter '{p.name}' cannot be negative (got {val}).")


def build_rhs(system_id: str, params: dict[str, float]) -> Callable[[float, np.ndarray], np.ndarray]:
    """Return the first-order ODE right-hand side f(t, y) for the mechanical system."""
    if system_id == "projectile":
        m = params["m"]
        g = params["g"]
        c_drag = params["c_drag"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            _, _, vx, vy = y
            ax = -(c_drag / m) * vx
            ay = -g - (c_drag / m) * vy
            return np.array([vx, vy, ax, ay], dtype=float)

        return rhs

    if system_id == "spring_mass":
        m = params["m"]
        k = params["k"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            x, vx = y
            ax = -(k / m) * x
            return np.array([vx, ax], dtype=float)

        return rhs

    if system_id == "damped_spring_mass":
        m = params["m"]
        k = params["k"]
        c = params["c"]
        F0 = params["F0"]
        omega_d = params["omega_d"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            x, vx = y
            ax = (-k * x - c * vx + F0 * math.cos(omega_d * t)) / m
            return np.array([vx, ax], dtype=float)

        return rhs

    if system_id == "simple_pendulum":
        m = params["m"]
        l = params["l"]
        g = params["g"]
        b = params["b"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            theta, omega = y
            alpha = -(g / l) * math.sin(theta) - (b / (m * l * l)) * omega
            return np.array([omega, alpha], dtype=float)

        return rhs

    if system_id == "double_pendulum":
        m1 = params["m1"]
        m2 = params["m2"]
        l1 = params["l1"]
        l2 = params["l2"]
        g = params["g"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            th1, th2, w1, w2 = y
            delta = th1 - th2
            cos_d = math.cos(delta)
            sin_d = math.sin(delta)

            M11 = (m1 + m2) * l1 * l1
            M12 = m2 * l1 * l2 * cos_d
            M22 = m2 * l2 * l2
            det = M11 * M22 - M12 * M12

            f1 = -m2 * l1 * l2 * (w2 * w2) * sin_d - (m1 + m2) * g * l1 * math.sin(th1)
            f2 = m2 * l1 * l2 * (w1 * w1) * sin_d - m2 * g * l2 * math.sin(th2)

            a1 = (M22 * f1 - M12 * f2) / det
            a2 = (-M12 * f1 + M11 * f2) / det
            return np.array([w1, w2, a1, a2], dtype=float)

        return rhs

    if system_id == "rotating_rigid_body":
        I_val = params["I"]
        tau = params["tau"]
        b_rot = params["b_rot"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            _, omega = y
            alpha = (tau - b_rot * omega) / I_val
            return np.array([omega, alpha], dtype=float)

        return rhs

    if system_id == "euler_rigid_body":
        I1 = params["I1"]
        I2 = params["I2"]
        I3 = params["I3"]

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            wx, wy, wz = y
            wxd = ((I2 - I3) / I1) * wy * wz
            wyd = ((I3 - I1) / I2) * wz * wx
            wzd = ((I1 - I2) / I3) * wx * wy
            return np.array([wxd, wyd, wzd], dtype=float)

        return rhs

    raise ValueError(f"Unsupported system_id: {system_id}")


def _state_names_and_y0(system_id: str, ic: dict[str, float]) -> tuple[list[str], np.ndarray]:
    if system_id == "projectile":
        names = ["x", "y", "vx", "vy"]
    elif system_id in ("spring_mass", "damped_spring_mass"):
        names = ["x", "vx"]
    elif system_id in ("simple_pendulum", "rotating_rigid_body"):
        names = ["theta", "omega"]
    elif system_id == "double_pendulum":
        names = ["theta1", "theta2", "omega1", "omega2"]
    elif system_id == "euler_rigid_body":
        names = ["wx", "wy", "wz"]
    else:
        raise ValueError(f"Unsupported system_id: {system_id}")
    return names, np.array([ic[n] for n in names], dtype=float)


def _integrate_rk4(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t_grid: np.ndarray,
    y0: np.ndarray,
) -> np.ndarray:
    n = len(t_grid)
    states = np.zeros((n, len(y0)), dtype=float)
    states[0] = y0
    y = y0.copy()
    for i in range(n - 1):
        t = float(t_grid[i])
        dt = float(t_grid[i + 1] - t_grid[i])
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = rhs(t + dt, y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(y)):
            raise FloatingPointError("RK4 integration diverged to non-finite values. Reduce dt.")
        states[i + 1] = y
    return states


def _integrate_verlet(
    system_id: str,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t_grid: np.ndarray,
    y0: np.ndarray,
) -> np.ndarray:
    """Symplectic Velocity Verlet for second-order systems (falls back to RK4 for 3D Euler)."""
    spec = get_system_spec(system_id)
    if spec.supports_3d_euler:
        return _integrate_rk4(rhs, t_grid, y0)

    dof = spec.dof
    n = len(t_grid)
    states = np.zeros((n, len(y0)), dtype=float)
    states[0] = y0
    y = y0.copy()
    acc = rhs(float(t_grid[0]), y)[dof:]

    for i in range(n - 1):
        t = float(t_grid[i])
        dt = float(t_grid[i + 1] - t_grid[i])
        q_next = y[:dof] + y[dof:] * dt + 0.5 * acc * (dt * dt)
        # Half-step velocity prediction handles velocity-dependent forces cleanly
        v_pred = y[dof:] + 0.5 * acc * dt
        y_pred = np.concatenate([q_next, v_pred])
        acc_next = rhs(t + dt, y_pred)[dof:]
        v_next = y[dof:] + 0.5 * (acc + acc_next) * dt
        y = np.concatenate([q_next, v_next])
        acc = rhs(t + dt, y)[dof:]
        if not np.all(np.isfinite(y)):
            raise FloatingPointError("Velocity Verlet integration diverged.")
        states[i + 1] = y
    return states


def _integrate_scipy(
    method: str,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t_grid: np.ndarray,
    y0: np.ndarray,
) -> np.ndarray:
    method_map = {"rk45": "RK45", "dop853": "DOP853", "radau": "Radau"}
    scipy_method = method_map[method]
    rtol = 1e-10 if method == "dop853" else 1e-8
    atol = 1e-12 if method == "dop853" else 1e-10
    sol = solve_ivp(
        rhs,
        (float(t_grid[0]), float(t_grid[-1])),
        y0,
        method=scipy_method,
        t_eval=t_grid,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"SciPy {scipy_method} solver failed: {sol.message}")
    return sol.y.T


def compute_analytical_solution(
    system_id: str,
    t: np.ndarray,
    params: dict[str, float],
    ic: dict[str, float],
) -> dict[str, Any] | None:
    """Compute exact analytical solution (or small-angle linear reference) where applicable."""
    if system_id == "projectile":
        m, g, c_drag = params["m"], params["g"], params["c_drag"]
        x0, y0, vx0, vy0 = ic["x0" if "x0" in ic else "x"], ic["y0" if "y0" in ic else "y"], ic["vx"], ic["vy"]
        if c_drag == 0.0:
            x = x0 + vx0 * t
            y = y0 + vy0 * t - 0.5 * g * (t**2)
            vx = np.full_like(t, vx0)
            vy = vy0 - g * t
        else:
            gamma = c_drag / m
            exp_term = np.exp(-gamma * t)
            x = x0 + (vx0 / gamma) * (1.0 - exp_term)
            y = y0 - (g / gamma) * t + ((vy0 + g / gamma) / gamma) * (1.0 - exp_term)
            vx = vx0 * exp_term
            vy = (vy0 + g / gamma) * exp_term - g / gamma
        return {
            "available": True,
            "is_linear_approximation": False,
            "label": "Exact Analytical Solution",
            "series": {"x": x, "y": y, "vx": vx, "vy": vy},
            "primary_coord": "y",
        }

    if system_id == "spring_mass":
        m, k = params["m"], params["k"]
        x0, v0 = ic["x"], ic["vx"]
        w0 = math.sqrt(k / m)
        x = x0 * np.cos(w0 * t) + (v0 / w0) * np.sin(w0 * t)
        vx = -x0 * w0 * np.sin(w0 * t) + v0 * np.cos(w0 * t)
        return {
            "available": True,
            "is_linear_approximation": False,
            "label": "Exact Simple Harmonic Solution",
            "series": {"x": x, "vx": vx},
            "primary_coord": "x",
        }

    if system_id == "damped_spring_mass":
        m, k, c, F0, wd = params["m"], params["k"], params["c"], params["F0"], params["omega_d"]
        x0, v0 = ic["x"], ic["vx"]
        w0 = math.sqrt(k / m)
        zeta = c / (2.0 * math.sqrt(m * k))

        # Particular forced solution xp(t)
        if F0 == 0.0:
            xp = np.zeros_like(t)
            vp = np.zeros_like(t)
            xp0, vp0 = 0.0, 0.0
        else:
            denom = (k - m * wd * wd) ** 2 + (c * wd) ** 2
            if denom < 1e-12:
                # Undamped exact resonance: xp = (F0 / (2*m*w0)) * t * sin(w0*t)
                amp = F0 / (2.0 * m * w0)
                xp = amp * t * np.sin(w0 * t)
                vp = amp * (np.sin(w0 * t) + w0 * t * np.cos(w0 * t))
                xp0, vp0 = 0.0, 0.0
            else:
                A = F0 * (k - m * wd * wd) / denom
                B = F0 * (c * wd) / denom
                xp = A * np.cos(wd * t) + B * np.sin(wd * t)
                vp = -A * wd * np.sin(wd * t) + B * wd * np.cos(wd * t)
                xp0 = A
                vp0 = B * wd

        # Homogeneous solution matching x_h(0) = x0 - xp0, v_h(0) = v0 - vp0
        xh0 = x0 - xp0
        vh0 = v0 - vp0
        gamma = c / (2.0 * m)
        if abs(zeta - 1.0) < 1e-9:
            c1 = xh0
            c2 = vh0 + gamma * xh0
            exp_t = np.exp(-gamma * t)
            xh = (c1 + c2 * t) * exp_t
            vh = (c2 - gamma * (c1 + c2 * t)) * exp_t
        elif zeta < 1.0:
            wd_nat = w0 * math.sqrt(max(1e-15, 1.0 - zeta * zeta))
            c1 = xh0
            c2 = (vh0 + gamma * xh0) / wd_nat
            exp_t = np.exp(-gamma * t)
            xh = exp_t * (c1 * np.cos(wd_nat * t) + c2 * np.sin(wd_nat * t))
            vh = exp_t * (
                (-gamma * c1 + wd_nat * c2) * np.cos(wd_nat * t)
                + (-gamma * c2 - wd_nat * c1) * np.sin(wd_nat * t)
            )
        else:
            disc = math.sqrt(gamma * gamma - w0 * w0)
            r1 = -gamma + disc
            r2 = -gamma - disc
            c1 = (vh0 - r2 * xh0) / (r1 - r2)
            c2 = xh0 - c1
            xh = c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)
            vh = c1 * r1 * np.exp(r1 * t) + c2 * r2 * np.exp(r2 * t)

        return {
            "available": True,
            "is_linear_approximation": False,
            "label": "Exact Damped/Forced Analytical Solution",
            "series": {"x": xh + xp, "vx": vh + vp},
            "primary_coord": "x",
        }

    if system_id == "simple_pendulum":
        m, l, g, b = params["m"], params["l"], params["g"], params["b"]
        th0, w_init = ic["theta"], ic["omega"]
        w0 = math.sqrt(g / l)
        gamma = b / (2.0 * m * l * l)
        if gamma == 0.0:
            th = th0 * np.cos(w0 * t) + (w_init / w0) * np.sin(w0 * t)
            om = -th0 * w0 * np.sin(w0 * t) + w_init * np.cos(w0 * t)
        elif gamma < w0:
            wd = math.sqrt(w0 * w0 - gamma * gamma)
            c1 = th0
            c2 = (w_init + gamma * th0) / wd
            exp_t = np.exp(-gamma * t)
            th = exp_t * (c1 * np.cos(wd * t) + c2 * np.sin(wd * t))
            om = exp_t * (
                (-gamma * c1 + wd * c2) * np.cos(wd * t)
                + (-gamma * c2 - wd * c1) * np.sin(wd * t)
            )
        else:
            return None
        return {
            "available": True,
            "is_linear_approximation": True,
            "label": "Small-Angle Linearized Analytical Reference (sin(theta) ~ theta)",
            "series": {"theta": th, "omega": om},
            "primary_coord": "theta",
        }

    if system_id == "rotating_rigid_body":
        I_val, tau, b_rot = params["I"], params["tau"], params["b_rot"]
        th0, w0 = ic["theta"], ic["omega"]
        if b_rot == 0.0:
            alpha = tau / I_val
            om = w0 + alpha * t
            th = th0 + w0 * t + 0.5 * alpha * (t**2)
        else:
            rate = b_rot / I_val
            w_ss = tau / b_rot
            exp_t = np.exp(-rate * t)
            om = w_ss + (w0 - w_ss) * exp_t
            th = th0 + w_ss * t + ((w0 - w_ss) / rate) * (1.0 - exp_t)
        return {
            "available": True,
            "is_linear_approximation": False,
            "label": "Exact Rotational Analytical Solution",
            "series": {"theta": th, "omega": om},
            "primary_coord": "theta",
        }

    return None


def _compute_energetics_and_momenta(
    system_id: str,
    t: np.ndarray,
    states: np.ndarray,
    accels: np.ndarray,
    params: dict[str, float],
) -> dict[str, Any]:
    """Compute exact kinetic energy, potential energy, total energy, work, and momenta."""
    n = len(t)
    T = np.zeros(n, dtype=float)
    V = np.zeros(n, dtype=float)
    p_noncons = np.zeros(n, dtype=float)
    linear_momentum: dict[str, np.ndarray] = {}
    angular_momentum: dict[str, np.ndarray] = {}
    cartesian: dict[str, np.ndarray] = {}

    if system_id == "projectile":
        m, g, c_drag = params["m"], params["g"], params["c_drag"]
        x, y, vx, vy = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
        T = 0.5 * m * (vx**2 + vy**2)
        V = m * g * y
        p_noncons = -c_drag * (vx**2 + vy**2)
        linear_momentum = {"px": m * vx, "py": m * vy}
        angular_momentum = {"Lz": m * (x * vy - y * vx)}
        cartesian = {"x": x, "y": y}

    elif system_id == "spring_mass":
        m, k = params["m"], params["k"]
        x, vx = states[:, 0], states[:, 1]
        T = 0.5 * m * (vx**2)
        V = 0.5 * k * (x**2)
        linear_momentum = {"px": m * vx}
        cartesian = {"x": x, "y": np.zeros(n, dtype=float)}

    elif system_id == "damped_spring_mass":
        m, k, c, F0, wd = params["m"], params["k"], params["c"], params["F0"], params["omega_d"]
        x, vx = states[:, 0], states[:, 1]
        T = 0.5 * m * (vx**2)
        V = 0.5 * k * (x**2)
        p_noncons = (-c * vx + F0 * np.cos(wd * t)) * vx
        linear_momentum = {"px": m * vx}
        cartesian = {"x": x, "y": np.zeros(n, dtype=float)}

    elif system_id == "simple_pendulum":
        m, l, g, b = params["m"], params["l"], params["g"], params["b"]
        th, om = states[:, 0], states[:, 1]
        T = 0.5 * m * (l**2) * (om**2)
        V = m * g * l * (1.0 - np.cos(th))
        p_noncons = -b * (om**2)
        angular_momentum = {"Lz": m * (l**2) * om}
        cartesian = {"x": l * np.sin(th), "y": -l * np.cos(th)}

    elif system_id == "double_pendulum":
        m1, m2, l1, l2, g = params["m1"], params["m2"], params["l1"], params["l2"], params["g"]
        th1, th2, w1, w2 = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
        cos_d = np.cos(th1 - th2)
        T = 0.5 * m1 * (l1**2) * (w1**2) + 0.5 * m2 * (
            (l1**2) * (w1**2) + (l2**2) * (w2**2) + 2.0 * l1 * l2 * w1 * w2 * cos_d
        )
        V = (m1 + m2) * g * l1 * (1.0 - np.cos(th1)) + m2 * g * l2 * (1.0 - np.cos(th2))
        x1 = l1 * np.sin(th1)
        y1 = -l1 * np.cos(th1)
        x2 = x1 + l2 * np.sin(th2)
        y2 = y1 - l2 * np.cos(th2)
        vx1 = l1 * w1 * np.cos(th1)
        vy1 = l1 * w1 * np.sin(th1)
        vx2 = vx1 + l2 * w2 * np.cos(th2)
        vy2 = vy1 + l2 * w2 * np.sin(th2)
        Lz = m1 * (x1 * vy1 - y1 * vx1) + m2 * (x2 * vy2 - y2 * vx2)
        angular_momentum = {"Lz": Lz}
        cartesian = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    elif system_id == "rotating_rigid_body":
        I_val, tau, b_rot = params["I"], params["tau"], params["b_rot"]
        th, om = states[:, 0], states[:, 1]
        T = 0.5 * I_val * (om**2)
        V = np.zeros(n, dtype=float)
        p_noncons = (tau - b_rot * om) * om
        angular_momentum = {"Lz": I_val * om}
        cartesian = {"x": np.cos(th), "y": np.sin(th)}

    elif system_id == "euler_rigid_body":
        I1, I2, I3 = params["I1"], params["I2"], params["I3"]
        wx, wy, wz = states[:, 0], states[:, 1], states[:, 2]
        T = 0.5 * (I1 * (wx**2) + I2 * (wy**2) + I3 * (wz**2))
        V = np.zeros(n, dtype=float)
        Lx, Ly, Lz = I1 * wx, I2 * wy, I3 * wz
        L_mag = np.sqrt(Lx**2 + Ly**2 + Lz**2)
        angular_momentum = {"Lx": Lx, "Ly": Ly, "Lz": Lz, "L_mag": L_mag}

    E_total = T + V
    W_nc = np.zeros(n, dtype=float)
    if n > 1:
        W_nc[1:] = cumulative_trapezoid(p_noncons, t)

    return {
        "kinetic_energy": T,
        "potential_energy": V,
        "total_energy": E_total,
        "non_conservative_power": p_noncons,
        "non_conservative_work": W_nc,
        "linear_momentum": linear_momentum,
        "angular_momentum": angular_momentum,
        "cartesian": cartesian,
    }


def _evaluate_stability_and_convergence(
    system_id: str,
    integrator: str,
    t_grid: np.ndarray,
    states: np.ndarray,
    y0: np.ndarray,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    params: dict[str, float],
) -> dict[str, Any]:
    """Perform explicit stability checks and numerical convergence check against refined solver."""
    dt = float(t_grid[1] - t_grid[0]) if len(t_grid) > 1 else 0.01

    # Estimate characteristic angular frequency scale
    omega_char = 0.0
    if system_id in ("spring_mass", "damped_spring_mass"):
        omega_char = math.sqrt(params["k"] / params["m"])
        if system_id == "damped_spring_mass":
            omega_char = max(omega_char, params["omega_d"])
    elif system_id == "simple_pendulum":
        omega_char = math.sqrt(params["g"] / params["l"])
    elif system_id == "double_pendulum":
        omega_char = math.sqrt(params["g"] / min(params["l1"], params["l2"])) * 2.0
    elif system_id == "rotating_rigid_body":
        omega_char = params["b_rot"] / params["I"]
    elif system_id == "euler_rigid_body":
        omega_char = float(np.linalg.norm(y0))

    stability_number = omega_char * dt
    # Compare against high-order DOP853 reference (rtol=1e-11, atol=1e-13)
    ref_sol = solve_ivp(
        rhs,
        (float(t_grid[0]), float(t_grid[-1])),
        y0,
        method="DOP853",
        t_eval=t_grid,
        rtol=1e-11,
        atol=1e-13,
    )
    ref_states = ref_sol.y.T
    diff = states - ref_states
    max_ref_err = float(np.max(np.abs(diff)))
    rmse_ref = float(np.sqrt(np.mean(diff**2)))

    # Also evaluate half-step convergence for fixed-step integrators
    half_step_err = max_ref_err
    if integrator in ("rk4", "verlet") and len(t_grid) > 2:
        t_half = np.linspace(float(t_grid[0]), float(t_grid[-1]), 2 * len(t_grid) - 1)
        if integrator == "rk4":
            s_half = _integrate_rk4(rhs, t_half, y0)[::2]
        else:
            s_half = _integrate_verlet(system_id, rhs, t_half, y0)[::2]
        half_step_err = float(np.max(np.abs(states - s_half)))

    warnings: list[str] = []
    status = "stable"
    if integrator == "rk4" and stability_number > 2.5:
        status = "unstable_risk"
        warnings.append(f"omega*dt = {stability_number:.3f} approaches RK4 imaginary stability boundary (~2.785). Reduce dt.")
    elif stability_number > 0.5 and integrator in ("rk4", "verlet"):
        status = "caution"
        warnings.append(f"omega*dt = {stability_number:.3f} is moderately coarse; consider dt <= {0.2 / max(omega_char, 1e-6):.4f} s.")
    if max_ref_err > 1e-2:
        status = "caution" if status == "stable" else status
        warnings.append(f"Discretization error vs DOP853 reference reached {max_ref_err:.3e}.")

    return {
        "status": status,
        "dt": dt,
        "characteristic_frequency_rad_s": omega_char,
        "dimensionless_step_omega_dt": stability_number,
        "max_error_vs_dop853_ref": max_ref_err,
        "rmse_vs_dop853_ref": rmse_ref,
        "step_halving_max_diff": half_step_err,
        "warnings": warnings,
    }


def run_simulation(
    system_id: str,
    parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    t_end: float | None = None,
    dt: float | None = None,
    integrator: str = "rk4",
    stop_at_ground: bool = False,
) -> dict[str, Any]:
    """Execute numerical physics simulation for a specified mechanical system."""
    spec = get_system_spec(system_id)
    integrator_key = integrator.lower().strip()
    if integrator_key not in SUPPORTED_INTEGRATORS:
        raise ValueError(f"Unsupported integrator '{integrator}'. Choose from {SUPPORTED_INTEGRATORS}.")

    params = _merge_params(system_id, parameters)
    _validate_positive_params(system_id, params)
    ic = _merge_ic(system_id, initial_conditions)

    duration = float(t_end if t_end is not None else spec.default_duration)
    step = float(dt if dt is not None else spec.default_dt)
    if duration <= 0 or step <= 0:
        raise ValueError("Simulation duration t_end and time step dt must be strictly positive.")
    n_steps = max(2, int(round(duration / step)) + 1)
    if n_steps > 25000:
        raise ValueError("Requested grid exceeds 25,000 points; increase dt or shorten t_end.")

    t_grid = np.linspace(0.0, duration, n_steps)
    state_names, y0 = _state_names_and_y0(system_id, ic)
    rhs = build_rhs(system_id, params)

    if integrator_key == "rk4":
        states = _integrate_rk4(rhs, t_grid, y0)
    elif integrator_key == "verlet":
        states = _integrate_verlet(system_id, rhs, t_grid, y0)
    else:
        states = _integrate_scipy(integrator_key, rhs, t_grid, y0)

    # Optionally truncate projectile when hitting ground y < 0 after launch
    if system_id == "projectile" and stop_at_ground:
        y_vals = states[:, 1]
        hit_indices = np.where((np.arange(len(y_vals)) > 1) & (y_vals < 0.0))[0]
        if len(hit_indices) > 0:
            end_idx = int(hit_indices[0]) + 1
            t_grid = t_grid[:end_idx]
            states = states[:end_idx]

    # Exact RHS derivatives at every trajectory sample
    derivs = np.array([rhs(float(t_grid[i]), states[i]) for i in range(len(t_grid))], dtype=float)
    state_dict: dict[str, list[float]] = {
        name: states[:, idx].tolist() for idx, name in enumerate(state_names)
    }

    acc_names = [c.acc_name for c in spec.coordinates]
    dof_offset = 0 if spec.supports_3d_euler else spec.dof
    accel_dict: dict[str, list[float]] = {
        acc_names[i]: derivs[:, dof_offset + i].tolist() for i in range(len(acc_names))
    }

    energetics = _compute_energetics_and_momenta(system_id, t_grid, states, derivs, params)

    # Analytical comparison
    analytical_info = compute_analytical_solution(system_id, t_grid, params, ic)
    analytical_payload: dict[str, Any] = {"available": False}
    if analytical_info is not None:
        errors: dict[str, dict[str, float]] = {}
        series_out: dict[str, list[float]] = {}
        for var_name, ana_arr in analytical_info["series"].items():
            series_out[var_name] = ana_arr.tolist()
            if var_name in state_dict:
                num_arr = np.asarray(state_dict[var_name], dtype=float)
                diff = num_arr - ana_arr
                norm_ana = float(np.linalg.norm(ana_arr))
                rel_l2 = float(np.linalg.norm(diff) / norm_ana) if norm_ana > 1e-12 else float(np.linalg.norm(diff))
                errors[var_name] = {
                    "max_abs_error": float(np.max(np.abs(diff))),
                    "rmse": float(np.sqrt(np.mean(diff**2))),
                    "final_abs_error": float(abs(diff[-1])),
                    "relative_l2_error": rel_l2,
                }
        analytical_payload = {
            "available": True,
            "is_linear_approximation": analytical_info["is_linear_approximation"],
            "label": analytical_info["label"],
            "series": series_out,
            "errors": errors,
        }

    stability = _evaluate_stability_and_convergence(
        system_id, integrator_key, t_grid, states, y0, rhs, params
    )

    E = energetics["total_energy"]
    E0 = float(E[0])
    E_drift = float(np.max(np.abs(E - E0)))
    E_rel_drift = float(E_drift / max(abs(E0), 1e-9))

    return {
        "system_id": system_id,
        "system_name": spec.name,
        "integrator": integrator_key,
        "parameters": params,
        "initial_conditions": ic,
        "time": t_grid.tolist(),
        "dt": step,
        "duration": float(t_grid[-1]),
        "num_points": int(len(t_grid)),
        "states": state_dict,
        "accelerations": accel_dict,
        "cartesian": {k: v.tolist() for k, v in energetics["cartesian"].items()},
        "energy": {
            "kinetic": energetics["kinetic_energy"].tolist(),
            "potential": energetics["potential_energy"].tolist(),
            "total": E.tolist(),
            "non_conservative_power": energetics["non_conservative_power"].tolist(),
            "non_conservative_work": energetics["non_conservative_work"].tolist(),
            "initial_energy": E0,
            "final_energy": float(E[-1]),
            "max_abs_drift": E_drift,
            "max_rel_drift": E_rel_drift,
        },
        "momentum": {
            "linear": {k: v.tolist() for k, v in energetics["linear_momentum"].items()},
            "angular": {k: v.tolist() for k, v in energetics["angular_momentum"].items()},
        },
        "analytical_comparison": analytical_payload,
        "stability": stability,
    }


def compute_rk4_step_trace(
    system_id: str,
    parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    dt: float = 0.05,
    n_steps: int = 25,
) -> dict[str, Any]:
    """Compute step-by-step RK4 stage evaluations (k1, k2, k3, k4) against DOP853 reference."""
    spec = get_system_spec(system_id)
    params = _merge_params(system_id, parameters)
    _validate_positive_params(system_id, params)
    ic = _merge_ic(system_id, initial_conditions)
    step = float(dt)
    if step <= 0:
        raise ValueError("Time step dt must be strictly positive.")
    n_steps = max(1, min(int(n_steps), 120))

    state_names, y0 = _state_names_and_y0(system_id, ic)
    rhs = build_rhs(system_id, params)

    t_grid = np.linspace(0.0, n_steps * step, n_steps + 1)
    ref_sol = solve_ivp(
        rhs,
        (0.0, float(t_grid[-1])),
        y0,
        method="DOP853",
        t_eval=t_grid,
        rtol=1e-11,
        atol=1e-13,
    )
    ref_states = ref_sol.y.T

    # Build first-order z-transformation mappings dynamically
    z_mapping: list[dict[str, str]] = []
    for idx, s_name in enumerate(state_names):
        z_mapping.append({
            "z_var": f"z_{idx + 1}",
            "state_var": s_name,
            "role": "position" if (not spec.supports_3d_euler and idx < spec.dof) else "velocity_or_rate",
        })

    steps_trace: list[dict[str, Any]] = []
    y = y0.copy()
    for n in range(n_steps):
        t_n = float(t_grid[n])
        k1 = rhs(t_n, y)
        y_mid1 = y + 0.5 * step * k1
        k2 = rhs(t_n + 0.5 * step, y_mid1)
        y_mid2 = y + 0.5 * step * k2
        k3 = rhs(t_n + 0.5 * step, y_mid2)
        y_end = y + step * k3
        k4 = rhs(t_n + step, y_end)
        weighted_slope = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        y_next = y + step * weighted_slope

        y_ref = ref_states[n + 1] if n + 1 < len(ref_states) else y_next
        err_vec = np.abs(y_next - y_ref)

        steps_trace.append({
            "step": n,
            "t_n": t_n,
            "t_next": t_n + step,
            "h": step,
            "y_n": {name: float(y[i]) for i, name in enumerate(state_names)},
            "k1": {name: float(k1[i]) for i, name in enumerate(state_names)},
            "y_mid1": {name: float(y_mid1[i]) for i, name in enumerate(state_names)},
            "k2": {name: float(k2[i]) for i, name in enumerate(state_names)},
            "y_mid2": {name: float(y_mid2[i]) for i, name in enumerate(state_names)},
            "k3": {name: float(k3[i]) for i, name in enumerate(state_names)},
            "y_end": {name: float(y_end[i]) for i, name in enumerate(state_names)},
            "k4": {name: float(k4[i]) for i, name in enumerate(state_names)},
            "weighted_slope": {name: float(weighted_slope[i]) for i, name in enumerate(state_names)},
            "y_next": {name: float(y_next[i]) for i, name in enumerate(state_names)},
            "y_ref": {name: float(y_ref[i]) for i, name in enumerate(state_names)},
            "abs_error_l2": float(np.linalg.norm(err_vec)),
        })
        y = y_next

    return {
        "system_id": system_id,
        "system_name": spec.name,
        "parameters": params,
        "initial_conditions": ic,
        "state_names": state_names,
        "dt": step,
        "n_steps": n_steps,
        "z_mapping": z_mapping,
        "steps": steps_trace,
    }


_SOLVER_NOTES: dict[str, dict[str, str]] = {
    "rk4": {
        "label": "RK4 (Fixed-Step Classic)",
        "order": "4th-order explicit",
        "suitability": "Accurate fixed-step general baseline for smooth non-stiff ODEs; slight secular energy drift over very long conservative horizons.",
    },
    "verlet": {
        "label": "Velocity Verlet (Symplectic)",
        "order": "2nd-order symplectic",
        "suitability": "Preserves phase-space volume and bounds long-term energy oscillation in conservative Hamiltonian mechanics.",
    },
    "rk45": {
        "label": "RK45 (Dormand-Prince 4/5)",
        "order": "Adaptive 5th(4th) explicit",
        "suitability": "Adaptive step-size control ideal for non-stiff trajectories with varying curvature.",
    },
    "dop853": {
        "label": "DOP853 (8th-Order Adaptive)",
        "order": "Adaptive 8th(5,3) explicit",
        "suitability": "High-precision benchmark reference solver for smooth chaotic/multibody systems such as the double pendulum.",
    },
    "radau": {
        "label": "Radau IIA (Implicit)",
        "order": "5th-order L-stable implicit",
        "suitability": "Implicit Newton solver suited to stiff mechanical/damped regimes where explicit solvers face stability limits.",
    },
}


def compare_numerical_solvers(
    system_id: str,
    parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    t_end: float | None = None,
    dt: float | None = None,
    integrators: list[str] | None = None,
) -> dict[str, Any]:
    """Compare numerical solvers under identical initial conditions, parameters, and time grid."""
    chosen = [m.lower().strip() for m in (integrators or list(SUPPORTED_INTEGRATORS)) if m.lower().strip() in SUPPORTED_INTEGRATORS]
    if not chosen:
        chosen = list(SUPPORTED_INTEGRATORS)

    spec = get_system_spec(system_id)
    results: list[dict[str, Any]] = []
    time_axis: list[float] = []
    primary_key = spec.coordinates[0].name if not spec.supports_3d_euler else "wx"

    for method in chosen:
        t_start = time.perf_counter()
        sim = run_simulation(
            system_id=system_id,
            parameters=parameters,
            initial_conditions=initial_conditions,
            t_end=t_end,
            dt=dt,
            integrator=method,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        if not time_axis:
            time_axis = sim["time"]

        ana = sim["analytical_comparison"]
        ana_rmse = None
        if ana.get("available") and ana.get("errors"):
            first_err = ana["errors"].get(primary_key) or next(iter(ana["errors"].values()), None)
            if first_err:
                ana_rmse = float(first_err["rmse"])

        info = _SOLVER_NOTES[method]
        results.append({
            "integrator": method,
            "label": info["label"],
            "order": info["order"],
            "suitability": info["suitability"],
            "elapsed_ms": float(elapsed_ms),
            "rmse_vs_dop853": float(sim["stability"]["rmse_vs_dop853_ref"]),
            "max_error_vs_dop853": float(sim["stability"]["max_error_vs_dop853_ref"]),
            "max_rel_energy_drift": float(sim["energy"]["max_rel_drift"]),
            "analytical_rmse": ana_rmse,
            "stability_status": sim["stability"]["status"],
            "primary_series": sim["states"].get(primary_key, []),
            "total_energy": sim["energy"]["total"],
        })

    return {
        "system_id": system_id,
        "system_name": spec.name,
        "primary_coord": primary_key,
        "time": time_axis,
        "dt": float(dt if dt is not None else spec.default_dt),
        "duration": float(time_axis[-1]) if time_axis else float(t_end or spec.default_duration),
        "comparisons": results,
    }
