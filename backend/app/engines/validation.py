"""Physics Validation Engine for DYNAMIQ.

Performs independent scientific verification of simulations, symbolic
derivations, and AI-discovered models:
  - Conservation of mechanical energy (and Work-Energy theorem for non-conservative systems)
  - Conservation of linear momentum (and Impulse-Momentum balance)
  - Conservation of angular momentum (where torque-free assumptions hold)
  - Dimensional consistency analysis
  - Governing ODE differential equation residual checks
  - Numerical integration error and AI prediction accuracy checks
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid

from app.engines.simulation import build_rhs, run_simulation
from app.engines.systems import get_system_spec


# Physical dimension exponent tuples: (Mass M, Length L, Time T)
_UNIT_DIMS: dict[str, tuple[int, int, int]] = {
    "m": (1, 0, 0),
    "m1": (1, 0, 0),
    "m2": (1, 0, 0),
    "g": (0, 1, -2),
    "c_drag": (1, 0, -1),
    "k": (1, 0, -2),
    "c": (1, 0, -1),
    "F0": (1, 1, -2),
    "omega_d": (0, 0, -1),
    "l": (0, 1, 0),
    "l1": (0, 1, 0),
    "l2": (0, 1, 0),
    "b": (1, 2, -1),
    "I": (1, 2, 0),
    "I1": (1, 2, 0),
    "I2": (1, 2, 0),
    "I3": (1, 2, 0),
    "tau": (1, 2, -2),
    "b_rot": (1, 2, -1),
    "x": (0, 1, 0),
    "y": (0, 1, 0),
    "vx": (0, 1, -1),
    "vy": (0, 1, -1),
    "ax": (0, 1, -2),
    "ay": (0, 1, -2),
    "theta": (0, 0, 0),
    "theta1": (0, 0, 0),
    "theta2": (0, 0, 0),
    "omega": (0, 0, -1),
    "omega1": (0, 0, -1),
    "omega2": (0, 0, -1),
    "alpha": (0, 0, -2),
    "alpha1": (0, 0, -2),
    "alpha2": (0, 0, -2),
    "wx": (0, 0, -1),
    "wy": (0, 0, -1),
    "wz": (0, 0, -1),
    "wx_dot": (0, 0, -2),
    "wy_dot": (0, 0, -2),
    "wz_dot": (0, 0, -2),
}


def _dim_add(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _dim_sub(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _fmt_dim(d: tuple[int, int, int]) -> str:
    parts = []
    for sym, exp in zip(("M", "L", "T"), d):
        if exp == 1:
            parts.append(sym)
        elif exp != 0:
            parts.append(f"{sym}^{exp}")
    return " ".join(parts) if parts else "dimensionless"


def check_dimensional_consistency(system_id: str) -> dict[str, Any]:
    """Verify dimensional homogeneity of every term in the system's governing equations."""
    checks: list[dict[str, Any]] = []
    if system_id == "projectile":
        lhs_x = _UNIT_DIMS["ax"]
        rhs_x = _dim_add(_dim_sub(_UNIT_DIMS["c_drag"], _UNIT_DIMS["m"]), _UNIT_DIMS["vx"])
        lhs_y = _UNIT_DIMS["ay"]
        rhs_y1 = _UNIT_DIMS["g"]
        rhs_y2 = _dim_add(_dim_sub(_UNIT_DIMS["c_drag"], _UNIT_DIMS["m"]), _UNIT_DIMS["vy"])
        checks.append({"equation": "x_ddot = -(c_drag/m)*x_dot", "lhs_dim": _fmt_dim(lhs_x), "rhs_dims": [_fmt_dim(rhs_x)], "consistent": lhs_x == rhs_x})
        checks.append({"equation": "y_ddot = -g - (c_drag/m)*y_dot", "lhs_dim": _fmt_dim(lhs_y), "rhs_dims": [_fmt_dim(rhs_y1), _fmt_dim(rhs_y2)], "consistent": lhs_y == rhs_y1 == rhs_y2})
    elif system_id == "spring_mass":
        lhs = _UNIT_DIMS["ax"]
        rhs = _dim_add(_dim_sub(_UNIT_DIMS["k"], _UNIT_DIMS["m"]), _UNIT_DIMS["x"])
        checks.append({"equation": "x_ddot = -(k/m)*x", "lhs_dim": _fmt_dim(lhs), "rhs_dims": [_fmt_dim(rhs)], "consistent": lhs == rhs})
    elif system_id == "damped_spring_mass":
        lhs = _UNIT_DIMS["ax"]
        r1 = _dim_add(_dim_sub(_UNIT_DIMS["k"], _UNIT_DIMS["m"]), _UNIT_DIMS["x"])
        r2 = _dim_add(_dim_sub(_UNIT_DIMS["c"], _UNIT_DIMS["m"]), _UNIT_DIMS["vx"])
        r3 = _dim_sub(_UNIT_DIMS["F0"], _UNIT_DIMS["m"])
        checks.append({"equation": "x_ddot = -(k/m)*x - (c/m)*x_dot + (F0/m)*cos(omega_d*t)", "lhs_dim": _fmt_dim(lhs), "rhs_dims": [_fmt_dim(r1), _fmt_dim(r2), _fmt_dim(r3)], "consistent": lhs == r1 == r2 == r3})
    elif system_id == "simple_pendulum":
        lhs = _UNIT_DIMS["alpha"]
        r1 = _dim_sub(_UNIT_DIMS["g"], _UNIT_DIMS["l"])
        r2 = _dim_add(_dim_sub(_UNIT_DIMS["b"], _dim_add(_UNIT_DIMS["m"], _dim_add(_UNIT_DIMS["l"], _UNIT_DIMS["l"]))), _UNIT_DIMS["omega"])
        checks.append({"equation": "theta_ddot = -(g/l)*sin(theta) - (b/(m*l^2))*theta_dot", "lhs_dim": _fmt_dim(lhs), "rhs_dims": [_fmt_dim(r1), _fmt_dim(r2)], "consistent": lhs == r1 == r2})
    elif system_id == "double_pendulum":
        lhs_tau = (1, 2, -2)  # torque dimension M L^2 T^-2
        inertia_acc = _dim_add(_dim_add(_UNIT_DIMS["m1"], _dim_add(_UNIT_DIMS["l1"], _UNIT_DIMS["l1"])), _UNIT_DIMS["alpha1"])
        grav_tau = _dim_add(_UNIT_DIMS["m1"], _dim_add(_UNIT_DIMS["g"], _UNIT_DIMS["l1"]))
        centrifugal_tau = _dim_add(_UNIT_DIMS["m2"], _dim_add(_UNIT_DIMS["l1"], _dim_add(_UNIT_DIMS["l2"], _dim_add(_UNIT_DIMS["omega1"], _UNIT_DIMS["omega2"]))))
        checks.append({"equation": "M(q)*q_ddot + C(q,q_dot)*q_dot + G(q) = 0", "lhs_dim": _fmt_dim(lhs_tau), "rhs_dims": [_fmt_dim(inertia_acc), _fmt_dim(centrifugal_tau), _fmt_dim(grav_tau)], "consistent": lhs_tau == inertia_acc == centrifugal_tau == grav_tau})
    elif system_id == "rotating_rigid_body":
        lhs = _UNIT_DIMS["alpha"]
        r1 = _dim_sub(_UNIT_DIMS["tau"], _UNIT_DIMS["I"])
        r2 = _dim_add(_dim_sub(_UNIT_DIMS["b_rot"], _UNIT_DIMS["I"]), _UNIT_DIMS["omega"])
        checks.append({"equation": "theta_ddot = tau/I - (b_rot/I)*theta_dot", "lhs_dim": _fmt_dim(lhs), "rhs_dims": [_fmt_dim(r1), _fmt_dim(r2)], "consistent": lhs == r1 == r2})
    elif system_id == "euler_rigid_body":
        lhs = _UNIT_DIMS["wx_dot"]
        rhs = _dim_add(_UNIT_DIMS["wy"], _UNIT_DIMS["wz"])
        checks.append({"equation": "I1*wx_dot = (I2 - I3)*wy*wz", "lhs_dim": _fmt_dim(lhs), "rhs_dims": [_fmt_dim(rhs)], "consistent": lhs == rhs})

    all_ok = bool(checks) and all(c["consistent"] for c in checks)
    return {
        "name": "Dimensional Consistency",
        "status": "pass" if all_ok else "fail",
        "applicable": True,
        "summary": "All terms in the governing differential equations share homogeneous physical dimensions." if all_ok else "Dimensional mismatch detected.",
        "details": checks,
    }


def _is_energy_conserved_expected(system_id: str, params: dict[str, float]) -> tuple[bool, str]:
    if system_id == "projectile":
        if params.get("c_drag", 0.0) == 0.0:
            return True, "Zero air drag (c_drag = 0): gravitational force is conservative, so E = T + V must be conserved."
        return False, f"Linear air drag is active (c_drag = {params['c_drag']} > 0): drag dissipates mechanical energy continuously."
    if system_id == "spring_mass":
        return True, "Ideal undamped Hookean spring: E = T + V must be conserved."
    if system_id == "damped_spring_mass":
        c = params.get("c", 0.0)
        F0 = params.get("F0", 0.0)
        if c == 0.0 and F0 == 0.0:
            return True, "Damping c = 0 and forcing F0 = 0: system reduces to conservative harmonic oscillator."
        reasons = []
        if c > 0:
            reasons.append(f"viscous damping c = {c} dissipates energy")
        if F0 != 0:
            reasons.append(f"external harmonic force F0 = {F0} injects/extracts work")
        return False, "Mechanical energy E = T + V is NOT conserved because " + " and ".join(reasons) + "."
    if system_id == "simple_pendulum":
        b = params.get("b", 0.0)
        if b == 0.0:
            return True, "Frictionless pendulum (b = 0): gravity is conservative, so E = T + V must be conserved."
        return False, f"Pivot damping b = {b} > 0 dissipates rotational energy."
    if system_id == "double_pendulum":
        return True, "Frictionless holonomic double pendulum: total mechanical energy E = T + V must be conserved."
    if system_id == "rotating_rigid_body":
        tau = params.get("tau", 0.0)
        b_rot = params.get("b_rot", 0.0)
        if tau == 0.0 and b_rot == 0.0:
            return True, "Torque-free, undamped rotor (tau = 0, b_rot = 0): rotational energy T must be conserved."
        return False, f"Non-zero applied torque (tau = {tau}) or rotational damping (b_rot = {b_rot}) changes rotational energy."
    if system_id == "euler_rigid_body":
        return True, "Torque-free 3D rigid body: rotational kinetic energy T is an exact invariant."
    return False, "Energy conservation depends on system forcing."


def validate_simulation(
    sim_result: dict[str, Any],
    ai_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full independent physics validation suite on a simulation result."""
    system_id = sim_result["system_id"]
    spec = get_system_spec(system_id)
    params = sim_result["parameters"]
    t = np.asarray(sim_result["time"], dtype=float)
    energy = sim_result["energy"]
    E = np.asarray(energy["total"], dtype=float)
    W_nc = np.asarray(energy["non_conservative_work"], dtype=float)
    states_dict = sim_result["states"]
    accels_dict = sim_result["accelerations"]

    checks: list[dict[str, Any]] = []

    # 1. Energy Conservation / Work-Energy Theorem
    conserved_expected, energy_reason = _is_energy_conserved_expected(system_id, params)
    E0 = float(E[0])
    max_E_drift = float(np.max(np.abs(E - E0)))
    rel_E_drift = float(max_E_drift / max(abs(E0), 1e-9))
    work_energy_residual = float(np.max(np.abs((E - E0) - W_nc)))
    rel_work_residual = float(work_energy_residual / max(abs(E0), float(np.max(np.abs(W_nc))), 1e-9))

    if conserved_expected:
        if rel_E_drift < 1e-3:
            e_status = "pass"
        elif rel_E_drift < 2e-2:
            e_status = "warning"
        else:
            e_status = "fail"
        checks.append({
            "name": "Energy Conservation",
            "status": e_status,
            "applicable": True,
            "expected_conserved": True,
            "summary": energy_reason,
            "metrics": {
                "initial_energy_J": E0,
                "final_energy_J": float(E[-1]),
                "max_abs_drift_J": max_E_drift,
                "max_relative_drift": rel_E_drift,
            },
            "explanation": (
                f"Measured relative energy drift is {rel_E_drift:.3e} "
                f"({'within conservative tolerance' if e_status == 'pass' else 'exceeds tight tolerance; reduce time step or use DOP853/Verlet'})."
            ),
        })
    else:
        we_status = "pass" if rel_work_residual < 2e-2 else ("warning" if rel_work_residual < 1e-1 else "fail")
        checks.append({
            "name": "Energy Conservation & Work-Energy Balance",
            "status": we_status,
            "applicable": True,
            "expected_conserved": False,
            "summary": energy_reason,
            "metrics": {
                "initial_energy_J": E0,
                "final_energy_J": float(E[-1]),
                "net_energy_change_J": float(E[-1] - E0),
                "non_conservative_work_J": float(W_nc[-1]),
                "work_energy_max_residual_J": work_energy_residual,
                "work_energy_rel_residual": rel_work_residual,
            },
            "explanation": (
                "Mechanical energy conservation is NOT applicable due to non-conservative forces/torques; "
                f"instead verified Work-Energy Theorem Delta E = W_nc with relative residual {rel_work_residual:.3e}."
            ),
        })

    # 2. Linear Momentum Conservation
    lin_mom = sim_result["momentum"]["linear"]
    if system_id == "projectile":
        px = np.asarray(lin_mom["px"], dtype=float)
        py = np.asarray(lin_mom["py"], dtype=float)
        if params["c_drag"] == 0.0:
            px_drift = float(np.max(np.abs(px - px[0])))
            py_expected = py[0] - params["m"] * params["g"] * t
            py_impulse_err = float(np.max(np.abs(py - py_expected)))
            p_status = "pass" if (px_drift < 1e-6 and py_impulse_err < 1e-5) else "warning"
            checks.append({
                "name": "Linear Momentum Conservation",
                "status": p_status,
                "applicable": True,
                "expected_conserved": True,
                "summary": "Horizontal momentum p_x is conserved (F_x = 0); vertical momentum satisfies impulse balance dp_y/dt = -m*g.",
                "metrics": {
                    "px_max_drift": px_drift,
                    "py_impulse_residual": py_impulse_err,
                },
                "explanation": f"p_x drift = {px_drift:.3e} kg*m/s; vertical gravitational impulse residual = {py_impulse_err:.3e} kg*m/s.",
            })
        else:
            checks.append({
                "name": "Linear Momentum Conservation",
                "status": "not_applicable",
                "applicable": False,
                "expected_conserved": False,
                "summary": "Linear momentum is not conserved due to both gravity (-y) and air drag (-c_drag * v).",
                "metrics": {
                    "px_initial": float(px[0]),
                    "px_final": float(px[-1]),
                    "py_initial": float(py[0]),
                    "py_final": float(py[-1]),
                },
                "explanation": "External drag and gravitational forces continuously change linear momentum.",
            })
    elif system_id in ("spring_mass", "damped_spring_mass"):
        px = np.asarray(lin_mom["px"], dtype=float)
        x = np.asarray(states_dict["x"], dtype=float)
        vx = np.asarray(states_dict["vx"], dtype=float)
        Fx = -params["k"] * x
        if system_id == "damped_spring_mass":
            Fx = Fx - params["c"] * vx + params["F0"] * np.cos(params["omega_d"] * t)
        impulse = np.zeros_like(t)
        if len(t) > 1:
            impulse[1:] = cumulative_trapezoid(Fx, t)
        imp_res = float(np.max(np.abs((px - px[0]) - impulse)))
        checks.append({
            "name": "Linear Momentum & Impulse Balance",
            "status": "pass" if imp_res < 5e-2 else "warning",
            "applicable": False,
            "expected_conserved": False,
            "summary": "Linear momentum p_x is NOT conserved because the anchored spring exerts external restoring force -k*x.",
            "metrics": {"impulse_momentum_residual": imp_res},
            "explanation": f"Verified impulse-momentum theorem Delta p_x = integral(F_net dt) within {imp_res:.3e} N*s.",
        })
    else:
        checks.append({
            "name": "Linear Momentum Conservation",
            "status": "not_applicable",
            "applicable": False,
            "expected_conserved": False,
            "summary": f"{spec.name} experiences pivot/constraint reaction forces, so linear momentum of the body is not conserved.",
            "metrics": {},
            "explanation": "Constraint forces at fixed supports transfer momentum continuously to the inertial frame.",
        })

    # 3. Angular Momentum Conservation
    ang_mom = sim_result["momentum"]["angular"]
    if system_id == "rotating_rigid_body":
        Lz = np.asarray(ang_mom["Lz"], dtype=float)
        if params["tau"] == 0.0 and params["b_rot"] == 0.0:
            L_drift = float(np.max(np.abs(Lz - Lz[0])))
            checks.append({
                "name": "Angular Momentum Conservation",
                "status": "pass" if L_drift < 1e-6 else "warning",
                "applicable": True,
                "expected_conserved": True,
                "summary": "Torque-free, undamped rotor: L_z = I*omega must be strictly conserved.",
                "metrics": {"Lz_initial": float(Lz[0]), "Lz_max_drift": L_drift},
                "explanation": f"Measured angular momentum drift |L_z(t) - L_z(0)|_max = {L_drift:.3e} kg*m^2/s.",
            })
        else:
            net_tau = params["tau"] - params["b_rot"] * np.asarray(states_dict["omega"], dtype=float)
            ang_imp = np.zeros_like(t)
            if len(t) > 1:
                ang_imp[1:] = cumulative_trapezoid(net_tau, t)
            res = float(np.max(np.abs((Lz - Lz[0]) - ang_imp)))
            checks.append({
                "name": "Angular Momentum & Torque-Impulse Balance",
                "status": "pass" if res < 5e-2 else "warning",
                "applicable": False,
                "expected_conserved": False,
                "summary": "Angular momentum L_z is NOT conserved because external torque tau or rotational damping b_rot is active.",
                "metrics": {"angular_impulse_residual": res},
                "explanation": f"Verified rotational impulse theorem Delta L_z = integral(tau_net dt) within {res:.3e} N*m*s.",
            })
    elif system_id == "euler_rigid_body":
        L_mag = np.asarray(ang_mom["L_mag"], dtype=float)
        L_drift = float(np.max(np.abs(L_mag - L_mag[0])))
        rel_L = float(L_drift / max(abs(float(L_mag[0])), 1e-9))
        checks.append({
            "name": "Angular Momentum Conservation (||L||)",
            "status": "pass" if rel_L < 1e-3 else ("warning" if rel_L < 2e-2 else "fail"),
            "applicable": True,
            "expected_conserved": True,
            "summary": "Torque-free 3D rigid body: body-frame components oscillate, while total angular momentum magnitude ||L|| is conserved.",
            "metrics": {"L_mag_initial": float(L_mag[0]), "L_mag_max_drift": L_drift, "L_mag_rel_drift": rel_L},
            "explanation": f"Relative drift in ||L|| is {rel_L:.3e}.",
        })
    else:
        checks.append({
            "name": "Angular Momentum Conservation",
            "status": "not_applicable",
            "applicable": False,
            "expected_conserved": False,
            "summary": f"Gravity exerts non-zero external torque about the reference origin in {spec.name}.",
            "metrics": {},
            "explanation": "External gravitational torque tau_g != 0 precludes angular momentum conservation.",
        })

    # 4. Differential Equation Residual Check
    rhs = build_rhs(system_id, params)
    state_order = list(states_dict.keys())
    acc_order = list(accels_dict.keys())
    state_mat = np.column_stack([np.asarray(states_dict[k], dtype=float) for k in state_order])
    acc_mat = np.column_stack([np.asarray(accels_dict[k], dtype=float) for k in acc_order])

    dof_offset = 0 if spec.supports_3d_euler else spec.dof
    ode_rhs_acc = np.array([rhs(float(t[i]), state_mat[i])[dof_offset:] for i in range(len(t))], dtype=float)
    instantaneous_ode_res = float(np.max(np.abs(acc_mat - ode_rhs_acc)))

    # Independent finite-difference consistency check: d(v)/dt via np.gradient vs f_ODE
    vel_cols = state_mat[:, dof_offset:] if not spec.supports_3d_euler else state_mat
    grad_acc = np.gradient(vel_cols, t, axis=0, edge_order=2 if len(t) >= 3 else 1)
    # Exclude endpoints where 2nd-order finite difference gradient has boundary truncation
    interior = slice(2, -2) if len(t) > 6 else slice(None)
    fd_residual = float(np.sqrt(np.mean((grad_acc[interior] - ode_rhs_acc[interior]) ** 2)))

    checks.append({
        "name": "Differential Equation Residual",
        "status": "pass" if (instantaneous_ode_res < 1e-10 and fd_residual < 0.25) else "warning",
        "applicable": True,
        "summary": "Evaluates governing ODE residual ||q_ddot - f(q, q_dot, t)|| across trajectory samples.",
        "metrics": {
            "exact_ode_residual_max": instantaneous_ode_res,
            "discrete_gradient_rmse": fd_residual,
        },
        "explanation": (
            f"Exact symbolic/ODE residual = {instantaneous_ode_res:.3e}; "
            f"independent numerical time-derivative consistency RMSE = {fd_residual:.3e}."
        ),
    })

    # 5. Dimensional Consistency
    checks.append(check_dimensional_consistency(system_id))

    # 6. Numerical Integration & Analytical Comparison
    stability = sim_result["stability"]
    ana = sim_result["analytical_comparison"]
    num_status = "pass" if stability["status"] == "stable" else ("warning" if stability["status"] == "caution" else "fail")
    num_metrics: dict[str, Any] = {
        "max_error_vs_dop853_ref": stability["max_error_vs_dop853_ref"],
        "rmse_vs_dop853_ref": stability["rmse_vs_dop853_ref"],
        "step_halving_max_diff": stability["step_halving_max_diff"],
        "dimensionless_step_omega_dt": stability["dimensionless_step_omega_dt"],
    }
    if ana.get("available"):
        for var, err in ana["errors"].items():
            num_metrics[f"analytical_rmse_{var}"] = err["rmse"]
            num_metrics[f"analytical_max_err_{var}"] = err["max_abs_error"]
    checks.append({
        "name": "Numerical Integration Error & Stability",
        "status": num_status,
        "applicable": True,
        "summary": "Compares trajectory against high-order DOP853 reference and analytical closed-form solutions (where exact).",
        "metrics": num_metrics,
        "explanation": (
            f"Max discretization error vs DOP853 = {stability['max_error_vs_dop853_ref']:.3e}; "
            + (
                "small-angle linear reference included for anharmonicity comparison."
                if ana.get("is_linear_approximation")
                else ("analytical closed-form comparison included." if ana.get("available") else "non-integrable system validated via DOP853.")
            )
        ),
    })

    # 7. Optional AI Prediction / Discovery Accuracy
    if ai_metrics:
        ai_rmse = float(ai_metrics.get("rollout_rmse", ai_metrics.get("test_rmse", 0.0)))
        ai_status = "pass" if ai_rmse < 0.1 else ("warning" if ai_rmse < 0.5 else "fail")
        checks.append({
            "name": "AI Model & Discovery Accuracy",
            "status": ai_status,
            "applicable": True,
            "summary": "Evaluates learned/discovered model accuracy against ground-truth trajectory and parameters.",
            "metrics": ai_metrics,
            "explanation": f"Evaluated AI metrics with rollout/test RMSE = {ai_rmse:.4e}.",
        })

    statuses = [c["status"] for c in checks if c["status"] != "not_applicable"]
    overall = "fail" if "fail" in statuses else ("warning" if "warning" in statuses else "pass")

    return {
        "system_id": system_id,
        "system_name": spec.name,
        "overall_status": overall,
        "checks": checks,
        "summary": {
            "passed": sum(1 for s in statuses if s == "pass"),
            "warnings": sum(1 for s in statuses if s == "warning"),
            "failed": sum(1 for s in statuses if s == "fail"),
            "not_applicable": sum(1 for c in checks if c["status"] == "not_applicable"),
        },
    }


def run_and_validate(
    system_id: str,
    parameters: dict[str, float] | None = None,
    initial_conditions: dict[str, float] | None = None,
    t_end: float | None = None,
    dt: float | None = None,
    integrator: str = "rk4",
    ai_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience helper running simulation and independent validation together."""
    sim = run_simulation(
        system_id=system_id,
        parameters=parameters,
        initial_conditions=initial_conditions,
        t_end=t_end,
        dt=dt,
        integrator=integrator,
    )
    val = validate_simulation(sim, ai_metrics=ai_metrics)
    return {"simulation": sim, "validation": val}
