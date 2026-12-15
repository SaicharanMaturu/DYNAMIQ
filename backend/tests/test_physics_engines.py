"""Tests 1-6: Symbolic derivation, numerical vs analytical comparison, conservation, and dissipation."""

from __future__ import annotations

import math

import numpy as np
import sympy as sp

from app.engines.derivation import (
    derive_custom_lagrangian,
    derive_system_equations,
    symbolic_calculus_operation,
)
from app.engines.simulation import run_simulation
from app.engines.validation import check_dimensional_consistency, validate_simulation


def test_01_verify_projectile_motion_equations():
    """Verify SymPy projectile derivation yields exact x_ddot and y_ddot ODEs."""
    deriv = derive_system_equations("projectile")
    eqs = {g["coordinate"]: g["rhs_expr"] for g in deriv["governing_equations"]}

    assert len(deriv["steps"]) >= 5
    # Verify symbolically with c_drag -> 0 and c_drag != 0
    vx, vy, m, g, c_drag = sp.symbols("vx vy m g c_drag")
    expr_x = sp.sympify(eqs["x"].replace("x_dot", "vx"))
    expr_y = sp.sympify(eqs["y"].replace("y_dot", "vy"))
    assert sp.simplify(expr_x.subs(c_drag, 0)) == 0
    assert sp.simplify(expr_y.subs(c_drag, 0) + g) == 0
    assert sp.simplify(expr_x + c_drag * vx / m) == 0
    assert sp.simplify(expr_y + g + c_drag * vy / m) == 0


def test_02_verify_pendulum_equations():
    """Verify SymPy derives simple & double pendulum equations dynamically."""
    deriv = derive_system_equations("simple_pendulum")
    T = sp.sympify(deriv["kinetic_energy"]["expr"])
    V = sp.sympify(deriv["potential_energy"]["expr"])
    m, l, g, b, theta, theta_dot = sp.symbols("m l g b theta theta_dot")

    assert sp.simplify(T - sp.Rational(1, 2) * m * l**2 * theta_dot**2) == 0
    assert sp.simplify(V - m * g * l * (1 - sp.cos(theta))) == 0

    rhs = sp.sympify(deriv["governing_equations"][0]["rhs_expr"])
    # Check undamped limit: theta_ddot = -(g/l)*sin(theta)
    assert sp.simplify(rhs.subs(b, 0) + (g / l) * sp.sin(theta)) == 0

    # Also verify double pendulum coupled derivation completes symbolically
    dp = derive_system_equations("double_pendulum")
    assert len(dp["governing_equations"]) == 2
    assert dp["kinetic_energy"]["expr"] != ""


def test_03_verify_spring_mass_and_custom_equations():
    """Verify SymPy derives spring-mass, damped oscillator, and custom Lagrangians."""
    sm = derive_system_equations("spring_mass")
    m, k, x = sp.symbols("m k x")
    rhs = sp.sympify(sm["governing_equations"][0]["rhs_expr"])
    assert sp.simplify(rhs + (k / m) * x) == 0

    dsm = derive_system_equations("damped_spring_mass")
    c, F0, omega_d, t, x_dot = sp.symbols("c F0 omega_d t x_dot")
    rhs_d = sp.sympify(dsm["governing_equations"][0]["rhs_expr"])
    expected_d = (-k * x - c * x_dot + F0 * sp.cos(omega_d * t)) / m
    assert sp.simplify(rhs_d - expected_d) == 0

    custom = derive_custom_lagrangian(["q"], "0.5 * m * q_dot^2", "0.5 * k * q^2")
    assert "q_ddot" in custom["governing_equations"][0]["explicit_expr"]

    calc = symbolic_calculus_operation("sin(omega*t)", "differentiate", "t")
    assert "cos" in calc["result_expr"]


def test_04_compare_numerical_with_analytical_solutions():
    """Compare RK4, Verlet, and DOP853 numerical solutions against exact analytical solutions."""
    # 1. Ideal projectile
    proj = run_simulation(
        "projectile",
        parameters={"m": 2.0, "g": 9.81, "c_drag": 0.0},
        initial_conditions={"x": 0.0, "y": 1.0, "vx": 10.0, "vy": 12.0},
        t_end=2.0,
        dt=0.01,
        integrator="rk4",
    )
    assert proj["analytical_comparison"]["available"] is True
    assert proj["analytical_comparison"]["errors"]["y"]["max_abs_error"] < 1e-8
    assert proj["analytical_comparison"]["errors"]["x"]["max_abs_error"] < 1e-8

    # 2. Ideal spring-mass
    sm = run_simulation(
        "spring_mass",
        parameters={"m": 1.0, "k": 16.0},
        initial_conditions={"x": 1.0, "vx": 0.0},
        t_end=5.0,
        dt=0.005,
        integrator="rk4",
    )
    assert sm["analytical_comparison"]["errors"]["x"]["max_abs_error"] < 1e-6

    # 3. Underdamped & Forced spring-mass
    dsm = run_simulation(
        "damped_spring_mass",
        parameters={"m": 1.0, "k": 16.0, "c": 0.8, "F0": 2.5, "omega_d": 3.0},
        initial_conditions={"x": 0.5, "vx": -0.2},
        t_end=6.0,
        dt=0.005,
        integrator="dop853",
    )
    assert dsm["analytical_comparison"]["errors"]["x"]["max_abs_error"] < 1e-7

    # 4. Rotating rigid body
    rot = run_simulation(
        "rotating_rigid_body",
        parameters={"I": 2.0, "tau": 1.5, "b_rot": 0.4},
        initial_conditions={"theta": 0.0, "omega": 3.0},
        t_end=5.0,
        dt=0.01,
        integrator="rk4",
    )
    assert rot["analytical_comparison"]["errors"]["omega"]["max_abs_error"] < 1e-7

    # 5. Small-angle pendulum vs linear reference
    pend_small = run_simulation(
        "simple_pendulum",
        parameters={"m": 1.0, "l": 1.0, "g": 9.81, "b": 0.0},
        initial_conditions={"theta": 0.05, "omega": 0.0},
        t_end=3.0,
        dt=0.005,
        integrator="dop853",
    )
    assert pend_small["analytical_comparison"]["is_linear_approximation"] is True
    assert pend_small["analytical_comparison"]["errors"]["theta"]["max_abs_error"] < 5e-4


def test_05_energy_conservation_in_ideal_conservative_systems():
    """Test strict energy and invariant conservation across conservative systems."""
    conservative_cases = [
        ("spring_mass", {"m": 1.0, "k": 16.0}, {"x": 1.2, "vx": 0.5}, "verlet"),
        ("simple_pendulum", {"m": 1.0, "l": 1.0, "g": 9.81, "b": 0.0}, {"theta": 1.2, "omega": 0.0}, "dop853"),
        ("double_pendulum", {"m1": 1.0, "m2": 1.0, "l1": 1.0, "l2": 1.0, "g": 9.81}, {"theta1": 1.0, "theta2": 1.3, "omega1": 0.0, "omega2": 0.0}, "dop853"),
        ("projectile", {"m": 1.5, "g": 9.81, "c_drag": 0.0}, {"x": 0.0, "y": 2.0, "vx": 8.0, "vy": 10.0}, "rk4"),
        ("euler_rigid_body", {"I1": 1.0, "I2": 2.0, "I3": 3.0}, {"wx": 0.2, "wy": 4.0, "wz": 0.2}, "dop853"),
    ]
    for sys_id, params, ic, integ in conservative_cases:
        sim = run_simulation(sys_id, parameters=params, initial_conditions=ic, t_end=4.0, dt=0.005, integrator=integ)
        val = validate_simulation(sim)
        assert sim["energy"]["max_rel_drift"] < 1e-4, f"{sys_id} drifted by {sim['energy']['max_rel_drift']}"
        assert val["overall_status"] == "pass"
        dim = check_dimensional_consistency(sys_id)
        assert dim["status"] == "pass"


def test_06_energy_dissipation_in_damped_systems():
    """Verify damped systems dissipate energy, obey Work-Energy balance, and flag conservation N/A."""
    sim = run_simulation(
        "damped_spring_mass",
        parameters={"m": 1.0, "k": 16.0, "c": 1.2, "F0": 0.0, "omega_d": 1.0},
        initial_conditions={"x": 1.0, "vx": 0.0},
        t_end=5.0,
        dt=0.005,
        integrator="rk4",
    )
    E = np.asarray(sim["energy"]["total"], dtype=float)
    assert E[-1] < E[0] * 0.1
    assert np.all(np.diff(E) <= 1e-8)

    val = validate_simulation(sim)
    energy_check = next(c for c in val["checks"] if "Energy" in c["name"])
    assert energy_check["expected_conserved"] is False
    assert energy_check["status"] == "pass"
    assert energy_check["metrics"]["work_energy_rel_residual"] < 5e-3
