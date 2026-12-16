"""Core Engine 1: Symbolic Mathematical Derivation Engine (Python + SymPy).

Dynamically computes kinetic energy, potential energy, Lagrangians,
Euler-Lagrange equations, Newtonian equations of motion, Hamiltonians,
small-angle linearizations, and symbolic calculus operations using SymPy.
"""

from __future__ import annotations

from typing import Any

import sympy as sp
from sympy.physics.mechanics import Vector, ReferenceFrame
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from app.engines.systems import get_system_spec


def _build_notation_maps(
    t: sp.Symbol,
    coord_names: list[str],
    latex_bases: dict[str, str],
) -> tuple[list[tuple[sp.Basic, sp.Symbol]], dict[sp.Symbol, str]]:
    """Build substitution pairs converting f(t), df/dt, d2f/dt2 to clean dot-notation symbols."""
    subs: list[tuple[sp.Basic, sp.Symbol]] = []
    symbol_names: dict[sp.Symbol, str] = {}

    for name in coord_names:
        fn = sp.Function(name)(t)
        d1 = sp.diff(fn, t)
        d2 = sp.diff(d1, t)
        base_latex = latex_bases.get(name, name)

        sym_q = sp.Symbol(name, real=True)
        sym_qd = sp.Symbol(f"{name}_dot", real=True)
        sym_qdd = sp.Symbol(f"{name}_ddot", real=True)

        # Substitute highest derivatives first!
        subs.append((d2, sym_qdd))
        subs.append((d1, sym_qd))
        subs.append((fn, sym_q))

        symbol_names[sym_q] = base_latex
        symbol_names[sym_qd] = rf"\dot{{{base_latex}}}"
        symbol_names[sym_qdd] = rf"\ddot{{{base_latex}}}"

    return subs, symbol_names


def _to_clean_expr(expr: sp.Basic, subs: list[tuple[sp.Basic, sp.Symbol]]) -> sp.Basic:
    clean = expr
    for old, new in subs:
        clean = clean.subs(old, new)
    return sp.simplify(clean)


def _format_pair(
    expr: sp.Basic,
    subs: list[tuple[sp.Basic, sp.Symbol]],
    symbol_names: dict[sp.Symbol, str],
) -> dict[str, str]:
    clean = _to_clean_expr(expr, subs)
    return {
        "expr": str(clean),
        "latex": sp.latex(clean, symbol_names=symbol_names),
    }


def _safe_parse_symbolic(text: str, extra_locals: dict[str, Any] | None = None) -> sp.Expr:
    transformations = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
    # Pre-bind common physics parameter names as real Symbols so SymPy built-in
    # functions/singletons (beta, gamma, E, I, N, O, Q, S, C) don't collide.
    reserved_physics_symbols = (
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta",
        "iota", "kappa", "lamda", "mu", "nu", "xi", "rho", "sigma",
        "tau", "phi", "chi", "psi", "omega", "E", "I", "N", "O", "Q", "S", "C", "F",
    )
    local_dict: dict[str, Any] = {
        name: sp.Symbol(name, real=True) for name in reserved_physics_symbols
    }
    local_dict.update({
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "pi": sp.pi,
        "Abs": sp.Abs,
        "sign": sp.sign,
    })
    if extra_locals:
        local_dict.update(extra_locals)
    return parse_expr(text, local_dict=local_dict, transformations=transformations)


def derive_system_equations(
    system_id: str,
    parameter_values: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Dynamically derive governing equations of motion using SymPy."""
    spec = get_system_spec(system_id)
    t = sp.Symbol("t", real=True)

    # Handle 3D Euler rigid body separately via Newton-Euler angular momentum theorem
    if spec.supports_3d_euler:
        return _derive_euler_rigid_body(parameter_values)

    steps: list[dict[str, Any]] = []
    coord_names = [c.name for c in spec.coordinates]
    latex_bases = {c.name: c.symbol_latex for c in spec.coordinates}

    q_funcs = {c.name: sp.Function(c.name)(t) for c in spec.coordinates}
    q_dots = {c.name: sp.diff(q_funcs[c.name], t) for c in spec.coordinates}
    q_ddots = {c.name: sp.diff(q_dots[c.name], t) for c in spec.coordinates}

    subs, symbol_names = _build_notation_maps(t, coord_names, latex_bases)

    # Define positive physical parameters
    params: dict[str, sp.Symbol] = {}
    for p in spec.parameters:
        is_positive = p.min_val > 0
        sym = sp.Symbol(p.name, real=True, positive=is_positive)
        params[p.name] = sym
        symbol_names[sym] = p.symbol_latex

    # Build kinematic energies T, potential V, and generalized non-conservative forces Q_nc
    kinematics_notes: list[dict[str, str]] = []
    newtonian_notes: list[dict[str, str]] = []
    Q_nc: dict[str, sp.Expr] = {name: sp.Integer(0) for name in coord_names}
    rayleigh_F: sp.Expr = sp.Integer(0)

    if system_id == "projectile":
        x = q_funcs["x"]
        y = q_funcs["y"]
        m, g, c_drag = params["m"], params["g"], params["c_drag"]
        r_vec = (x, y)
        v_vec = (sp.diff(r_vec[0], t), sp.diff(r_vec[1], t))
        T = sp.Rational(1, 2) * m * (v_vec[0] ** 2 + v_vec[1] ** 2)
        V = m * g * y
        Q_nc["x"] = -c_drag * q_dots["x"]
        Q_nc["y"] = -c_drag * q_dots["y"]
        rayleigh_F = sp.Rational(1, 2) * c_drag * (q_dots["x"] ** 2 + q_dots["y"] ** 2)
        kinematics_notes.append({
            "label": "Position vector r(t)",
            "latex": rf"\mathbf{{r}}(t) = [{sp.latex(_to_clean_expr(x, subs), symbol_names=symbol_names)}, \; {sp.latex(_to_clean_expr(y, subs), symbol_names=symbol_names)}]^T",
        })
        newtonian_notes.append({
            "label": "Newton's Second Law (x)",
            "latex": rf"m \ddot{{x}} = F_x = -{sp.latex(c_drag, symbol_names=symbol_names)} \dot{{x}}",
        })
        newtonian_notes.append({
            "label": "Newton's Second Law (y)",
            "latex": rf"m \ddot{{y}} = F_y = -m g - {sp.latex(c_drag, symbol_names=symbol_names)} \dot{{y}}",
        })

    elif system_id == "spring_mass":
        x = q_funcs["x"]
        m, k = params["m"], params["k"]
        T = sp.Rational(1, 2) * m * q_dots["x"] ** 2
        V = sp.Rational(1, 2) * k * x**2
        kinematics_notes.append({
            "label": "Displacement from equilibrium",
            "latex": r"\mathbf{r}(t) = x(t)\,\hat{i}, \quad \mathbf{v}(t) = \dot{x}(t)\,\hat{i}",
        })
        newtonian_notes.append({
            "label": "Newton's Second Law (Hooke's Law)",
            "latex": r"m \ddot{x} = \sum F_x = -k x",
        })

    elif system_id == "damped_spring_mass":
        x = q_funcs["x"]
        m, k, c, F0, omega_d = (
            params["m"],
            params["k"],
            params["c"],
            params["F0"],
            params["omega_d"],
        )
        T = sp.Rational(1, 2) * m * q_dots["x"] ** 2
        V = sp.Rational(1, 2) * k * x**2
        rayleigh_F = sp.Rational(1, 2) * c * q_dots["x"] ** 2
        F_ext = F0 * sp.cos(omega_d * t)
        Q_nc["x"] = -sp.diff(rayleigh_F, q_dots["x"]) + F_ext
        kinematics_notes.append({
            "label": "Rayleigh dissipation & driving force",
            "latex": rf"\mathcal{{F}} = \frac{{1}}{{2}} c \dot{{x}}^2, \quad Q_{{ext}}(t) = F_0 \cos(\omega_d t)",
        })
        newtonian_notes.append({
            "label": "Newton's Second Law",
            "latex": r"m \ddot{x} = -k x - c \dot{x} + F_0 \cos(\omega_d t)",
        })

    elif system_id == "simple_pendulum":
        theta = q_funcs["theta"]
        m, l, g, b = params["m"], params["l"], params["g"], params["b"]
        x_p = l * sp.sin(theta)
        y_p = -l * sp.cos(theta)
        vx_p = sp.diff(x_p, t)
        vy_p = sp.diff(y_p, t)
        T = sp.trigsimp(sp.Rational(1, 2) * m * (vx_p**2 + vy_p**2))
        V = sp.simplify(m * g * (y_p + l))
        rayleigh_F = sp.Rational(1, 2) * b * q_dots["theta"] ** 2
        Q_nc["theta"] = -sp.diff(rayleigh_F, q_dots["theta"])
        kinematics_notes.append({
            "label": "Cartesian constraint kinematics",
            "latex": r"x = l \sin\theta, \quad y = -l \cos\theta \implies \dot{x}^2 + \dot{y}^2 = l^2 \dot{\theta}^2",
        })
        newtonian_notes.append({
            "label": "Rotational Torque Balance",
            "latex": r"I \ddot{\theta} = \tau_{gravity} + \tau_{damp} \implies m l^2 \ddot{\theta} = -m g l \sin\theta - b \dot{\theta}",
        })

    elif system_id == "double_pendulum":
        th1, th2 = q_funcs["theta1"], q_funcs["theta2"]
        m1, m2, l1, l2, g = params["m1"], params["m2"], params["l1"], params["l2"], params["g"]
        x1 = l1 * sp.sin(th1)
        y1 = -l1 * sp.cos(th1)
        x2 = x1 + l2 * sp.sin(th2)
        y2 = y1 - l2 * sp.cos(th2)
        vx1, vy1 = sp.diff(x1, t), sp.diff(y1, t)
        vx2, vy2 = sp.diff(x2, t), sp.diff(y2, t)
        T = sp.trigsimp(
            sp.Rational(1, 2) * m1 * (vx1**2 + vy1**2)
            + sp.Rational(1, 2) * m2 * (vx2**2 + vy2**2)
        )
        V = sp.simplify(m1 * g * (y1 + l1) + m2 * g * (y2 + l1 + l2))
        kinematics_notes.append({
            "label": "Holonomic multibody kinematics",
            "latex": (
                r"x_1 = l_1\sin\theta_1, \; y_1 = -l_1\cos\theta_1, \quad "
                r"x_2 = x_1 + l_2\sin\theta_2, \; y_2 = y_1 - l_2\cos\theta_2"
            ),
        })
        newtonian_notes.append({
            "label": "Newton-Euler Multibody Coupling",
            "latex": r"\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} + \mathbf{C}(\mathbf{q},\dot{\mathbf{q}})\dot{\mathbf{q}} + \mathbf{G}(\mathbf{q}) = \mathbf{0}",
        })

    elif system_id == "rotating_rigid_body":
        I_sym, tau, b_rot = params["I"], params["tau"], params["b_rot"]
        T = sp.Rational(1, 2) * I_sym * q_dots["theta"] ** 2
        V = sp.Integer(0)
        rayleigh_F = sp.Rational(1, 2) * b_rot * q_dots["theta"] ** 2
        Q_nc["theta"] = tau - sp.diff(rayleigh_F, q_dots["theta"])
        kinematics_notes.append({
            "label": "Fixed-axis rotational kinematics",
            "latex": r"\omega = \dot{\theta}, \quad \alpha = \ddot{\theta}, \quad L_z = I \dot{\theta}",
        })
        newtonian_notes.append({
            "label": "Euler's Fixed-Axis Rotational Equation",
            "latex": r"I \ddot{\theta} = \sum \tau_z = \tau - b_{rot}\dot{\theta}",
        })
    else:
        raise ValueError(f"Unsupported derivation system: {system_id}")

    # Step 1: Record generalized coordinates
    steps.append({
        "step": 1,
        "title": "Generalized Coordinates & Kinematic Formulation",
        "description": f"Define {spec.dof} generalized coordinate(s) and kinematic relations.",
        "equations": kinematics_notes + [
            {
                "label": "Generalized Coordinates q",
                "latex": r"\mathbf{q}(t) = [" + ", ".join(c.symbol_latex for c in spec.coordinates) + "]",
            }
        ],
    })

    # Step 2: Kinetic & Potential Energy
    T_fmt = _format_pair(T, subs, symbol_names)
    V_fmt = _format_pair(V, subs, symbol_names)
    steps.append({
        "step": 2,
        "title": "Kinetic and Potential Energy",
        "description": "Compute kinetic energy T and potential energy V symbolically from kinematics.",
        "equations": [
            {"label": "Kinetic Energy T", "latex": f"T = {T_fmt['latex']}", "expr": T_fmt["expr"]},
            {"label": "Potential Energy V", "latex": f"V = {V_fmt['latex']}", "expr": V_fmt["expr"]},
        ],
    })

    # Step 3: Lagrangian
    L = sp.simplify(T - V)
    L_fmt = _format_pair(L, subs, symbol_names)
    steps.append({
        "step": 3,
        "title": "Lagrangian Construction",
        "description": "Construct the Lagrangian L = T - V.",
        "equations": [
            {"label": "Lagrangian L", "latex": f"L = {L_fmt['latex']}", "expr": L_fmt["expr"]},
        ],
    })

    # Step 4: Euler-Lagrange Derivatives
    el_equations: list[sp.Eq] = []
    el_step_equations: list[dict[str, Any]] = []
    momentum_exprs: list[dict[str, Any]] = []
    H_expr = -L

    for name in coord_names:
        q_i = q_funcs[name]
        qd_i = q_dots[name]
        dL_dq = sp.simplify(sp.diff(L, q_i))
        dL_dqd = sp.simplify(sp.diff(L, qd_i))
        ddt_dL_dqd = sp.simplify(sp.diff(dL_dqd, t))
        Q_i = Q_nc[name]
        H_expr = sp.simplify(H_expr + dL_dqd * qd_i)

        lhs = sp.trigsimp(sp.simplify(ddt_dL_dqd - dL_dq))
        el_eq = sp.Eq(lhs, Q_i)
        el_equations.append(el_eq)

        dL_dq_fmt = _format_pair(dL_dq, subs, symbol_names)
        dL_dqd_fmt = _format_pair(dL_dqd, subs, symbol_names)
        ddt_fmt = _format_pair(ddt_dL_dqd, subs, symbol_names)
        lhs_fmt = _format_pair(lhs, subs, symbol_names)
        rhs_fmt = _format_pair(Q_i, subs, symbol_names)

        momentum_exprs.append({
            "coordinate": name,
            "latex": rf"p_{{{latex_bases[name]}}} = \frac{{\partial L}}{{\partial \dot{{{latex_bases[name]}}}}} = {dL_dqd_fmt['latex']}",
            "expr": dL_dqd_fmt["expr"],
        })
        el_step_equations.extend([
            {
                "label": f"Partial derivative w.r.t. {name}",
                "latex": rf"\frac{{\partial L}}{{\partial {latex_bases[name]}}} = {dL_dq_fmt['latex']}",
            },
            {
                "label": f"Conjugate momentum & time derivative ({name})",
                "latex": rf"\frac{{d}}{{dt}}\left(\frac{{\partial L}}{{\partial \dot{{{latex_bases[name]}}}}}\right) = {ddt_fmt['latex']}",
            },
            {
                "label": f"Euler-Lagrange equation ({name})",
                "latex": rf"{lhs_fmt['latex']} = {rhs_fmt['latex']}",
                "expr": f"{lhs_fmt['expr']} = {rhs_fmt['expr']}",
            },
        ])

    steps.append({
        "step": 4,
        "title": "Euler-Lagrange Differentiation",
        "description": "Evaluate d/dt(dL/dq_dot) - dL/dq = Q_nc symbolically for every generalized coordinate.",
        "equations": el_step_equations,
    })

    # Step 5: Solve symbolically for accelerations q_ddot
    qdd_list = [q_ddots[name] for name in coord_names]
    solved = sp.solve(el_equations, qdd_list, dict=True)
    if not solved:
        raise RuntimeError(f"SymPy failed to solve Euler-Lagrange equations for {system_id}")
    sol_dict = solved[0]

    governing_equations: list[dict[str, Any]] = []
    state_space_equations: list[dict[str, Any]] = []

    for c in spec.coordinates:
        qdd_sym = q_ddots[c.name]
        accel_expr = sp.trigsimp(sp.simplify(sol_dict[qdd_sym]))
        acc_fmt = _format_pair(accel_expr, subs, symbol_names)
        el_lhs = _format_pair(el_equations[coord_names.index(c.name)].lhs - el_equations[coord_names.index(c.name)].rhs, subs, symbol_names)

        governing_equations.append({
            "coordinate": c.name,
            "acceleration_symbol": c.acc_name,
            "implicit_latex": f"{el_lhs['latex']} = 0",
            "implicit_expr": f"{el_lhs['expr']} = 0",
            "explicit_latex": rf"{c.acc_latex} = {acc_fmt['latex']}",
            "explicit_expr": f"{c.name}_ddot = {acc_fmt['expr']}",
            "rhs_expr": acc_fmt["expr"],
            "rhs_latex": acc_fmt["latex"],
        })
        state_space_equations.append({
            "state": c.name,
            "derivative_latex": rf"\frac{{d{c.symbol_latex}}}{{dt}} = {c.vel_latex}",
        })
        state_space_equations.append({
            "state": c.vel_name,
            "derivative_latex": rf"\frac{{d{c.vel_latex}}}{{dt}} = {acc_fmt['latex']}",
        })

    steps.append({
        "step": 5,
        "title": "Solved Governing Differential Equations",
        "description": "Solve coupled Euler-Lagrange equations algebraically for generalized accelerations.",
        "equations": [
            {
                "label": f"Governing ODE ({g_eq['coordinate']})",
                "latex": g_eq["explicit_latex"],
                "expr": g_eq["explicit_expr"],
            }
            for g_eq in governing_equations
        ],
    })

    # Step 6: Newtonian equivalence, Hamiltonian, and Linearization
    H_fmt = _format_pair(H_expr, subs, symbol_names)
    linearized_equations: list[dict[str, str]] = []
    for c in spec.coordinates:
        accel_clean = _to_clean_expr(sol_dict[q_ddots[c.name]], subs)
        lin_expr = accel_clean
        for c2 in spec.coordinates:
            q_sym = sp.Symbol(c2.name, real=True)
            qd_sym = sp.Symbol(f"{c2.name}_dot", real=True)
            lin_expr = sp.series(lin_expr, q_sym, 0, 2).removeO()
            lin_expr = sp.series(lin_expr, qd_sym, 0, 2).removeO()
        lin_expr = sp.simplify(lin_expr)
        linearized_equations.append({
            "coordinate": c.name,
            "latex": rf"{c.acc_latex} \approx {sp.latex(lin_expr, symbol_names=symbol_names)}",
            "expr": f"{c.name}_ddot = {lin_expr}",
        })

    steps.append({
        "step": 6,
        "title": "Newtonian Equivalence, Hamiltonian & Equilibrium Linearization",
        "description": "Verify Newtonian force/torque form, Legendre transform H = sum(p_i*q_dot_i) - L, and first-order Taylor linearization around equilibrium.",
        "equations": (
            newtonian_notes
            + [{"label": "Hamiltonian H", "latex": f"H = {H_fmt['latex']}", "expr": H_fmt["expr"]}]
            + momentum_exprs
            + [
                {
                    "label": f"Small-amplitude linearization ({lin['coordinate']})",
                    "latex": lin["latex"],
                    "expr": lin["expr"],
                }
                for lin in linearized_equations
            ]
        ),
    })

    # Optional numeric parameter substitution preview
    numeric_substituted: list[dict[str, str]] = []
    if parameter_values:
        param_subs = {params[k]: float(v) for k, v in parameter_values.items() if k in params}
        for g_eq in governing_equations:
            qdd_sym = q_ddots[g_eq["coordinate"]]
            expr_sub = _to_clean_expr(sol_dict[qdd_sym], subs).subs(param_subs)
            expr_sub = sp.N(expr_sub, 5)
            numeric_substituted.append({
                "coordinate": g_eq["coordinate"],
                "latex": rf"{latex_bases[g_eq['coordinate']]} \Rightarrow \ddot{{{latex_bases[g_eq['coordinate']]}}} = {sp.latex(expr_sub, symbol_names=symbol_names)}",
                "expr": f"{g_eq['coordinate']}_ddot = {expr_sub}",
            })

    # Build granular visual derivation steps with explicit Before -> Operation -> Result triples
    q_vec_latex = r"\mathbf{q} = [" + ", ".join(c.symbol_latex for c in spec.coordinates) + "]"
    coord_vars = [c.symbol_latex for c in spec.coordinates]
    vel_vars = [c.vel_latex for c in spec.coordinates]
    param_vars = [p.symbol_latex for p in spec.parameters]

    geom_note = kinematics_notes[0]["latex"] if kinematics_notes else q_vec_latex
    visual_steps: list[dict[str, Any]] = [
        {
            "step": 1,
            "title": "Define Generalized Coordinates",
            "previous_latex": r"\text{System: " + spec.name + r" } (" + str(spec.dof) + r"\text{ DoF})",
            "operation": "Select minimal independent coordinates describing the configuration manifold.",
            "result_latex": q_vec_latex,
            "plain_english": f"We choose {spec.dof} independent coordinate(s) ({', '.join(coord_names)}) that uniquely locate the moving bodies at any time t.",
            "physical_interpretation": "Each generalized coordinate corresponds to one independent mechanical degree of freedom and one second-order equation of motion.",
            "highlighted_variables": coord_vars,
            "animation_focus": "coordinate",
        },
        {
            "step": 2,
            "title": "Kinematics & Geometric Relations",
            "previous_latex": q_vec_latex,
            "operation": "Relate inertial position/velocity (or dissipative terms) to generalized coordinates and time derivatives.",
            "result_latex": geom_note,
            "plain_english": "Express the spatial position and velocity of every mass element in terms of the chosen coordinate(s) and their time rates.",
            "physical_interpretation": "Holonomic geometric constraints reduce Cartesian coordinates down to the minimal generalized coordinate space.",
            "highlighted_variables": coord_vars + vel_vars,
            "animation_focus": "geometry",
        },
        {
            "step": 3,
            "title": "Derive Kinetic Energy T",
            "previous_latex": r"T = \frac{1}{2} \sum m_i \|\mathbf{v}_i\|^2 \text{ (+ rotational terms)}",
            "operation": "Substitute the kinematic velocity expressions into kinetic energy and simplify symbolically in SymPy.",
            "result_latex": f"T = {T_fmt['latex']}",
            "plain_english": "Compute total translational and rotational kinetic energy as a function of generalized velocities and positions.",
            "physical_interpretation": "Kinetic energy quantifies the inertial resistance to acceleration; its curvature w.r.t. q_dot forms the mass matrix.",
            "highlighted_variables": vel_vars + param_vars[:2],
            "animation_focus": "kinetic",
        },
        {
            "step": 4,
            "title": "Derive Potential Energy V",
            "previous_latex": r"V(\mathbf{q}) = -\int \mathbf{F}_{\text{cons}} \cdot d\mathbf{r}",
            "operation": "Evaluate conservative gravitational and elastic potential energies from vertical height or spring deflection.",
            "result_latex": f"V = {V_fmt['latex']}",
            "plain_english": "Sum stored energy due to conservative forces relative to the reference datum.",
            "physical_interpretation": "Negative gradients -dV/dq produce restoring forces and torques pulling or turning the system toward equilibrium.",
            "highlighted_variables": coord_vars,
            "animation_focus": "potential",
        },
        {
            "step": 5,
            "title": "Construct the Lagrangian L = T - V",
            "previous_latex": rf"T = {T_fmt['latex']}, \quad V = {V_fmt['latex']}",
            "operation": "Subtract potential energy V from kinetic energy T to form the scalar Lagrangian functional.",
            "result_latex": f"L = {L_fmt['latex']}",
            "plain_english": "Combine kinetic and potential energies into L = T - V, which completely encodes the conservative dynamics.",
            "physical_interpretation": "Stationary action delta integral(L dt) = 0 unifies translational and rotational mechanics in a single scalar.",
            "highlighted_variables": coord_vars + vel_vars,
            "animation_focus": "lagrangian",
        },
    ]

    # Step 6: Euler-Lagrange principle template
    el_template = r"\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}_i}\right) - \frac{\partial L}{\partial q_i} = Q_i^{nc}"
    el_rhs_summary = r", \; ".join(
        rf"Q_{{{latex_bases[c.name]}}}^{{nc}} = {_format_pair(Q_nc[c.name], subs, symbol_names)['latex']}"
        for c in spec.coordinates
    )
    visual_steps.append({
        "step": 6,
        "title": "Apply the Euler-Lagrange Equation",
        "previous_latex": f"L = {L_fmt['latex']}",
        "operation": "Apply Hamilton's stationary-action variational operator along each coordinate with non-conservative generalized forces.",
        "result_latex": rf"{el_template}, \quad {el_rhs_summary}",
        "plain_english": "Differentiate L separately with respect to velocity and position to obtain force/torque balance for each DoF.",
        "physical_interpretation": "Left-hand side tracks rate of change of conjugate momentum minus conservative forcing; right-hand side accounts for drag, damping, or external drives.",
        "highlighted_variables": coord_vars + vel_vars,
        "animation_focus": "damping" if any(Q_nc[k] != 0 for k in coord_names) else "equilibrium",
    })

    # Step 7: Symbolic partial & time differentiation computed by SymPy
    diff_latex_parts = [
        f"{item['latex']}"
        for item in el_step_equations
        if "Partial derivative" in item["label"] or "Conjugate momentum" in item["label"]
    ]
    visual_steps.append({
        "step": 7,
        "title": "Evaluate Symbolic Derivatives",
        "previous_latex": el_template,
        "operation": "Execute SymPy partial differentiation (dL/dq, dL/dq_dot) and chain-rule time differentiation d/dt(dL/dq_dot).",
        "result_latex": r", \quad ".join(diff_latex_parts[:6]),
        "plain_english": "SymPy computes exact symbolic partial derivatives and applies the product/chain rule to time-varying coordinates.",
        "physical_interpretation": "Partial derivatives w.r.t. q_dot yield generalized momenta (p = m*v or I*omega), whose time rate equals net generalized force/torque.",
        "highlighted_variables": [rf"\dot{{{b}}}" for b in latex_bases.values()] + [rf"\ddot{{{b}}}" for b in latex_bases.values()],
        "animation_focus": "kinetic",
    })

    # Step 8: Simplify implicit Euler-Lagrange equations
    implicit_combined = r", \quad ".join(g["implicit_latex"] for g in governing_equations)
    el_raw_combined = r", \quad ".join(
        item["latex"] for item in el_step_equations if "Euler-Lagrange equation" in item["label"]
    )
    visual_steps.append({
        "step": 8,
        "title": "Algebraic & Trigonometric Simplification",
        "previous_latex": el_raw_combined,
        "operation": "Collect like terms, divide non-degenerate mass factors, and apply trigsimp/simplify.",
        "result_latex": implicit_combined,
        "plain_english": "Combine differentiated expressions into standard implicit second-order differential equation form.",
        "physical_interpretation": "Reveals inertial terms multiplying acceleration alongside restoring, Coriolis, and dissipative terms.",
        "highlighted_variables": [c.acc_latex for c in spec.coordinates],
        "animation_focus": "ode",
    })

    # Step 9: Solved explicit governing ODE (+ optional linearization preview)
    explicit_combined = r", \quad ".join(g["explicit_latex"] for g in governing_equations)
    visual_steps.append({
        "step": 9,
        "title": "Final Governing Equation(s) of Motion",
        "previous_latex": implicit_combined,
        "operation": "Isolate highest-order generalized accelerations q_ddot via symbolic linear solve.",
        "result_latex": explicit_combined,
        "plain_english": "Obtain the explicit closed-form ODE mapping current state (q, q_dot, t) directly to acceleration q_ddot for numerical simulation.",
        "physical_interpretation": "This first-principles law defines the vector field integrated forward in the Physics Simulation Lab and Numerical Methods Lab.",
        "highlighted_variables": [c.acc_latex for c in spec.coordinates] + coord_vars,
        "animation_focus": "ode",
    })

    return {
        "system_id": system_id,
        "system_name": spec.name,
        "method": "SymPy Symbolic Lagrangian & Newtonian Derivation",
        "generalized_coordinates": coord_names,
        "kinetic_energy": T_fmt,
        "potential_energy": V_fmt,
        "lagrangian": L_fmt,
        "hamiltonian": H_fmt,
        "conjugate_momenta": momentum_exprs,
        "newtonian_formulation": newtonian_notes,
        "governing_equations": governing_equations,
        "state_space_equations": state_space_equations,
        "linearized_equations": linearized_equations,
        "numeric_equations": numeric_substituted,
        "steps": steps,
        "visual_steps": visual_steps,
    }


def _derive_euler_rigid_body(parameter_values: dict[str, float] | None = None) -> dict[str, Any]:
    """Derive 3D torque-free rigid body Euler equations using SymPy vector algebra."""
    from sympy.physics.mechanics import dynamicsymbols

    t = dynamicsymbols._t
    I1 = sp.Symbol("I1", real=True, positive=True)
    I2 = sp.Symbol("I2", real=True, positive=True)
    I3 = sp.Symbol("I3", real=True, positive=True)
    wx_f = sp.Function("wx")(t)
    wy_f = sp.Function("wy")(t)
    wz_f = sp.Function("wz")(t)

    N = ReferenceFrame("N")
    B = ReferenceFrame("B")
    omega_vec = wx_f * B.x + wy_f * B.y + wz_f * B.z
    B.set_ang_vel(N, omega_vec)

    L_vec = I1 * wx_f * B.x + I2 * wy_f * B.y + I3 * wz_f * B.z
    dL_dt_inertial = L_vec.dt(N)

    subs, symbol_names = _build_notation_maps(
        t,
        ["wx", "wy", "wz"],
        {"wx": r"\omega_x", "wy": r"\omega_y", "wz": r"\omega_z"},
    )
    # Use clean first-derivative symbols for angular acceleration
    wx_sym, wy_sym, wz_sym = sp.Symbol("wx", real=True), sp.Symbol("wy", real=True), sp.Symbol("wz", real=True)
    wxd_sym, wyd_sym, wzd_sym = sp.Symbol("wx_dot", real=True), sp.Symbol("wy_dot", real=True), sp.Symbol("wz_dot", real=True)
    symbol_names.update({
        I1: "I_1", I2: "I_2", I3: "I_3",
        wx_sym: r"\omega_x", wy_sym: r"\omega_y", wz_sym: r"\omega_z",
        wxd_sym: r"\dot{\omega}_x", wyd_sym: r"\dot{\omega}_y", wzd_sym: r"\dot{\omega}_z",
    })

    eq_x = sp.Eq(dL_dt_inertial.dot(B.x), 0)
    eq_y = sp.Eq(dL_dt_inertial.dot(B.y), 0)
    eq_z = sp.Eq(dL_dt_inertial.dot(B.z), 0)

    dw_dots = [sp.diff(wx_f, t), sp.diff(wy_f, t), sp.diff(wz_f, t)]
    sol = sp.solve([eq_x, eq_y, eq_z], dw_dots, dict=True)[0]

    T_rot = sp.Rational(1, 2) * (I1 * wx_f**2 + I2 * wy_f**2 + I3 * wz_f**2)
    L_sq = (I1 * wx_f) ** 2 + (I2 * wy_f) ** 2 + (I3 * wz_f) ** 2

    T_fmt = _format_pair(T_rot, subs, symbol_names)
    L_sq_fmt = _format_pair(L_sq, subs, symbol_names)

    coords = [("wx", r"\omega_x", wx_f), ("wy", r"\omega_y", wy_f), ("wz", r"\omega_z", wz_f)]
    governing_equations: list[dict[str, Any]] = []
    for name, tex, fn in coords:
        rhs = sol[sp.diff(fn, t)]
        rhs_fmt = _format_pair(rhs, subs, symbol_names)
        governing_equations.append({
            "coordinate": name,
            "acceleration_symbol": f"{name}_dot",
            "implicit_latex": rf"I_{name[-1]} \dot{{{tex}}} + (\boldsymbol{{\omega}} \times \mathbf{{L}})_{name[-1]} = 0",
            "implicit_expr": f"{name}_dot - ({rhs_fmt['expr']}) = 0",
            "explicit_latex": rf"\dot{{{tex}}} = {rhs_fmt['latex']}",
            "explicit_expr": f"{name}_dot = {rhs_fmt['expr']}",
            "rhs_expr": rhs_fmt["expr"],
            "rhs_latex": rhs_fmt["latex"],
        })

    steps = [
        {
            "step": 1,
            "title": "Body-Frame Angular Velocity & Angular Momentum",
            "description": "Express angular momentum in principal body-frame coordinates.",
            "equations": [
                {"label": "Angular Velocity", "latex": r"\boldsymbol{\omega} = \omega_x \hat{b}_1 + \omega_y \hat{b}_2 + \omega_z \hat{b}_3"},
                {"label": "Angular Momentum", "latex": r"\mathbf{L} = I_1 \omega_x \hat{b}_1 + I_2 \omega_y \hat{b}_2 + I_3 \omega_z \hat{b}_3"},
            ],
        },
        {
            "step": 2,
            "title": "Rotational Kinetic Energy & Casimir Invariant",
            "description": "Identify conserved kinetic energy and squared angular momentum norm.",
            "equations": [
                {"label": "Rotational Kinetic Energy T", "latex": f"T = {T_fmt['latex']}", "expr": T_fmt["expr"]},
                {"label": "Squared Angular Momentum ||L||^2", "latex": f"\\|\\mathbf{{L}}\\|^2 = {L_sq_fmt['latex']}", "expr": L_sq_fmt["expr"]},
            ],
        },
        {
            "step": 3,
            "title": "Transport Theorem (Newton-Euler Equation)",
            "description": "Apply dL/dt|_N = dL/dt|_B + omega x L = 0 in SymPy reference frames.",
            "equations": [
                {"label": "Euler Equation", "latex": r"\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) = \mathbf{0}"},
            ],
        },
        {
            "step": 4,
            "title": "Solved Principal-Axis ODEs",
            "description": "Solve component-wise for angular accelerations.",
            "equations": [
                {"label": f"ODE ({g['coordinate']})", "latex": g["explicit_latex"], "expr": g["explicit_expr"]}
                for g in governing_equations
            ],
        },
    ]

    euler_visual_steps = [
        {
            "step": 1,
            "title": "Define Body-Frame Angular Velocity",
            "previous_latex": r"\text{Rigid Body in 3D Rotational Space}",
            "operation": "Align body basis axes b1, b2, b3 with principal axes of inertia.",
            "result_latex": r"\boldsymbol{\omega} = \omega_x \hat{b}_1 + \omega_y \hat{b}_2 + \omega_z \hat{b}_3",
            "plain_english": "Express angular velocity components along the principal axes fixed to the rotating rigid body.",
            "physical_interpretation": "Principal axes diagonalize the inertia tensor, removing products of inertia.",
            "highlighted_variables": [r"\omega_x", r"\omega_y", r"\omega_z"],
            "animation_focus": "coordinate",
        },
        {
            "step": 2,
            "title": "Construct Body Angular Momentum & Kinetic Energy",
            "previous_latex": r"\mathbf{I} = \operatorname{diag}(I_1, I_2, I_3)",
            "operation": "Compute principal angular momentum L = I*omega and rotational energy T = 1/2 omega . L.",
            "result_latex": rf"\mathbf{{L}} = I_1\omega_x\hat{{b}}_1 + I_2\omega_y\hat{{b}}_2 + I_3\omega_z\hat{{b}}_3, \quad T = {T_fmt['latex']}",
            "plain_english": "Combine inertia moments and spin rates to build angular momentum vector L and conserved energy T.",
            "physical_interpretation": "For torque-free motion, both energy T and norm ||L|| remain conserved invariants.",
            "highlighted_variables": ["I_1", "I_2", "I_3", r"\mathbf{L}"],
            "animation_focus": "kinetic",
        },
        {
            "step": 3,
            "title": "Apply Transport Theorem in Rotating Frame",
            "previous_latex": r"\left.\frac{d\mathbf{L}}{dt}\right|_N = \boldsymbol{\tau} = \mathbf{0}",
            "operation": "Use SymPy ReferenceFrame transport theorem dL/dt|_N = dL/dt|_B + omega x L.",
            "result_latex": r"\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) = \mathbf{0}",
            "plain_english": "Account for rotation of the body basis vectors when taking the inertial time derivative of L.",
            "physical_interpretation": "The gyroscopic cross product omega x L transfers spin between axes without external torque (Dzhanibekov effect).",
            "highlighted_variables": [r"\dot{\omega}_x", r"\dot{\omega}_y", r"\dot{\omega}_z"],
            "animation_focus": "geometry",
        },
        {
            "step": 4,
            "title": "Final Principal-Axis Euler Equations",
            "previous_latex": r"\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) = \mathbf{0}",
            "operation": "Project onto b1, b2, b3 and solve explicitly for omega_dot via SymPy.",
            "result_latex": r", \quad ".join(g["explicit_latex"] for g in governing_equations),
            "plain_english": "Obtain three coupled nonlinear first-order ODEs governing rigid-body attitude evolution.",
            "physical_interpretation": "Intermediate-axis spin (I1 < I2 < I3) exhibits unstable periodic flipping due to opposing sign couplings.",
            "highlighted_variables": [r"\dot{\omega}_x", r"\dot{\omega}_y", r"\dot{\omega}_z"],
            "animation_focus": "ode",
        },
    ]

    return {
        "system_id": "euler_rigid_body",
        "system_name": "3D Torque-Free Rigid Body",
        "method": "SymPy ReferenceFrame Newton-Euler Derivation",
        "generalized_coordinates": ["wx", "wy", "wz"],
        "kinetic_energy": T_fmt,
        "potential_energy": {"expr": "0", "latex": "0"},
        "lagrangian": T_fmt,
        "hamiltonian": T_fmt,
        "conjugate_momenta": [
            {"coordinate": "wx", "latex": r"L_1 = I_1 \omega_x", "expr": "I1*wx"},
            {"coordinate": "wy", "latex": r"L_2 = I_2 \omega_y", "expr": "I2*wy"},
            {"coordinate": "wz", "latex": r"L_3 = I_3 \omega_z", "expr": "I3*wz"},
        ],
        "newtonian_formulation": [
            {"label": "Torque-Free Euler Equations", "latex": r"\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega}) = \mathbf{0}"}
        ],
        "governing_equations": governing_equations,
        "state_space_equations": [
            {"state": g["coordinate"], "derivative_latex": g["explicit_latex"]} for g in governing_equations
        ],
        "linearized_equations": [],
        "numeric_equations": [],
        "steps": steps,
        "visual_steps": euler_visual_steps,
    }


def derive_custom_lagrangian(
    coordinates: list[str],
    kinetic_energy_expr: str,
    potential_energy_expr: str,
    generalized_forces: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Derive Euler-Lagrange equations symbolically from user-supplied T and V expressions."""
    if not coordinates:
        raise ValueError("At least one generalized coordinate is required.")

    t = sp.Symbol("t", real=True)
    q_funcs: dict[str, sp.Function] = {}
    q_dots: dict[str, sp.Expr] = {}
    q_ddots: dict[str, sp.Expr] = {}
    latex_bases: dict[str, str] = {}

    parse_locals: dict[str, Any] = {"t": t}
    for name in coordinates:
        clean_name = name.strip()
        fn = sp.Function(clean_name)(t)
        qd = sp.diff(fn, t)
        q_funcs[clean_name] = fn
        q_dots[clean_name] = qd
        q_ddots[clean_name] = sp.diff(qd, t)
        latex_bases[clean_name] = clean_name if len(clean_name) <= 2 else f"\\text{{{clean_name}}}"
        parse_locals[clean_name] = fn
        parse_locals[f"{clean_name}_dot"] = qd

    T_expr = _safe_parse_symbolic(kinetic_energy_expr, parse_locals)
    V_expr = _safe_parse_symbolic(potential_energy_expr, parse_locals)
    L = sp.simplify(T_expr - V_expr)

    subs, symbol_names = _build_notation_maps(t, list(q_funcs.keys()), latex_bases)

    el_equations: list[sp.Eq] = []
    steps: list[dict[str, Any]] = [
        {
            "step": 1,
            "title": "Parsed Energy Functions & Lagrangian",
            "description": "Constructed L = T - V from user-supplied symbolic expressions.",
            "equations": [
                {"label": "T", "latex": f"T = {_format_pair(T_expr, subs, symbol_names)['latex']}"},
                {"label": "V", "latex": f"V = {_format_pair(V_expr, subs, symbol_names)['latex']}"},
                {"label": "L", "latex": f"L = {_format_pair(L, subs, symbol_names)['latex']}"},
            ],
        }
    ]

    el_details: list[dict[str, str]] = []
    for name in q_funcs:
        dL_dq = sp.simplify(sp.diff(L, q_funcs[name]))
        dL_dqd = sp.simplify(sp.diff(L, q_dots[name]))
        ddt = sp.simplify(sp.diff(dL_dqd, t))
        Q_text = (generalized_forces or {}).get(name, "0")
        Q_expr = _safe_parse_symbolic(Q_text, parse_locals)
        lhs = sp.trigsimp(sp.simplify(ddt - dL_dq))
        el_equations.append(sp.Eq(lhs, Q_expr))
        el_details.append({
            "label": f"Euler-Lagrange ({name})",
            "latex": f"{_format_pair(lhs, subs, symbol_names)['latex']} = {_format_pair(Q_expr, subs, symbol_names)['latex']}",
        })

    steps.append({
        "step": 2,
        "title": "Euler-Lagrange Equations",
        "description": "Computed partial and total time derivatives via SymPy.",
        "equations": el_details,
    })

    qdd_list = [q_ddots[name] for name in q_funcs]
    solved = sp.solve(el_equations, qdd_list, dict=True)
    governing: list[dict[str, str]] = []
    if solved:
        for name in q_funcs:
            rhs = sp.trigsimp(sp.simplify(solved[0][q_ddots[name]]))
            rhs_fmt = _format_pair(rhs, subs, symbol_names)
            governing.append({
                "coordinate": name,
                "explicit_latex": rf"\ddot{{{latex_bases[name]}}} = {rhs_fmt['latex']}",
                "explicit_expr": f"{name}_ddot = {rhs_fmt['expr']}",
            })
        steps.append({
            "step": 3,
            "title": "Solved Governing Equations",
            "description": "Isolated generalized accelerations.",
            "equations": [{"label": g["coordinate"], "latex": g["explicit_latex"]} for g in governing],
        })

    T_p = _format_pair(T_expr, subs, symbol_names)
    V_p = _format_pair(V_expr, subs, symbol_names)
    L_p = _format_pair(L, subs, symbol_names)
    custom_visual_steps = [
        {
            "step": 1,
            "title": "Parse Symbolic Kinetic & Potential Energy",
            "previous_latex": r"\mathbf{q} = [" + ", ".join(latex_bases.values()) + "]",
            "operation": "Parse user expressions T and V in terms of q(t) and q_dot(t).",
            "result_latex": rf"T = {T_p['latex']}, \quad V = {V_p['latex']}",
            "plain_english": "SymPy parses custom energy expressions into time-dependent variational functions.",
            "physical_interpretation": "Defines inertial kinetic energy and conservative potential landscape.",
            "highlighted_variables": list(latex_bases.values()),
            "animation_focus": "kinetic",
        },
        {
            "step": 2,
            "title": "Form Custom Lagrangian L = T - V",
            "previous_latex": rf"T = {T_p['latex']}, \quad V = {V_p['latex']}",
            "operation": "Construct symbolic difference L = simplify(T - V).",
            "result_latex": f"L = {L_p['latex']}",
            "plain_english": "Combines kinetic minus potential energy into the Lagrangian scalar.",
            "physical_interpretation": "All variational derivatives act directly on this custom L.",
            "highlighted_variables": list(latex_bases.values()),
            "animation_focus": "lagrangian",
        },
        {
            "step": 3,
            "title": "Apply Euler-Lagrange Differentiation",
            "previous_latex": f"L = {L_p['latex']}",
            "operation": "Compute d/dt(dL/dq_dot) - dL/dq = Q_nc via SymPy.",
            "result_latex": r", \quad ".join(d["latex"] for d in el_details),
            "plain_english": "Evaluates generalized momenta and restoring force derivatives dynamically.",
            "physical_interpretation": "Produces the coupled differential balance equations.",
            "highlighted_variables": list(latex_bases.values()),
            "animation_focus": "equilibrium",
        },
    ]
    if governing:
        custom_visual_steps.append({
            "step": 4,
            "title": "Solve Governing Differential Equations",
            "previous_latex": r", \quad ".join(d["latex"] for d in el_details),
            "operation": "Solve symbolically for generalized accelerations q_ddot.",
            "result_latex": r", \quad ".join(g["explicit_latex"] for g in governing),
            "plain_english": "Isolates each coordinate acceleration explicitly.",
            "physical_interpretation": "Ready for state-space numerical integration.",
            "highlighted_variables": [rf"\ddot{{{b}}}" for b in latex_bases.values()],
            "animation_focus": "ode",
        })

    return {
        "system_id": "custom",
        "system_name": "Custom Lagrangian System",
        "kinetic_energy": T_p,
        "potential_energy": V_p,
        "lagrangian": L_p,
        "governing_equations": governing,
        "steps": steps,
        "visual_steps": custom_visual_steps,
    }


def symbolic_calculus_operation(
    expression: str,
    operation: str,
    variable: str = "t",
) -> dict[str, str]:
    """Perform symbolic differentiation, integration, or simplification using SymPy."""
    var = sp.Symbol(variable, real=True)
    expr = _safe_parse_symbolic(expression, {variable: var})

    var_latex = sp.latex(var)
    op = operation.lower().strip()
    if op == "differentiate":
        result = sp.simplify(sp.diff(expr, var))
        op_latex = rf"\frac{{d}}{{d{var_latex}}}\left({sp.latex(expr)}\right) = {sp.latex(result)}"
    elif op == "integrate":
        result = sp.simplify(sp.integrate(expr, var))
        op_latex = rf"\int \left({sp.latex(expr)}\right)\,d{var_latex} = {sp.latex(result)} + C"
    elif op == "simplify":
        result = sp.trigsimp(sp.simplify(expr))
        op_latex = rf"\text{{simplify}}\left({sp.latex(expr)}\right) = {sp.latex(result)}"
    elif op == "expand":
        result = sp.expand(expr)
        op_latex = rf"\text{{expand}}\left({sp.latex(expr)}\right) = {sp.latex(result)}"
    else:
        raise ValueError(f"Unsupported symbolic operation '{operation}'. Choose differentiate, integrate, simplify, or expand.")

    return {
        "input_expr": str(expr),
        "input_latex": sp.latex(expr),
        "operation": op,
        "variable": variable,
        "result_expr": str(result),
        "result_latex": sp.latex(result),
        "equation_latex": op_latex,
    }
