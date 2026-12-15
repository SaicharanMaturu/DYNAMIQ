"""Authoritative catalog of physics domains and mechanical systems for DYNAMIQ."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


PHYSICS_DOMAINS: list[dict[str, Any]] = [
    {
        "id": "kinematics",
        "name": "Kinematics",
        "summary": "Geometric description of motion via position, velocity, and acceleration without reference to forces.",
        "key_quantities": ["r(t)", "v(t) = dr/dt", "a(t) = d^2r/dt^2", "theta(t)", "omega(t)"],
        "systems": ["projectile", "spring_mass", "simple_pendulum", "rotating_rigid_body"],
    },
    {
        "id": "newtonian_dynamics",
        "name": "Newtonian Dynamics",
        "summary": "Evolution of motion governed by net forces and inertial mass: F_net = m * a.",
        "key_quantities": ["F_net", "m", "a", "p = m*v"],
        "systems": ["projectile", "spring_mass", "damped_spring_mass", "simple_pendulum"],
    },
    {
        "id": "rotational_mechanics",
        "name": "Rotational Mechanics",
        "summary": "Rigid-body rotation about fixed axes or in 3D principal frames governed by torque and inertia.",
        "key_quantities": ["I", "tau", "alpha", "omega", "L = I*omega"],
        "systems": ["simple_pendulum", "double_pendulum", "rotating_rigid_body", "euler_rigid_body"],
    },
    {
        "id": "work_energy_power",
        "name": "Work, Energy and Power",
        "summary": "Exchange between kinetic and potential energy and mechanical power transfer by non-conservative forces.",
        "key_quantities": ["T", "V", "E = T + V", "W_nc", "P = F . v"],
        "systems": ["projectile", "spring_mass", "damped_spring_mass", "simple_pendulum", "double_pendulum", "rotating_rigid_body"],
    },
    {
        "id": "linear_momentum",
        "name": "Linear Momentum",
        "summary": "Conservation of momentum in force-free directions and impulse-momentum theorem under external forces.",
        "key_quantities": ["p = m*v", "dp/dt = F_ext", "J = integral(F dt)"],
        "systems": ["projectile", "spring_mass", "damped_spring_mass"],
    },
    {
        "id": "angular_momentum",
        "name": "Angular Momentum",
        "summary": "Conservation of angular momentum when net external torque vanishes and Euler rotational coupling.",
        "key_quantities": ["L = r x p", "L = I*omega", "dL/dt = tau_ext"],
        "systems": ["simple_pendulum", "double_pendulum", "rotating_rigid_body", "euler_rigid_body"],
    },
    {
        "id": "shm",
        "name": "Oscillations and Simple Harmonic Motion",
        "summary": "Periodic motion under linear restoring forces with characteristic natural frequency omega_0.",
        "key_quantities": ["omega_0 = sqrt(k/m)", "T_period = 2*pi/omega_0", "A", "phi"],
        "systems": ["spring_mass", "simple_pendulum"],
    },
    {
        "id": "damped_forced",
        "name": "Damped and Forced Oscillations",
        "summary": "Energy dissipation via viscous damping and resonant response under harmonic external excitation.",
        "key_quantities": ["zeta = c / (2*sqrt(m*k))", "Q_factor", "F0", "omega_d"],
        "systems": ["damped_spring_mass"],
    },
    {
        "id": "nonlinear_dynamics",
        "name": "Nonlinear Dynamics",
        "summary": "Systems with non-quadratic potentials, trigonometric couplings, phase-space bifurcations, and chaos.",
        "key_quantities": ["Phase portrait", "Separatrix", "Sensitivity to ICs", "Anharmonicity"],
        "systems": ["simple_pendulum", "double_pendulum", "euler_rigid_body"],
    },
    {
        "id": "lagrangian_mechanics",
        "name": "Lagrangian Mechanics",
        "summary": "Variational formulation using generalized coordinates, L = T - V, and the Euler-Lagrange equations.",
        "key_quantities": ["q_i", "q_dot_i", "L = T - V", "d/dt(dL/dq_dot) - dL/dq = Q_nc"],
        "systems": ["projectile", "spring_mass", "damped_spring_mass", "simple_pendulum", "double_pendulum", "rotating_rigid_body"],
    },
    {
        "id": "multibody_dynamics",
        "name": "Multibody Dynamics",
        "summary": "Coupled rigid and articulated bodies constrained through holonomic coordinate kinematics.",
        "key_quantities": ["M(q) q_ddot + C(q, q_dot) + G(q) = Q", "Constraint kinematics"],
        "systems": ["double_pendulum"],
    },
]


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    label: str
    symbol_latex: str
    unit: str
    default: float
    min_val: float
    max_val: float
    description: str


@dataclass(frozen=True)
class CoordinateSpec:
    name: str
    vel_name: str
    acc_name: str
    symbol_latex: str
    vel_latex: str
    acc_latex: str
    unit: str
    default_pos: float
    default_vel: float
    description: str


@dataclass(frozen=True)
class MechanicalSystemSpec:
    id: str
    name: str
    subtitle: str
    description: str
    domains: list[str]
    dof: int
    coordinates: list[CoordinateSpec]
    parameters: list[ParameterSpec]
    has_analytical_solution: bool
    analytical_note: str
    assumptions: list[str]
    default_duration: float
    default_dt: float
    supports_3d_euler: bool = False
    extra_state_vars: list[str] = field(default_factory=list)


MECHANICAL_SYSTEMS: dict[str, MechanicalSystemSpec] = {
    "projectile": MechanicalSystemSpec(
        id="projectile",
        name="Projectile Motion",
        subtitle="2D Planar Ballistics with Optional Linear Drag",
        description=(
            "Point mass moving under uniform downward gravity and optional linear aerodynamic drag "
            "F_drag = -c_drag * v in the vertical x-y plane."
        ),
        domains=["Kinematics", "Newtonian Dynamics", "Work, Energy and Power", "Linear Momentum", "Lagrangian Mechanics"],
        dof=2,
        coordinates=[
            CoordinateSpec("x", "vx", "ax", "x", r"\dot{x}", r"\ddot{x}", "m", 0.0, 12.0, "Horizontal position"),
            CoordinateSpec("y", "vy", "ay", "y", r"\dot{y}", r"\ddot{y}", "m", 0.0, 16.0, "Vertical position"),
        ],
        parameters=[
            ParameterSpec("m", "Mass", "m", "kg", 1.0, 0.05, 100.0, "Projectile mass"),
            ParameterSpec("g", "Gravity", "g", "m/s^2", 9.81, 0.1, 30.0, "Gravitational acceleration"),
            ParameterSpec("c_drag", "Linear Drag", "c_{drag}", "kg/s", 0.0, 0.0, 5.0, "Linear air resistance coefficient"),
        ],
        has_analytical_solution=True,
        analytical_note="Exact closed-form parabolic solution for c_drag = 0 and exact exponential solution for linear c_drag > 0.",
        assumptions=[
            "Uniform gravitational field g in -y direction",
            "Point-mass approximation (no Magnus spin or lift)",
            "Optional linear viscous drag F_d = -c_drag * v",
        ],
        default_duration=3.5,
        default_dt=0.01,
    ),
    "spring_mass": MechanicalSystemSpec(
        id="spring_mass",
        name="Spring-Mass System",
        subtitle="Undamped Simple Harmonic Oscillator",
        description=(
            "Frictionless mass attached to a linear Hookean spring of stiffness k oscillating "
            "along a single horizontal axis."
        ),
        domains=[
            "Kinematics",
            "Newtonian Dynamics",
            "Work, Energy and Power",
            "Linear Momentum",
            "Oscillations and Simple Harmonic Motion",
            "Lagrangian Mechanics",
        ],
        dof=1,
        coordinates=[
            CoordinateSpec("x", "vx", "ax", "x", r"\dot{x}", r"\ddot{x}", "m", 1.0, 0.0, "Displacement from equilibrium"),
        ],
        parameters=[
            ParameterSpec("m", "Mass", "m", "kg", 1.0, 0.05, 50.0, "Oscillating mass"),
            ParameterSpec("k", "Spring Stiffness", "k", "N/m", 16.0, 0.1, 500.0, "Hookean spring constant"),
        ],
        has_analytical_solution=True,
        analytical_note="Exact harmonic solution x(t) = x0*cos(omega0*t) + (v0/omega0)*sin(omega0*t), omega0 = sqrt(k/m).",
        assumptions=[
            "Linear Hooke's law restoring force F = -k*x",
            "Massless spring and zero friction/damping",
            "1D translational motion along x",
        ],
        default_duration=6.0,
        default_dt=0.01,
    ),
    "damped_spring_mass": MechanicalSystemSpec(
        id="damped_spring_mass",
        name="Damped Spring-Mass System",
        subtitle="Viscously Damped & Optionally Forced Harmonic Oscillator",
        description=(
            "Linear spring-mass oscillator with viscous damping c and optional harmonic external excitation F0*cos(omega_d*t)."
        ),
        domains=[
            "Newtonian Dynamics",
            "Work, Energy and Power",
            "Linear Momentum",
            "Oscillations and Simple Harmonic Motion",
            "Damped and Forced Oscillations",
            "Lagrangian Mechanics",
        ],
        dof=1,
        coordinates=[
            CoordinateSpec("x", "vx", "ax", "x", r"\dot{x}", r"\ddot{x}", "m", 1.0, 0.0, "Displacement from equilibrium"),
        ],
        parameters=[
            ParameterSpec("m", "Mass", "m", "kg", 1.0, 0.05, 50.0, "Oscillating mass"),
            ParameterSpec("k", "Spring Stiffness", "k", "N/m", 16.0, 0.1, 500.0, "Hookean spring constant"),
            ParameterSpec("c", "Damping Coefficient", "c", "N*s/m", 0.8, 0.0, 50.0, "Linear viscous damping constant"),
            ParameterSpec("F0", "Forcing Amplitude", "F_0", "N", 0.0, 0.0, 50.0, "Harmonic driving amplitude"),
            ParameterSpec("omega_d", "Driving Frequency", r"\omega_d", "rad/s", 3.0, 0.1, 30.0, "Harmonic driving angular frequency"),
        ],
        has_analytical_solution=True,
        analytical_note="Exact analytical solution across underdamped, critically damped, overdamped, and forced harmonic regimes.",
        assumptions=[
            "Linear viscous damping force F_d = -c * v",
            "Optional external sinusoidal force F(t) = F0 * cos(omega_d * t)",
            "Total mechanical energy E = T + V is NOT conserved when c > 0 or F0 != 0",
        ],
        default_duration=10.0,
        default_dt=0.01,
    ),
    "simple_pendulum": MechanicalSystemSpec(
        id="simple_pendulum",
        name="Simple Pendulum",
        subtitle="Nonlinear Planar Gravity Pendulum",
        description=(
            "Point mass suspended on a rigid massless rod of length l pivoting under gravity g "
            "with optional viscous pivot damping b."
        ),
        domains=[
            "Kinematics",
            "Newtonian Dynamics",
            "Rotational Mechanics",
            "Work, Energy and Power",
            "Angular Momentum",
            "Oscillations and Simple Harmonic Motion",
            "Nonlinear Dynamics",
            "Lagrangian Mechanics",
        ],
        dof=1,
        coordinates=[
            CoordinateSpec("theta", "omega", "alpha", r"\theta", r"\dot{\theta}", r"\ddot{\theta}", "rad", 0.8, 0.0, "Angular displacement from downward vertical"),
        ],
        parameters=[
            ParameterSpec("m", "Bob Mass", "m", "kg", 1.0, 0.05, 50.0, "Pendulum bob mass"),
            ParameterSpec("l", "Rod Length", "l", "m", 1.0, 0.1, 10.0, "Rigid rod length"),
            ParameterSpec("g", "Gravity", "g", "m/s^2", 9.81, 0.1, 30.0, "Gravitational acceleration"),
            ParameterSpec("b", "Pivot Damping", "b", "N*m*s/rad", 0.0, 0.0, 5.0, "Viscous rotational damping torque coefficient"),
        ],
        has_analytical_solution=True,
        analytical_note="Small-angle linearized analytical solution provided as reference; exact nonlinear dynamics require elliptic integrals or numerical integration.",
        assumptions=[
            "Massless, inextensible rigid rod of length l",
            "Point mass bob concentrated at rod tip",
            "Planar motion without pivot translation",
        ],
        default_duration=10.0,
        default_dt=0.01,
    ),
    "double_pendulum": MechanicalSystemSpec(
        id="double_pendulum",
        name="Double Pendulum",
        subtitle="Coupled Chaotic 2-DoF Multibody System",
        description=(
            "Two point masses connected sequentially by rigid massless rods in a vertical plane, "
            "exhibiting nonlinear inertial coupling and deterministic chaos at high energy."
        ),
        domains=[
            "Kinematics",
            "Rotational Mechanics",
            "Work, Energy and Power",
            "Angular Momentum",
            "Nonlinear Dynamics",
            "Lagrangian Mechanics",
            "Multibody Dynamics",
        ],
        dof=2,
        coordinates=[
            CoordinateSpec("theta1", "omega1", "alpha1", r"\theta_1", r"\dot{\theta}_1", r"\ddot{\theta}_1", "rad", 1.5, 0.0, "Upper link angle from vertical"),
            CoordinateSpec("theta2", "omega2", "alpha2", r"\theta_2", r"\dot{\theta}_2", r"\ddot{\theta}_2", "rad", 2.0, 0.0, "Lower link angle from vertical"),
        ],
        parameters=[
            ParameterSpec("m1", "Upper Mass", "m_1", "kg", 1.0, 0.05, 20.0, "Mass of upper pendulum bob"),
            ParameterSpec("m2", "Lower Mass", "m_2", "kg", 1.0, 0.05, 20.0, "Mass of lower pendulum bob"),
            ParameterSpec("l1", "Upper Length", "l_1", "m", 1.0, 0.1, 5.0, "Length of upper link"),
            ParameterSpec("l2", "Lower Length", "l_2", "m", 1.0, 0.1, 5.0, "Length of lower link"),
            ParameterSpec("g", "Gravity", "g", "m/s^2", 9.81, 0.1, 30.0, "Gravitational acceleration"),
        ],
        has_analytical_solution=False,
        analytical_note="Non-integrable chaotic system; validated via high-order DOP853 / step-halving convergence and exact energy conservation T + V.",
        assumptions=[
            "Frictionless hinges and massless rigid rods",
            "Point masses m1, m2 in vertical plane",
            "Conservative system: total mechanical energy T + V is conserved",
        ],
        default_duration=10.0,
        default_dt=0.005,
    ),
    "rotating_rigid_body": MechanicalSystemSpec(
        id="rotating_rigid_body",
        name="Rotating Rigid Body",
        subtitle="Fixed-Axis Rotational Dynamics with Torque & Damping",
        description=(
            "Rigid rotor with moment of inertia I rotating about a fixed principal axis under applied torque tau "
            "and optional viscous rotational drag b_rot."
        ),
        domains=[
            "Kinematics",
            "Rotational Mechanics",
            "Work, Energy and Power",
            "Angular Momentum",
            "Lagrangian Mechanics",
        ],
        dof=1,
        coordinates=[
            CoordinateSpec("theta", "omega", "alpha", r"\theta", r"\dot{\theta}", r"\ddot{\theta}", "rad", 0.0, 5.0, "Angular orientation"),
        ],
        parameters=[
            ParameterSpec("I", "Moment of Inertia", "I", "kg*m^2", 2.0, 0.05, 100.0, "Rotational inertia about fixed axis"),
            ParameterSpec("tau", "Applied Torque", r"\tau", "N*m", 1.5, -50.0, 50.0, "Constant external torque"),
            ParameterSpec("b_rot", "Rotational Damping", "b_{rot}", "N*m*s/rad", 0.2, 0.0, 10.0, "Viscous rotational drag coefficient"),
        ],
        has_analytical_solution=True,
        analytical_note="Exact quadratic / exponential analytical solution for theta(t) and omega(t).",
        assumptions=[
            "Rigid body rotating about a fixed principal symmetry axis",
            "Constant scalar moment of inertia I",
            "Angular momentum L_z = I*omega is conserved iff tau = 0 and b_rot = 0",
        ],
        default_duration=8.0,
        default_dt=0.01,
    ),
    "euler_rigid_body": MechanicalSystemSpec(
        id="euler_rigid_body",
        name="3D Torque-Free Rigid Body",
        subtitle="Euler Principal-Axis Rotational Mechanics & Intermediate Axis Instability",
        description=(
            "3D asymmetric rigid body with principal inertias I1 < I2 < I3 rotating freely without external torque, "
            "governed by Euler's rotational equations and conserving both rotational KE and ||L||."
        ),
        domains=[
            "Rotational Mechanics",
            "Work, Energy and Power",
            "Angular Momentum",
            "Nonlinear Dynamics",
        ],
        dof=3,
        coordinates=[
            CoordinateSpec("wx", "wx_dot", "wx_ddot", r"\omega_x", r"\dot{\omega}_x", r"\ddot{\omega}_x", "rad/s", 0.1, 0.0, "Body-frame x angular velocity"),
            CoordinateSpec("wy", "wy_dot", "wy_ddot", r"\omega_y", r"\dot{\omega}_y", r"\ddot{\omega}_y", "rad/s", 5.0, 0.0, "Body-frame y angular velocity (intermediate axis)"),
            CoordinateSpec("wz", "wz_dot", "wz_ddot", r"\omega_z", r"\dot{\omega}_z", r"\ddot{\omega}_z", "rad/s", 0.1, 0.0, "Body-frame z angular velocity"),
        ],
        parameters=[
            ParameterSpec("I1", "Principal Inertia I1", "I_1", "kg*m^2", 1.0, 0.1, 50.0, "Principal inertia about x-axis"),
            ParameterSpec("I2", "Principal Inertia I2", "I_2", "kg*m^2", 2.0, 0.1, 50.0, "Principal inertia about y-axis"),
            ParameterSpec("I3", "Principal Inertia I3", "I_3", "kg*m^2", 3.0, 0.1, 50.0, "Principal inertia about z-axis"),
        ],
        has_analytical_solution=False,
        analytical_note="Integrable in Jacobi elliptic functions; validated numerically via exact invariance of T_rot and ||L||^2.",
        assumptions=[
            "Zero external torque (tau_ext = 0)",
            "Principal body-frame coordinate axes",
            "Both rotational kinetic energy and squared angular momentum magnitude ||L||^2 are invariants",
        ],
        default_duration=12.0,
        default_dt=0.01,
        supports_3d_euler=True,
    ),
}


def get_system_spec(system_id: str) -> MechanicalSystemSpec:
    if system_id not in MECHANICAL_SYSTEMS:
        raise ValueError(f"Unknown mechanical system '{system_id}'. Available: {list(MECHANICAL_SYSTEMS.keys())}")
    return MECHANICAL_SYSTEMS[system_id]


def default_parameters(system_id: str) -> dict[str, float]:
    spec = get_system_spec(system_id)
    return {p.name: p.default for p in spec.parameters}


def default_initial_conditions(system_id: str) -> dict[str, float]:
    spec = get_system_spec(system_id)
    if spec.supports_3d_euler:
        return {c.name: c.default_pos for c in spec.coordinates}
    ic: dict[str, float] = {}
    for c in spec.coordinates:
        ic[c.name] = c.default_pos
        ic[c.vel_name] = c.default_vel
    return ic


def serialize_system_catalog() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for spec in MECHANICAL_SYSTEMS.values():
        items.append({
            "id": spec.id,
            "name": spec.name,
            "subtitle": spec.subtitle,
            "description": spec.description,
            "domains": spec.domains,
            "dof": spec.dof,
            "coordinates": [
                {
                    "name": c.name,
                    "vel_name": c.vel_name,
                    "acc_name": c.acc_name,
                    "symbol_latex": c.symbol_latex,
                    "vel_latex": c.vel_latex,
                    "acc_latex": c.acc_latex,
                    "unit": c.unit,
                    "default_pos": c.default_pos,
                    "default_vel": c.default_vel,
                    "description": c.description,
                }
                for c in spec.coordinates
            ],
            "parameters": [
                {
                    "name": p.name,
                    "label": p.label,
                    "symbol_latex": p.symbol_latex,
                    "unit": p.unit,
                    "default": p.default,
                    "min": p.min_val,
                    "max": p.max_val,
                    "description": p.description,
                }
                for p in spec.parameters
            ],
            "has_analytical_solution": spec.has_analytical_solution,
            "analytical_note": spec.analytical_note,
            "assumptions": spec.assumptions,
            "default_duration": spec.default_duration,
            "default_dt": spec.default_dt,
            "supports_3d_euler": spec.supports_3d_euler,
        })
    return items
