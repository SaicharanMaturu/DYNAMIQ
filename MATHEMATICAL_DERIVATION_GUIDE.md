# DYNAMIQ Mathematical Derivation Guide

## 1. Symbolic Architecture (`backend/app/engines/derivation.py`)
DYNAMIQ's Mathematical Derivation Engine computes symbolic expressions dynamically using SymPy (`sp.Function`, `sp.diff`, `sp.simplify`, `sp.trigsimp`, `sp.solve`) rather than hardcoding answers. Every system and custom Lagrangian formulation returns both legacy structured fields (`steps`) and rich step-by-step visualization metadata (`visual_steps`).

### Standard Visual Step Schema (`VisualDerivationStep`)
Each derivation step serialized to `POST /api/derivation/derive` and `POST /api/derivation/custom` includes:
- `step`: 1-based step index
- `title`: Concise stage headline
- `previous_latex`: Symbolic state prior to the current algebraic/calculus transformation
- `operation`: Description of the symbolic SymPy operation executed
- `result_latex`: Resulting transformed expression
- `plain_english`: Intuitive explanation of the transformation
- `physical_interpretation`: Meaning in classical mechanics terms
- `highlighted_variables`: Array of LaTeX symbols emphasized in the step
- `animation_focus`: Concept key (`coordinate`, `geometry`, `kinetic`, `potential`, `equilibrium`, `damping`, `ode`) synchronized with `PhysicsScene3D` on `/derivation`.

## 2. Example: Complete 9-Step Simple Pendulum Derivation
When `derive_system_equations("simple_pendulum")` executes in SymPy:
1. **Define Generalized Coordinates**: Chooses $q = \theta(t)$ (1 DoF). Focus: `coordinate`.
2. **Kinematics & Geometric Relations**: Computes planar kinematics $x = l\sin\theta$, $y = -l\cos\theta$, tangent speed $|\mathbf{v}| = l\dot{\theta}$. Focus: `geometry`.
3. **Derive Kinetic Energy**: SymPy forms $T = \frac{1}{2} m l^2 \dot{\theta}^2$. Focus: `kinetic`.
4. **Derive Potential Energy**: SymPy forms $V = m g l (1 - \cos\theta)$. Focus: `potential`.
5. **Construct the Lagrangian**: Forms $L = T - V = \frac{1}{2} m l^2 \dot{\theta}^2 - m g l (1 - \cos\theta)$. Focus: `equilibrium`.
6. **Apply the Euler-Lagrange Equation**: Applies $\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{\theta}}\right) - \frac{\partial L}{\partial \theta} = Q_\theta^{\text{nc}}$, with viscous pivot damping $Q_\theta^{\text{nc}} = -b\dot{\theta}$.
7. **Evaluate Symbolic Derivatives**: SymPy evaluates $\frac{\partial L}{\partial \dot{\theta}} = m l^2 \dot{\theta}$, $\frac{d}{dt}(\frac{\partial L}{\partial \dot{\theta}}) = m l^2 \ddot{\theta}$, and $\frac{\partial L}{\partial \theta} = -m g l \sin\theta$. Focus: `kinetic`.
8. **Algebraic & Trigonometric Simplification**: Assembles $m l^2 \ddot{\theta} + m g l \sin\theta + b\dot{\theta} = 0$. Focus: `equilibrium`.
9. **Final Governing Equation(s) of Motion**: Solves symbolically via `sp.solve` for $\ddot{\theta}$ yielding $\ddot{\theta} = -\frac{b}{m l^2}\dot{\theta} - \frac{g}{l}\sin\theta$ (`numeric_equations` and small-angle `linearized_equations` also provided). Focus: `ode`.

## 3. Supported Variational & Vector Systems
- **Generalized Euler-Lagrange Systems (9 Visual Steps):** Projectile Motion, Spring-Mass System, Damped & Forced Spring-Mass System, Simple Pendulum, Double Pendulum (2-DoF matrix inversion via `sp.solve`), and Rotating Rigid Body.
- **3D Torque-Free Rigid Body (`euler_rigid_body`, 4 Visual Steps):** Uses `sympy.physics.mechanics.ReferenceFrame` and `dynamicsymbols._t` to differentiate angular momentum $\mathbf{L} = I_1\omega_x\hat{b}_x + I_2\omega_y\hat{b}_y + I_3\omega_z\hat{b}_z$ in the inertial frame: $\frac{^N d\mathbf{L}}{dt} = \frac{^B d\mathbf{L}}{dt} + \boldsymbol{\omega}\times\mathbf{L} = \mathbf{0}$, deriving Euler's rotational equations.
- **Custom Lagrangian Builder (`/api/derivation/custom`):** Parses arbitrary symbolic $T$, $V$, coordinates, and generalized forces (e.g., Duffing oscillator $V = \frac{1}{2}kq^2 + \frac{1}{4}\beta q^4$) into 4 interactive visual steps.
- **Symbolic Calculus Workbench (`/api/derivation/calculus`):** Performs dynamic SymPy `differentiate`, `integrate`, `simplify`, and `expand` queries.
