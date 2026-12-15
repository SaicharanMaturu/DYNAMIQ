# DYNAMIQ Research Methodology

## 1. Symbolic Variational Formulation

For each holonomic mechanical system with generalized coordinates $\mathbf{q}(t) = [q_1(t), \dots, q_n(t)]$, DYNAMIQ constructs kinetic energy $T(\mathbf{q}, \dot{\mathbf{q}})$ and potential energy $V(\mathbf{q})$ from fundamental kinematic definitions in SymPy, forms the Lagrangian $L = T - V$, and symbolically evaluates:

$$\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}_i}\right) - \frac{\partial L}{\partial q_i} = Q_i^{nc}$$

where $Q_i^{nc}$ incorporates Rayleigh viscous dissipation $-\partial \mathcal{F}/\partial \dot{q}_i$ and external generalized forces/torques. Coupled systems (such as the 2-DoF double pendulum) are solved algebraically via `sympy.solve` for $\ddot{\mathbf{q}}$ without hardcoding final differential equations.

---

## 2. Numerical Integration & Validation Criteria

Simulations compare fixed-step 4th-order Runge-Kutta (`rk4`), symplectic Velocity Verlet (`verlet`), and SciPy adaptive methods (`rk45`, `dop853`, `radau`) against:
1. **Closed-form analytical solutions** where exact solutions exist (ideal/linearly-dragged projectile, ideal SHM, under/critically/overdamped and harmonically forced oscillator, fixed-axis rotor, and small-angle pendulum reference).
2. **High-order `DOP853` (`rtol=1e-11, atol=1e-13`) and step-halving convergence** for non-integrable systems (nonlinear pendulum, double pendulum, 3D Euler rigid body).
3. **Physics Validation Checks**:
   - Mechanical energy conservation ($|E(t) - E(0)| / |E(0)|$) is asserted **only** for conservative parameterizations.
   - For dissipative or forced systems, validation tests the **Work-Energy Theorem**: $(E(t) - E(0)) - \int_0^t \sum_i Q_i^{nc}\dot{q}_i\,d\tau \approx 0$.
   - Linear and angular momentum conservation checks explicitly separate conserved components (e.g., $p_x$ in drag-free projectile, $\|\mathbf{L}\|$ in torque-free 3D rigid body) from force/torque-driven components.

---

## 3. Physics-Constrained Adaptive Mechanics Discovery (PCAMD)

PCAMD is implemented as an **experimental research pipeline** investigating whether combining mechanics-aware candidate libraries with physical constraint filtering improves sparse equation discovery under observation noise.

### Pipeline Stages
1. **Observation Ingestion**: Accepts time-series positions $\mathbf{q}_{obs}(t)$ from simulations or OpenCV tracking.
2. **Adaptive State Estimation**: Estimates observation noise $\hat{\sigma}$ from second-difference median absolute deviation and selects a Savitzky-Golay filter window to reconstruct smoothed $(\hat{\mathbf{q}}, \hat{\dot{\mathbf{q}}}, \hat{\ddot{\mathbf{q}}})$.
3. **Mechanics-Aware Non-Redundant Libraries**: Evaluates separate trigonometric angular bases ($\sin\theta, \cos\theta, \dot{\theta}, \dots$) and polynomial bases ($q, \dot{q}, q^2, q^3, \dots$) rather than mixing collinear Taylor-redundant $\theta$ and $\sin\theta$ terms simultaneously.
4. **Adaptive Sparsity Sweep & Backward Pruning**: Sweeps threshold $\lambda$ with column-normalized STLSQ and backward stepwise term pruning.
5. **Physical Constraint Evaluation**: Evaluates non-triviality, non-positive velocity feedback (no spontaneous anti-damping), negative restoring stiffness/gravity sign where applicable, and forward RK4 rollout boundedness.
6. **Multi-Criteria Ranking**: Ranks candidates by a composite score combining training rollout error, derivative RMSE, term count parsimony, and physical consistency score.
7. **Unseen Initial Condition Generalization**: Evaluates top-ranked PCAMD candidates side-by-side against standard PySINDy on perturbed initial conditions.

*Note on Research Claims*: No claim of universal superiority or novelty over existing sparse identification literature (e.g., SINDy, Weak-SINDy, Ensemble-SINDy) is made; comparative results are reported strictly from executed benchmark runs in [TESTING_REPORT.md](TESTING_REPORT.md).

---

## 4. Lagrangian Neural Network (LNN)

DYNAMIQ implements a genuine Lagrangian Neural Network (Cranmer et al., 2020) parameterizing a smooth scalar network $L_\theta(\mathbf{q}, \dot{\mathbf{q}}) \in \mathbb{R}$ (`Softplus` activations) augmented with a positive kinetic prior $\frac{1}{2}(0.25 + \text{softplus}(\alpha))\|\dot{\mathbf{q}}\|^2$. Using exact higher-order PyTorch `torch.func` gradients and Hessians, predicted accelerations satisfy:

$$\ddot{\mathbf{q}}_\theta = \left(\nabla_{\dot{\mathbf{q}}\dot{\mathbf{q}}}^2 L_\theta + \epsilon \mathbf{I}\right)^{-1} \left(\nabla_{\mathbf{q}} L_\theta - (\nabla_{\dot{\mathbf{q}}\mathbf{q}}^2 L_\theta)\dot{\mathbf{q}}\right)$$

Training minimizes a decomposed physics-informed objective:

$$\mathcal{L}_{total} = w_{data}\mathcal{L}_{data} + w_{phys}\mathcal{L}_{EL} + w_{cons}\mathcal{L}_{H} + \mathcal{L}_{SPD}$$

- **Data Loss ($\mathcal{L}_{data}$)**: MSE between inferred $\ddot{\mathbf{q}}_\theta$ and ground-truth accelerations.
- **Physics Residual Loss ($\mathcal{L}_{EL}$)**: Normalized Euler-Lagrange PDE residual $\|M_\theta \ddot{\mathbf{q}}_{true} + C_\theta \dot{\mathbf{q}} - \nabla_{\mathbf{q}} L_\theta\|^2$.
- **Conservation Loss ($\mathcal{L}_{H}$)**: Intra-trajectory variance of the learned Hamiltonian $H_\theta = \dot{\mathbf{q}}\cdot\nabla_{\dot{\mathbf{q}}} L_\theta - L_\theta$, ramped smoothly after dynamics surface formation.
- **SPD Kinetic Barrier ($\mathcal{L}_{SPD}$)**: Penalizes eigenvalues of $\nabla_{\dot{\mathbf{q}}\dot{\mathbf{q}}}^2 L_\theta$ below $0.3$ to prevent mass-matrix inversion singularities.

---

## 5. Computer Vision Motion Analysis Limitations

OpenCV tracking (`color_hsv`, `motion_mog2`, `optical_flow`) maps pixel centroids $(u, v)$ to metric coordinates via user-provided `pixels_per_meter`. Accurate recovery of metric quantities ($v, a, g, l$) holds only under:
- Planar motion perpendicular to the camera optical axis (no parallax/depth variation).
- Known spatial scale calibration (`pixels_per_meter`) and negligible radial lens distortion.
- Sufficient frame rate (`fps`) relative to oscillation frequency to limit numerical differentiation noise.
- Minimal lighting fluctuation and occlusion.
