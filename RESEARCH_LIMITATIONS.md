# DYNAMIQ Research Limitations & Scientific Audit Findings

This document catalogs verified mathematical, numerical, methodological, and measurement limitations across DYNAMIQ v1.0, strictly derived from source inspection and executed verification probes (`backend/benchmarks/run_research_audit.py`).

---

## 1. Symbolic Derivation Engine (`backend/app/engines/derivation.py`)

1. **Sequential 1D Taylor Linearization Bug (`derivation.py:397-405`)**:
   - Equilibrium linearization sequentially applies `sp.series(lin_expr, q_sym, 0, 2).removeO()` and `sp.series(lin_expr, qd_sym, 0, 2).removeO()` per coordinate.
   - For multivariate expressions containing cross-products (e.g., $f(x, y) = \sin(x) + xy$), sequential degree-1 truncation preserves bilinear cross-terms ($xy + x$) instead of computing the true Jacobian linearization $\mathbf{J}(\mathbf{0})\mathbf{z}$.
2. **Dynamic `parse_expr` Execution (`derivation.py:74-91`)**:
   - Custom Lagrangians and symbolic calculus rely on `sympy.parsing.sympy_parser.parse_expr`, which evaluates Python AST expressions; safe for local scientific workstations, unsuitable without strict sandboxing on untrusted public servers.
3. **Rigid-Body Formulation Scope (`derivation.py:464-520`)**:
   - `euler_rigid_body` derives body-frame angular velocity ODEs $\mathbf{I}\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times \mathbf{L} = \mathbf{0}$, without Euler-angle or quaternion attitude kinematics in the symbolic ODE.

---

## 2. Numerical Simulation Engine (`backend/app/engines/simulation.py`)

1. **Drag Stiffness Blindness in Stability Diagnostic (`simulation.py:536-550`)**:
   - `_evaluate_stability_and_convergence` estimates `omega_char` only for oscillatory/rotational systems and leaves `omega_char = 0.0` for `projectile`.
   - Verified probe (`c_drag=60.0`, `m=1.0`, `dt=0.05`, `rk4`): real eigenvalue $\lambda \Delta t = -(c_{drag}/m)\Delta t = -3.0$ exceeds RK4's real-axis stability limit ($\approx -2.785$), causing divergence (`max_error_vs_dop853_ref = 9431.69`), yet `dimensionless_step_omega_dt` reports `0.0` and status reports `"caution"` rather than `"unstable_risk"`.
2. **Non-Symplectic Verlet Behavior on Velocity-Coupled Multibody Systems (`simulation.py:198-230`)**:
   - `_integrate_verlet` uses an explicit half-step velocity predictor (`v_pred = v + 0.5*a*dt`) when accelerations depend on velocity (such as Coriolis/centrifugal $\dot{\theta}_1^2, \dot{\theta}_2^2$ terms in `double_pendulum`).
   - Verified probe (`double_pendulum`, `t_end=6.0 s`, `dt=0.005 s`): `verlet` exhibits `0.0392` (`3.92%`) relative energy drift vs `2.67e-10` for `dop853`.

---

## 3. Physics Validation Engine (`backend/app/engines/validation.py`)

1. **Unnormalized Finite-Difference Residual Threshold (`validation.py:380-390`)**:
   - The discrete gradient consistency check tests `fd_residual < 0.25` in unnormalized absolute units (`m/s^2` or `rad/s^2`).
   - Verified probe (`spring_mass`, $k=500$, $m=1$, `dt=0.01`, `dop853`): exact analytical position error is `3.496e-10`, yet `discrete_gradient_rmse = 2.941 > 0.25`, raising a false `"warning"` purely from $O(\Delta t^2)$ `np.gradient` truncation on high-frequency oscillations ($\omega_0 = 22.36$ rad/s).
2. **Static Dimensional Consistency Check (`validation.py:87-136`)**:
   - `check_dimensional_consistency` verifies hardcoded unit exponent tuples per `system_id` rather than parsing SymPy expressions or checking whether AI-discovered SINDy/PCAMD terms are dimensionally homogeneous.

---

## 4. Machine Learning & Discovery Engine (`backend/app/engines/discovery.py`)

### A. PCAMD-Specific Limitations (`discovery.py:693-1061`)
1. **Cancelled Column Normalization (`discovery.py:839-845`)**:
   - Initial least-squares divides by `col_norms` and immediately multiplies back (`W = W_norm / col_norms[:, None]`) before thresholding `|W| < lam`. Consequently, thresholding operates on raw dimensional scales (e.g., `-16.0 * x` vs `-0.8 * vx`), and column normalization has zero algorithmic effect.
2. **Domain-ID Coupling in Physical Constraints (`discovery.py:908, 925-936`)**:
   - Physical constraint scoring checks `system_id == "rotating_rigid_body"` and `system_id in ("spring_mass", "damped_spring_mass", "simple_pendulum")`, leaking system identity rather than inferring equilibrium properties purely from data.
3. **Time-Step Sensitivity in Smoothing Window (`discovery.py:750-757`)**:
   - `win_pts = 11 + rel_noise * 600` depends on sample index count rather than physical time $w \Delta t$ or oscillation period.
   - Verified probe (`spring_mass`, `dt=0.05 s`, `noise=0.01`): $w=25$ points spans **`1.25 s`** ($\approx 80\%$ of the $1.57\text{ s}$ oscillation period), severely attenuating the signal and yielding spurious equation `ax = -8.8392 - 15.4509*x + 8.9180*x^2 + 0.6319*vx^2` (`unseen_rmse = 0.149`).
4. **Inability to Represent Rational Multibody or Non-Autonomous Systems**:
   - `double_pendulum` accelerations contain rational inverse mass-matrix denominators $\frac{1}{m_1 + m_2\sin^2(\theta_1-\theta_2)}$, which cannot be represented exactly in PCAMD's linear-in-parameters basis.
   - Forced oscillators ($F_0 \cos(\omega_d t)$) cannot be discovered because PCAMD builds strictly autonomous state features.
5. **Single-Orbit Energy-Manifold Nullspace & In-Sample Selection**:
   - Conservative single trajectories obey $T + V = E_0$, creating exact collinearities (e.g., $1 \equiv x^2 + \frac{m}{k}\dot{x}^2$) that break unpruned `SR3` and `Poly(3)` SINDy fits.
   - PCAMD's ranking scores in-sample `train_rollout_rmse` against `Q_smooth` rather than a held-out validation time block.
   - Heuristic `"theta" in coord_names` (`line 768`) fails if an angular coordinate is named differently.

### B. `run_sindy_discovery` & `estimate_parameters` Issues
1. **Evaluation Metric Bias (`discovery.py:237`)**:
   - `run_sindy_discovery` evaluates derivative $R^2$ against `model.differentiation_method(clean_X, t)` rather than exact ODE `rhs(t, clean_X)`.
2. **Unfair Stage-7 Comparison (`discovery.py:1019`)**:
   - `run_pcamd_discovery` compares its position-only 2nd-order pipeline against `run_sindy_discovery` with noisy full-state inputs, un-tuned `SmoothedFiniteDifference()`, and `Poly(2)+Fourier(1)` containing unphysical $\sin(\dot{q}), \cos(\dot{q})$ terms.
3. **Oracle Initial-Condition Assumption in Parameter Estimation (`discovery.py:381`)**:
   - When `estimate_initial_conditions=False`, `estimate_parameters` passes exact noise-free initial conditions `ic_ref` (including true initial velocity) into trajectory shooting; however, enabling `estimate_initial_conditions=True` in our probe achieved similar accuracy (`k` error `0.0064%`, `c` error `0.0926%` at `2%` noise).

---

## 5. Deep Learning Engine — LNN (`backend/app/engines/deep_learning.py`)

1. **Out-of-Distribution (OOD) Extrapolation Failure**:
   - `simple_pendulum` trained on $\theta \in [-1.3, 1.3]$, $\omega \in [-1.5, 1.5]$ achieved `0.0496` rad coordinate RMSE in-distribution ($\theta_0 = 0.65$), but **`1.8999` rad RMSE out-of-distribution** ($\theta_0 = 2.3$ rad), despite conserving its learned Hamiltonian to `6.23e-5`. Unconstrained Softplus MLPs lack periodic $\sin\theta$ inductive bias outside the training domain.
2. **Oracle Acceleration Supervision & Non-Conservative Exclusion**:
   - `train_and_evaluate_lnn` trains on exact noise-free `DOP853` accelerations rather than noisy position observations, and strips damping/torque parameters (`b=c=tau=0`) because standard LNN assumes autonomous conservative systems.
3. **Cholesky Mass-Matrix Lower Bound (`deep_learning.py:66-83`)**:
   - $M_\theta(q) = L_c(q)L_c(q)^T + 0.25 I$ constrains eigenvalues $\ge 0.25$. For small physical mass ($m = 0.05$ kg), the network compensates via uniform scaling $L_\theta \approx \alpha L_{true}$ ($\alpha > 1$), which preserves accelerations (`0.0486 m` RMSE) but means $H_\theta$ is identified only up to an arbitrary positive scale factor and additive constant.

---

## 6. Computer Vision Engine (`backend/app/engines/vision.py`)

1. **FFT Frequency Bin Quantization on Short Pendulum / Oscillator Videos (`vision.py:389-413`)**:
   - Dominant frequency is taken as `argmax` over discrete `np.fft.rfftfreq` bins without parabolic/sub-bin interpolation or time-domain curve fitting.
   - Verified probes on `2.5 s` calibration videos (`30 fps`, `76 frames`, $\Delta f \approx 0.395$ Hz):
     - `pendulum` ($l = 1.2$ m, $g = 9.81\text{ m/s}^2$): recovered $l = 1.2058$ m (`0.48%` error), but FFT bin snapping to `0.3947 Hz` (true `0.455 Hz`) produced `implied_g_m_s2 = 7.417` (**`24.4%` error**).
     - `spring_mass` ($k/m = 16.0$, $c/m = 0.4$): FFT bin snapping to `0.7895 Hz` (true `0.6366 Hz`) produced `k_over_m_approx = 24.61` (**`53.8%` error**).
     - `projectile` (polynomial regression): unaffected by FFT binning; recovered $g = 9.8159\text{ m/s}^2$ (**`0.06%` error**, $R^2 = 0.99996$).
2. **Camera Geometry Assumptions**:
   - Assumes strictly planar motion orthogonal to optical axis, zero lens radial distortion, constant `fps`, and pre-calibrated `pixels_per_meter`.
