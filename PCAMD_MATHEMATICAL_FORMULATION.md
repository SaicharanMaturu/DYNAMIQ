# PCAMD Mathematical Formulation & Algorithmic Audit

This document specifies the exact mathematical formulation of `run_pcamd_discovery` as implemented in `backend/app/engines/discovery.py` (lines 693–1061), contrasts it with standard PySINDy `STLSQ` and `SR3`, and separates genuinely distinct mechanics-oriented heuristics from standard sparse regression components.

---

## 1. Exact Mathematical Formulation

Given discrete scalar/vector position observations $\mathbf{Q}_{obs} \in \mathbb{R}^{N \times d}$ at uniform times $t_0, \dots, t_{N-1}$ with sampling interval $\Delta t$ (for $d \in \{1, 2\}$ generalized coordinates, excluding 3D Euler systems):

### Stage 1: Observation Ingestion (`discovery.py:720-746`)
Either user-supplied `(observed_t, observed_positions)` is loaded, or a synthetic trajectory is generated using `DOP853` (`rtol=1e-10, atol=1e-12`) with additive Gaussian measurement noise:

$$\mathbf{Q}_{obs} = \mathbf{Q}_{clean} + \boldsymbol{\varepsilon}, \qquad \varepsilon_{i,j} \sim \mathcal{N}\!\left(0,\, (\sigma_{rel}\, s_j)^2\right), \quad s_j = \max\!\left(\operatorname{std}(\mathbf{Q}_{clean, :, j}),\, 10^{-2}\right)$$

### Stage 2: Noise-Adaptive Savitzky-Golay State Estimation (`discovery.py:748-765`)
The observation noise floor $\hat{\sigma}$ is estimated from the median absolute deviation (MAD) of second finite differences $\Delta^2 \mathbf{Q}_{obs}$:

$$\hat{\sigma} = \frac{\operatorname{median}|\Delta^2 \mathbf{Q}_{obs}|}{0.6745\sqrt{6}}, \qquad \hat{\sigma}_{rel} = \frac{\hat{\sigma}}{\max(\operatorname{std}(\mathbf{Q}_{obs}), 10^{-6})}$$

An odd Savitzky-Golay window length $w$ and polynomial order $p = \min(4, w - 2)$ are selected via:

$$w_{raw} = \operatorname{round}\!\left(\max\!\left(7,\, \min\!\left(\lfloor N/5 \rfloor,\, 11 + 600\,\hat{\sigma}_{rel}\right)\right)\right)$$

Smoothed positions $\hat{\mathbf{Q}}$, velocities $\hat{\dot{\mathbf{Q}}}$, and accelerations $\hat{\ddot{\mathbf{Q}}}$ are obtained by applying `scipy.signal.savgol_filter` of derivatives $0, 1, 2$ across $\mathbf{Q}_{obs}$, and the outer $5\%$ boundary points at both ends are trimmed (`trim = max(2, int(0.05 * N))`), leaving $N_{fit} = N - 2\cdot\text{trim}$ interior samples $\mathcal{I}$.

### Stage 3: Non-Redundant Mechanics-Aware Candidate Libraries (`discovery.py:768-805`)
Let `is_angular` denote `any("theta" in c for c in coord_names)`. Rather than merging collinear polynomial and trigonometric expansions into one matrix, PCAMD evaluates separate basis matrices $\Theta^{(k)} \in \mathbb{R}^{N_{fit} \times M_k}$ for $k \in \{\text{trig}, \text{poly}\}$ (if `is_angular`) or $k \in \{\text{poly}\}$ (if translational):
- **Trigonometric Angular Library (`kind="trig"`):**
  $$\phi_{trig}(\mathbf{q}, \dot{\mathbf{q}}) = \left[1,\; \{\sin q_i,\, \cos q_i,\, \dot{q}_i,\, \dot{q}_i^2,\, \sin q_i \cos q_i\}_{i=1}^d\right]$$
- **Polynomial Library (`kind="poly"`):**
  $$\phi_{poly}(\mathbf{q}, \dot{\mathbf{q}}) = \left[1,\; \{q_i,\, \dot{q}_i,\, q_i^2,\, \dot{q}_i^2,\, q_i \dot{q}_i,\, q_i^3\}_{i=1}^d\right]$$
- **2-DoF Angular Coupling Extension (`d=2` and `is_angular`):** appends $\sin(\theta_1-\theta_2)$, $\cos(\theta_1-\theta_2)$, $\omega_1^2 \sin(\theta_1-\theta_2)$, and $\omega_2^2 \sin(\theta_1-\theta_2)$ to both libraries.

### Stage 4: Threshold Sweep, Ridge-STLSQ, and Backward Stepwise Pruning (`discovery.py:808-885`)
For each library $k$ and sparsity threshold $\lambda \in \{0.01, 0.03, 0.08, 0.2, 0.5\}$:

1. **Initial Solve (with Cancelled Normalization — see Audit Finding):**
   $$\mathbf{D} = \operatorname{diag}(\max(\|\Theta^{(k)}_{:, j}\|_2, 10^{-8})), \qquad \mathbf{W}_{norm} = (\Theta^{(k)}\mathbf{D}^{-1})^+ \hat{\ddot{\mathbf{Q}}}_{\mathcal{I}}, \qquad \mathbf{W}^{(0)} = \mathbf{D}^{-1}\mathbf{W}_{norm}$$
   Because $\mathbf{W}^{(0)}$ is immediately rescaled back by $\mathbf{D}^{-1}$ prior to thresholding $|W_{j,c}| < \lambda$, column normalization is algebraically cancelled before support selection.

2. **Sequential Thresholded Ridge Regression (10 iterations):**
   $$\mathcal{S}_c = \{j : |W_{j,c}| \ge \lambda\}, \qquad \mathbf{W}_{\mathcal{S}_c, c} = \left((\Theta_{\mathcal{S}_c}^{(k)})^T \Theta_{\mathcal{S}_c}^{(k)} + 10^{-6}\mathbf{I}\right)^{-1} (\Theta_{\mathcal{S}_c}^{(k)})^T \hat{\ddot{\mathbf{Q}}}_{\mathcal{I}, c}$$

3. **Greedy Backward Stepwise Term Pruning:**
   For each coordinate $c$ with $>1$ active terms and current MSE $E_{base}$, candidate deletions $r \in \mathcal{S}_c$ are evaluated via unregularized OLS on $\mathcal{S}_c \setminus \{r\}$. The deletion minimizing resulting MSE $E_{trial}$ is accepted iteratively whenever:
   $$E_{trial} \le 1.015\, E_{base} + 10^{-4}\,\operatorname{Var}(\hat{\ddot{\mathbf{Q}}}_{\mathcal{I}, c})$$

Deduplicated candidate supports $(\text{lib\_kind}, \mathbf{1}_{|\mathbf{W}| > 10^{-6}})$ are passed to Stage 5.

### Stage 5: Rollout Boundedness & Physical Consistency Scoring (`discovery.py:890-944`)
Each unique candidate ODE $\ddot{\mathbf{q}} = \phi(\mathbf{q}, \dot{\mathbf{q}})\mathbf{W}$ is integrated forward with fixed-step RK4 from $(\hat{\mathbf{Q}}_0, \hat{\dot{\mathbf{Q}}}_0)$ over $[t_0, t_{N-1}]$, flagged `bounded = True` if finite and $\max |\mathbf{y}(t)| \le 10^3$.

A normalized physical consistency score $C(\mathbf{W}) \in [0, 1]$ averages satisfied binary criteria:
1. Non-triviality: $\|\mathbf{W}\|_0 > 0$ (or `system_id == "rotating_rigid_body"`).
2. Dissipativity / velocity stability: $W_{\dot{q}_i, i} \le 0.05$ for all $i$.
3. Restoring sign *(applied only when `system_id in {"spring_mass", "damped_spring_mass", "simple_pendulum"}`)*: $W_{q_0, 0} \le 0.05$ and $W_{\sin(q_0), 0} \le 0.05$.
4. Training-horizon RK4 rollout boundedness.

### Stage 6: Multi-Criteria Candidate Ranking (`discovery.py:945-987`)
Candidates are sorted ascending by composite penalty:

$$J(\mathbf{W}) = \frac{\min(\text{RMSE}_{train}, 50)}{\max(\operatorname{std}(\hat{\mathbf{Q}}), 10^{-3})} + 0.35\,\frac{\text{RMSE}_{\ddot{q}}}{\max(\operatorname{std}(\hat{\ddot{\mathbf{Q}}}), 10^{-3})} + 0.08\,\|\mathbf{W}\|_0 + 2.5\,(1 - C(\mathbf{W}))$$

### Stage 7: Unseen Initial Condition Evaluation (`discovery.py:988-1061`)
The top candidate $\mathbf{W}^*$ is integrated on a perturbed initial condition ($q_0' = 0.7 q_0 + 0.25$) and compared against `run_sindy_discovery`.

---

## 2. Structural Comparison vs. PySINDy STLSQ and SR3

| Dimension | PySINDy `STLSQ` | PySINDy `SR3` | Current `PCAMD` |
| :--- | :--- | :--- | :--- |
| **Formulation Order** | First-order state space $\dot{\mathbf{x}} = f(\mathbf{x})$ (requires noisy $\mathbf{q}, \dot{\mathbf{q}}$) | First-order state space $\dot{\mathbf{x}} = f(\mathbf{x})$ | Second-order $\ddot{\mathbf{q}} = f(\mathbf{q}, \dot{\mathbf{q}})$ from positions $\mathbf{Q}_{obs}$ alone |
| **Differentiation** | Fixed `FiniteDifference` or default `SmoothedFiniteDifference` | Fixed `FiniteDifference` or default `SmoothedFiniteDifference` | MAD-estimated noise-adaptive Savitzky-Golay (0th, 1st, 2nd derivs) + 5% edge trim |
| **Library Structure** | Single combined library (e.g., `Poly(2) + Fourier(1)`) | Single combined library | Separate `trig` vs `poly` libraries for angular coordinates |
| **Sparsity Solver** | Single fixed threshold $\lambda$ + ridge $\alpha$ | Split auxiliary variable $W$ solving $\min \frac{1}{2}\|\Theta\xi - \dot{X}\|^2 + \lambda R(W) + \frac{\nu}{2}\|\xi - W\|^2$ | 5-threshold sweep ($\lambda \in [0.01, 0.5]$) + ridge STLSQ + greedy 1.5% backward MSE pruning |
| **Physical Constraints** | None | None | Sign checks (damping, restoring stiffness) + forward RK4 rollout boundedness |
| **Model Selection** | Single fit for chosen $\lambda$ | Single fit for chosen $\lambda$ | Multi-criteria score combining rollout RMSE, deriv RMSE, $\|\mathbf{W}\|_0$, and consistency |

---

## 3. Novelty & Naming Audit

### What Is Existing Literature vs. Specific Implementation Choices
1. **Second-Order Savitzky-Golay + STLSQ (`Stages 2, 4`)**: Applying Savitzky-Golay smoothing and finite-difference differentiation prior to STLSQ is standard practice in the SINDy ecosystem (Brunton et al., 2016; Chartrand, 2011; Cortiella et al., 2021; Weak/Ensemble SINDy variants).
2. **Threshold Sweeps & Parsimony/Rollout Ranking (`Stages 4, 6`)**: Sweeping sparsity thresholds and ranking Pareto candidates via trajectory rollout error plus information/complexity penalties (`AIC`/`BIC`/L0) is established (Mangan et al., 2017, *Model selection for dynamical systems via sparse regression and information criteria*).
3. **Physical Sign & Boundedness Constraints (`Stage 5`)**: Enforcing dissipativity, stability, or physics structure in sparse regression has been studied extensively (e.g., Loiseau & Brunton, 2018; Kaptanoglu et al., 2021 *Trapping SINDy*). Furthermore, PCAMD's restoring-sign check currently branches on `system_id`, injecting prior identity knowledge rather than learning constraints purely from data.
4. **What Is Specific to This Codebase**: The engineering integration of MAD-adaptive Savitzky-Golay smoothing, disjoint `trig` vs `poly` angular library search, 1.5% backward stepwise pruning, and RK4 rollout boundedness ranking into a single position-only second-order pipeline.

### Is the Name "PCAMD" Justified?
- **Partially as an application pipeline descriptor, NOT as a claim of algorithmic novelty.**
- The name *Physics-Constrained Adaptive Mechanics Discovery (PCAMD)* accurately describes the pipeline's goal, **but**:
  - Column normalization in Stage 4 is algebraically cancelled before thresholding.
  - Physical constraint checks do not solve constrained optimization during regression (they only score post-hoc) and saturate at `1.0` on well-smoothed 1-DoF oscillators, showing zero ablation impact on `spring_mass` and `damped_spring_mass`.
  - Under controlled benchmarks (reported in [PCAMD_BENCHMARK_RESULTS.md](PCAMD_BENCHMARK_RESULTS.md) and [ABLATION_STUDY.md](ABLATION_STUDY.md)), empirical gains over standard PySINDy are driven primarily by **adaptive Savitzky-Golay smoothing**, **non-redundant library splitting**, and **backward stepwise pruning**, rather than novel physics-constrained optimization.
