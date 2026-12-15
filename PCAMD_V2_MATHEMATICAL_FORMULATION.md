# PCAMD 2.0 — Mathematical Formulation

This document specifies the mathematical formulation of **Physics-Constrained Adaptive Mechanics Discovery (PCAMD 2.0)** implemented in [pcamd_v2.py](file:///d:/Documents/DYNAMIQ/backend/app/engines/pcamd_v2.py) and contrasts each stage directly with the audited **PCAMD v1.0** formulation in [discovery.py](file:///d:/Documents/DYNAMIQ/backend/app/engines/discovery.py) and standard **PySINDy** optimizers (`STLSQ`, `SR3`).

---

## 1. Problem Statement and Information Separation

Given sampled sensor observations over a discrete time grid $t = (t_0, \dots, t_{N-1})^\top \in \mathbb{R}^N$ of generalized coordinates $Q_{\text{obs}} \in \mathbb{R}^{N \times d}$ (with optional measured generalized velocities $V_{\text{obs}} \in \mathbb{R}^{N \times d}$), the objective is to identify a sparse second-order ordinary differential equation system:
$$\ddot{q}_c = \sum_{j=1}^{p} W_{j,c}\,\phi_j(q, \dot{q}), \qquad c \in \{1, \dots, d\}$$
from a candidate basis library $\Phi(q, \dot{q}) = [\phi_1, \dots, \phi_p]$.

### Strict Separation of Inputs (Zero Leakage Guarantee)
PCAMD 2.0 enforces a hard programmatic separation across three information sources:

1. **Experimental Setup Metadata (provided to discovery):**
   Only apparatus-level coordinate names `coord_names`, velocity/acceleration labels (`vel_names`, `acc_names`), and physical units `coord_units` (e.g., `"m"` for length $L$, `"rad"` for dimensionless angle $1$). No `system_id` string or parameter dictionary is accepted.
2. **Observation-Inferred Physical Priors (estimated from training prefix only):**
   Regime flags—oscillatory presence, equilibrium center $\hat{q}_{\text{eq}}$, restoring correlation, and energy-envelope trend (`near_conservative`, `dissipative`, `growing_or_forced`, or `non_oscillatory_or_insufficient`)—are inferred purely from smoothed training states.
3. **Ground-Truth Reference Equations (evaluation-only):**
   Analytical ODEs and unseen initial-condition ground-truth trajectories reside exclusively in external test and benchmark scripts ([test_pcamd_v2.py](file:///d:/Documents/DYNAMIQ/backend/tests/test_pcamd_v2.py), [run_pcamd_v2_benchmarks.py](file:///d:/Documents/DYNAMIQ/backend/benchmarks/run_pcamd_v2_benchmarks.py)).

---

## 2. Causal Splitting and Physical-Time Adaptive Smoothing

### 2.1 Temporal Split Prior to Filtering
Unlike PCAMD v1.0—which filtered the entire observation trace before evaluating training rollout error—PCAMD 2.0 splits $(t, Q_{\text{obs}}, V_{\text{obs}})$ chronologically before any derivative estimation:
$$N_{\text{train}} = \lfloor (1 - \rho_{\text{val}}) N \rfloor \quad (\rho_{\text{val}} = 0.30)$$
All smoothing, prior inference, library evaluation, and sparse regression fit strictly on $t_{\text{train}} = t[:N_{\text{train}}]$. The remaining tail $t_{\text{val}} = t[N_{\text{train}}-1:]$ is reserved exclusively for out-of-sample forward validation rollout initialized from the causal trailing smoothed boundary state $(\hat{q}(t_{N_{\text{train}}-1}), \hat{v}(t_{N_{\text{train}}-1}))$.

### 2.2 Spectral Physical-Time Savitzky-Golay Filtering
In PCAMD v1.0, window length scaled solely with sample count (`win_pts = 11 + 600 * rel_noise`), causing over-smoothing at coarse sampling intervals (e.g., $\Delta t = 0.05\text{ s}$) and mis-estimating signal curvature as noise in second-difference estimators.

PCAMD 2.0 replaces both heuristics:
1. **Fourth-Difference MAD Noise Estimator:** For $N_{\text{train}} \ge 10$, noise standard deviation is estimated via fourth finite differences $\Delta^4 Q$, whose Gaussian white-noise variance is $70\sigma^2$ ($[1,-4,6,-4,1]$), suppressing $O(\Delta t^2)$ smooth trajectory curvature bias to $O(\Delta t^4)$:
   $$\hat{\sigma}_q = \frac{\operatorname{median}(|\Delta^4 Q_{\text{train}}|)}{0.6745 \sqrt{70}}, \qquad r_{\text{noise}} = \frac{\hat{\sigma}_q}{\max(\operatorname{std}(Q_{\text{train}}), 10^{-6})}$$
2. **Spectral Bandwidth Bound:** The dominant oscillation period $\tau_{\text{dom}} = 1 / f_{\text{peak}}$ is extracted from the discrete Fourier power spectrum peak of detrended $Q_{\text{train}}$ (excluding DC). The physical window width is constrained to at most one quarter of $\tau_{\text{dom}}$:
   $$\Delta t_{\text{win}} = \min\!\left(\max(5\Delta t,\, 0.25\,\tau_{\text{dom}}),\; \max\!\left(5\Delta t,\, (0.04 + 1.8\sqrt{r_{\text{noise}}}) \cdot 0.45\,\tau_{\text{dom}}\right)\right)$$
   with odd integer $L_{\text{win}} = \operatorname{round}(\Delta t_{\text{win}}/\Delta t) \ge 5$ and polynomial order $p_{\text{sg}} = 4$ (when $L_{\text{win}} = 5, r_{\text{noise}} < 10^{-4}$ or $L_{\text{win}} \ge 7$) or $p_{\text{sg}} = \min(3, L_{\text{win}}-1)$ otherwise. When $V_{\text{obs}}$ is supplied, accelerations $\hat{\ddot{q}}$ come from first-order differentiation of smoothed $V_{\text{obs}}$ ($O(\sigma/\Delta t)$ noise scaling); when $V_{\text{obs}}$ is absent (`pos_only`), $\hat{\dot{q}}$ and $\hat{\ddot{q}}$ are obtained from first and second derivatives of $Q_{\text{train}}$.

---

## 3. Coordinate-Unit-Gated Candidate Basis Library

Using only setup unit tags $u_i \in \{\text{"m"}, \text{"rad"}, \dots\}$, coordinates map to $(M, L, T)$ dimension tuples:
$$[q_i] = \begin{cases} M^0 L^0 T^0 & \text{if } u_i \in \{\text{rad}, \text{dimensionless}, 1\} \\ M^0 L^1 T^0 & \text{if } u_i = \text{m} \end{cases}, \qquad [\dot{q}_i] = [q_i] \cdot T^{-1}$$

By dimensional homogeneity (Buckingham $\Pi$ requirement), transcendental functions require dimensionless arguments:
- For $d = 1$: bias $1$, polynomials $q^{p_q} \dot{q}^{p_v}$ up to degree $3$, and trigonometric terms $\{\sin(q), \cos(q)\}$ included only when $u_1$ is angular/dimensionless (`enable_unit_gating=True`).
- For $d \ge 2$: bias $1$, linear and quadratic state monomials, per-coordinate $\sin(q_i), \cos(q_i)$ for angular coordinates, and for $d=2$ angular coordinates the rigid-body coupling set $\{\sin(q_1-q_2), \cos(q_1-q_2), \sin(q_1-q_2)\cos(q_1-q_2), \dot{q}_1^2\sin(q_1-q_2), \dot{q}_2^2\sin(q_1-q_2), \sin(q_1)\cos(q_1-q_2), \sin(q_2)\cos(q_1-q_2)\}$.

---

## 4. Scale-Invariant Column-Normalized Sparse Regression (Priority 1)

PCAMD v1.0 normalized $\tilde{\Theta} = \Theta / \| \Theta_{:,j} \|_2$ only on initialization, then divided coefficients back to physical scale before thresholding, rendering normalization mathematically void.

PCAMD 2.0 implements exact scale-invariant normalization for each target vector $y = \hat{\ddot{q}}_c \in \mathbb{R}^{N_{\text{fit}}}$ and design matrix $\Theta \in \mathbb{R}^{N_{\text{fit}} \times p}$:

1. **Zero / Near-Zero Guard:**
   Let $s_j = \|\Theta_{:,j}\|_2$ and $s_y = \|y\|_2$. If $s_y \le 10^{-12}$, return $w = \mathbf{0}$. Define active valid feature set $\mathcal{V} = \{j : s_j > 10^{-12}\}$; columns outside $\mathcal{V}$ are masked strictly to $0$.
2. **Dimensionless Normalization:**
   $$\tilde{\Theta}_{:,j} = \frac{\Theta_{:,j}}{s_j}\quad (j \in \mathcal{V}), \qquad \tilde{y} = \frac{y}{s_y}$$
   Note that $\|\tilde{\Theta}_{:,j}\|_2 = 1$ and $\|\tilde{y}\|_2 = 1$. Any positive diagonal rescaling $\Theta' = \Theta D$ and target unit rescaling $y' = \beta y$ leaves $\tilde{\Theta}$ and $\tilde{y}$ identically unchanged.
3. **Iterative Thresholding Strictly in Normalized Space:**
   Given normalized threshold $\lambda \in \{0.005, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.32, 0.45\}$ and initial support $S^{(0)} = \mathcal{V}$, iterate up to $15$ steps until $S^{(m+1)} = S^{(m)}$:
   $$\tilde{w}^{(m)}_{S^{(m)}} = \left(\tilde{\Theta}_{S^{(m)}}^\top \tilde{\Theta}_{S^{(m)}} + \alpha I\right)^{-1} \tilde{\Theta}_{S^{(m)}}^\top \tilde{y}, \qquad S^{(m+1)} = \left\{ j \in S^{(m)} : |\tilde{w}^{(m)}_j| \ge \lambda \right\}$$
4. **Post-Selection Conversion to Physical Units:**
   Only after discrete support $S^*$ converges, solve unbiased OLS in the well-conditioned unit-column basis against physical target $y$, then rescale:
   $$u_{S^*} = \arg\min_{u} \|\tilde{\Theta}_{S^*} u - y\|_2^2, \qquad w^{\text{phys}}_j = \begin{cases} u_j / s_j, & j \in S^* \\ 0, & j \notin S^* \end{cases}$$
5. **Backward Stepwise Pruning:**
   Optionally drop any term $j \in S^*$ whose removal yields a relative RMSE ratio $\text{RMSE}(S^* \setminus \{j\}) / \text{RMSE}(S^*) \le 1.012$ on the training derivative fit.
6. **Normalized Orthogonal Matching Pursuit (OMP):**
   Because single conservative orbits introduce exact subspace collinearities (e.g., $x \equiv C_1 x^3 + C_2 x \dot{x}^2$ along constant-energy ellipses, or $\sin(\theta)$ vs $\theta - \theta^3/6$), dense least squares distributes weight across cancelling terms whose normalized weights stay above $\lambda$. To always expose minimal sparse supports, PCAMD 2.0 supplements STLSQ with a normalized greedy OMP path ($k = 1, \dots, K_{\max}$ with $K_{\max}=6$):
   $$j_k = \arg\max_{j \in \mathcal{V} \setminus S_{k-1}} \left|\tilde{\Theta}_{:,j}^\top r_{k-1}\right|, \qquad r_k = y - \tilde{\Theta}_{S_k} \tilde{\Theta}_{S_k}^+ y$$
   All STLSQ, pruned, and OMP candidates are deduplicated by unique discrete support mask $S$. When $d \ge 2$, up to 6 candidates per DoF are retained via complexity-stratified selection across $k \in \{[1,2], [3,4], [5,6], [7,10]\}$ plus top Training BIC scores.

---

## 5. Observation-Inferred Priors and Physical Constraints (Priority 3)

### 5.1 Inferring Physical Regimes from Observations
From training trajectories $(\hat{q}, \hat{v}, \hat{\ddot{q}})$, `infer_physical_priors_from_observations` computes:
- **Oscillation Detection:** Interior velocity sign crossings $n_{\text{cross}, i}$ exceeding noise ($|\dot{q}_i| > 0.05\,\text{std}(\dot{q}_i)$). DoF $i$ is oscillatory iff $n_{\text{cross}, i} \ge 2$.
- **Candidate Equilibrium $\hat{q}_{\text{eq},i}$:** Affine regression $\hat{\ddot{q}}_i \approx c_0 + c_1 \hat{q}_i$; if $c_1 < -10^{-4}$ and $-c_0/c_1 \in [\min q_i, \max q_i]$, set $\hat{q}_{\text{eq},i} = -c_0/c_1$, else midpoint/median. Zero-centering holds when oscillatory and $|\hat{q}_{\text{eq},i}| \le 0.12\,\text{std}(\hat{q}_i)$.
- **Restoring Force Presence:** `inferred_restoring[i]` is `True` iff oscillatory and Pearson correlation $r(\hat{q}_i - \hat{q}_{\text{eq},i}, \hat{\ddot{q}}_i) < -0.50$.
- **Dissipation Regime Classification:** Using scaled phase-space amplitude
  $$A(t) = \sqrt{\frac{\|\dot{q}(t)\|_2^2}{\overline{\|\dot{q}\|_2^2}} + \sum_{i=1}^d \frac{(q_i(t)-\hat{q}_{\text{eq},i})^2}{\max(\operatorname{var}(q_i), 10^{-12})} \Big/ \overline{(\cdot)}}$$
  over early vs. late training thirds ($\ge 3$ half-cycles required):
  $$\Delta_{\text{env}} = \frac{\text{RMS}(A_{\text{late}}) - \text{RMS}(A_{\text{early}})}{\max(\text{RMS}(A_{\text{early}}), 10^{-8})}$$
  Classify as `"dissipative"` ($\Delta_{\text{env}} \le -0.08$), `"growing_or_forced"` ($\Delta_{\text{env}} \ge +0.08$), `"near_conservative"` ($|\Delta_{\text{env}}| < 0.08$), or `"non_oscillatory_or_insufficient"`.

### 5.2 Five Independent Physical Consistency Checks
For each candidate ODE $W$ integrated forward via RK45 across $t_{\text{val}}$ (`safe_rollout_v2`), PCAMD 2.0 computes applicability-gated scores (only applicable checks enter the denominator):

1. **Dimensional & Symmetry Validity (Always applicable):** Penalizes transcendental functions applied to non-angular units (e.g. $\sin(x)$ for `unit="m"`), rejects null models ($k=0$), flags large constant bias ($|c_0| > 0.08\,\text{std}(\hat{\ddot{q}}_i)$) on zero-centered oscillations, and logs inferred physical dimensions $[c_j] = [\ddot{q}_i] / [\phi_j]$.
2. **Equilibrium Residual (Oscillatory DoFs only):** Verifies $|a_i(\hat{q}_{\text{eq}}, \mathbf{0})| / \text{std}(\hat{\ddot{q}}_i) \le 0.15$.
3. **Stability & Envelope-Scaled Boundedness (Always applicable):** Requires finite RK45 integration over $t_{\text{val}}$ within `bound_limit` and, for oscillatory DoFs, excursion $|q_{\text{val}, i} - \hat{q}_{\text{eq},i}| \le 3.0 A_{\text{obs},i} + 0.5$.
4. **Model-Jacobian Restoring Stiffness and Damping Sign (Restoring DoFs only):** Evaluates central-difference partials directly on the candidate vector field $a(q, \dot{q})$ at $(\hat{q}_{\text{eq}}, \mathbf{0})$:
   $$\kappa_{\text{eff}, i} = \left.\frac{\partial a_i}{\partial q_i}\right|_{(\hat{q}_{\text{eq}}, 0)}, \qquad \gamma_{\text{eff}, i} = \left.\frac{\partial a_i}{\partial \dot{q}_i}\right|_{(\hat{q}_{\text{eq}}, 0)}$$
   Requires $\kappa_{\text{eff}, i} < -10^{-3}$; if `"dissipative"`, requires $\gamma_{\text{eff}, i} < -10^{-4}$; if `"near_conservative"`, requires $-0.15 \le \gamma_{\text{eff}, i} \le 0.03$.
5. **Observation-Conditional Energy Envelope Consistency (`near_conservative` or `dissipative` regimes only):** On bounded validation rollout, verifies $|\Delta_{\text{env, val}}| \le 0.15$ for `"near_conservative"` or strict decay $\Delta_{\text{env, val}} < -0.02$ for `"dissipative"`. Marked `applicable=False` for forced/non-oscillatory systems (never assumes conservation blindly).

---

## 6. Validation-Based Model Selection Objective (Priority 5)

Candidates $W$ are ranked strictly using the held-out validation continuation $[t_{N_{\text{train}}-1}, t_{N-1}]$:
$$J(W) = 1.0\,\text{NRMSE}_{\text{val}}(W) + 0.25\,\text{NRMSE}_{\text{deriv, train}}(W) + 0.05\,k_{\text{active}}(W) + 2.5\,\bigl(1 - S_{\text{phys}}(W)\bigr)$$
where $\text{NRMSE}_{\text{val}}$ measures forward RK45 trajectory error against raw observed $Q_{\text{obs}}[N_{\text{train}}-1:]$ normalized by $\operatorname{std}(Q_{\text{obs}})$ (capped at $50.0$ if unbounded), $k_{\text{active}} = \|W\|_0$ penalizes overfitting noise, and $S_{\text{phys}} \in [0,1]$ is the mean applicable physical check score. Once the winning support $S^*$ is finalized on validation, OLS coefficients on $S^*$ may optionally be refitted on the full observed training trajectory $[0, N-1]$ (`refit_full_on_winner=True`, accepted only if full-horizon rollout remains bounded) to match full-sample parameter variance of baseline methods without touching test trajectories or leaking selection criteria.
