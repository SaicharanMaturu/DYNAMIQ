# DYNAMIQ Research Validation and Novelty Audit

**Audit Scope:** Complete scientific, mathematical, and empirical evaluation of DYNAMIQ v1.0 (`backend/app/engines/`) without modifying application source code. All metrics and findings below are directly reproduced via `backend/benchmarks/run_research_audit.py` and logged in `backend/benchmarks/audit_results.json`.

---

## 1. Executive Verdict

DYNAMIQ v1.0 delivers a genuinely functional, modular computational mechanics platform integrating symbolic SymPy derivations, validated numerical solvers, PySINDy/PCAMD equation discovery, a Cholesky-SPD PyTorch Lagrangian Neural Network, OpenCV tracking, and Gemini-grounded assistance.

However, from a **research and scientific publication perspective**, our audit identifies three critical conclusions:
1. **PCAMD is not algorithmically novel in its current form:** Its empirical advantages over standard PySINDy come almost entirely from **MAD-adaptive Savitzky-Golay smoothing**, **non-redundant trig/poly library splitting**, and **greedy 1.5% backward stepwise pruning**—all known techniques—while its advertised **column normalization** is algebraically cancelled in code and its **physical constraint checks** had zero ablation effect across 1-DoF benchmarks (`no_physical_constraints` matched `full_pcamd` identically).
2. **The shipped Stage-7 comparison (`run_pcamd_discovery` vs `run_sindy_discovery`) is not apples-to-apples:** `run_sindy_discovery` receives noisy velocities, un-tuned differentiation, and unphysical $\sin(\dot{q})/\cos(\dot{q})$ terms. Under strictly matched inputs and smoothing, `SINDy-SR3-Matched` ties PCAMD at `100%` exact recovery on `0.5%`-noise `damped_spring_mass`, and `SINDy-STLSQ-Matched` achieves `6x` lower noise-free rollout error on `double_pendulum` (`0.0110` vs `0.0671`).
3. **Six concrete scientific bugs/limitations were verified across the other engines** (detailed in [RESEARCH_LIMITATIONS.md](RESEARCH_LIMITATIONS.md) and summarized below) that should be fixed before citing DYNAMIQ in formal research benchmarks.

---

## 2. Summary of Controlled Benchmarks & Ablations

Details in [PCAMD_BENCHMARK_RESULTS.md](PCAMD_BENCHMARK_RESULTS.md), [ABLATION_STUDY.md](ABLATION_STUDY.md), and [PCAMD_MATHEMATICAL_FORMULATION.md](PCAMD_MATHEMATICAL_FORMULATION.md).

- **Where PCAMD excels:** On noisy position-only `spring_mass` (`100%` exact support across `0–3%` noise vs `0–20%` for matched STLSQ/SR3) by pruning energy-manifold nullspace terms (`1 - x^2 - (1/16)vx^2 = 0`), on `3%`-noise `damped_spring_mass` (`100%` vs `40%`), and maintaining `100%` bounded rollouts on noisy `double_pendulum` (`0.215–0.235` RMSE vs `0%` boundedness for matched SR3).
- **Where PCAMD fails or struggles:**
  - Ranks linear `-9.07*theta` above true `-9.81*sin(theta)` on `40%` of seeds at `0.5–1%` pendulum noise (`60%` exact support).
  - Over-prunes `double_pendulum` couplings at `0%` noise (`0.0671` vs `0.0110` for matched STLSQ) and cannot represent rational $M^{-1}(q)$ denominators.
  - Smoothing window scales with point count rather than physical time, failing at coarse `dt = 0.05 s` (`spring_mass` 1% noise -> `1.25 s` window -> spurious quadratic model).

---

## 3. Verified Scientific Audit Findings Across All Engines

| Engine | Verified Finding | Observed Evidence (`audit_results.json`) | Severity |
| :--- | :--- | :--- | :---: |
| **Derivation** | Sequential 1D `sp.series` leaves bilinear cross-terms in multivariate linearization. | `sin(x) + x*y` linearized to `x*y + x` instead of `x`. | High |
| **Simulation** | `projectile` stability diagnostic ignores real-axis drag stiffness `-c_drag/m`. | `c_drag=60, dt=0.05`: reported `omega_dt=0.0` (`caution`), diverged with error `9431.69`. | High |
| **Simulation** | Explicit predictor Velocity Verlet loses symplecticity on coupled $M(q)$ systems. | `double_pendulum` (`dt=0.005`): Verlet drift `3.92%` vs DOP853 `2.67e-10`. | Medium |
| **Validation** | Unnormalized `fd_residual < 0.25` triggers false warning on stiff systems. | `k=500, dt=0.01, DOP853`: exact error `3.50e-10`, yet `discrete_gradient_rmse=2.94` (`warning`). | Medium |
| **Validation** | `check_dimensional_consistency` checks hardcoded templates, not AI-discovered ODEs. | Static lookup in `validation.py:87-136`. | Medium |
| **Discovery** | PCAMD cancels column normalization before thresholding (`W = W_norm / col_norms`). | `true_col_norm_threshold` ablation yielded identical results in `44/45` runs. | Medium |
| **Discovery** | PCAMD constraint check leaks `system_id` to apply restoring-force signs. | `discovery.py:925` branches on `"spring_mass"`, `"damped_spring_mass"`, `"simple_pendulum"`. | High |
| **Discovery** | `run_sindy_discovery` evaluates $R^2$ against smoothed FD rather than true RHS. | `discovery.py:237` uses `model.differentiation_method(clean_X, t)`. | Medium |
| **LNN** | Fails out-of-distribution (`theta_0=2.3` outside `[-1.3, 1.3]`) & trains on oracle $\ddot{q}$. | Pendulum RMSE jumps `0.0496` (in-dist) $\rightarrow$ `1.900 rad` (OOD); `H_theta` drift `6.2e-5`. | Medium |
| **Vision** | Uninterpolated FFT bin width causes large parameter error on short `2.5s` videos. | Pendulum $g$ error `24.4%` (`7.42` vs `9.81`); Spring $k/m$ error `53.8%` (`24.61` vs `16.0`). | High |

---

## 4. Prioritized Proposed Improvements (Before Code Changes)

1. **Fix `derivation.py` Multivariate Linearization:** Replace sequential `sp.series` with exact Jacobian evaluation $\mathbf{J}(\mathbf{0})\mathbf{z} = \sum_i \left.\frac{\partial f}{\partial z_i}\right|_{\mathbf{z}=0} z_i$.
2. **Fix `vision.py` Frequency Estimation:** Replace discrete FFT `argmax` with quadratic/parabolic spectral peak interpolation + nonlinear least-squares sinusoidal time-domain fit (capturing frequency and exponential damping $\zeta$ simultaneously).
3. **Fix `simulation.py` & `validation.py` Numerical Diagnostics:** Include negative real eigenvalues $(c_{drag}/m)\Delta t$ in RK4 stability checks; normalize `fd_residual` by `rms(acceleration)`; add SymPy-based dimensional checking for discovered equations.
4. **Upgrade PCAMD into a Genuinely Principled Method:**
   - Remove `system_id` branching (`line 925`) and use **data-driven equilibrium / sign inference** or **symplectic/Lagrangian structural constraints** (e.g., constrained convex optimization enforcing $E$ or $H$ conservation / dissipativity directly inside regression, not post-hoc!).
   - Replace point-count smoothing heuristic with **SURE / GCV / cross-validated physical-time Savitzky-Golay** or **Weak-Form SINDy** integration (`WeakPDELibrary`) to eliminate second-derivative noise amplification.
   - Score candidate models on a **held-out temporal validation split** (or multi-trajectory cross-validation) rather than in-sample training RMSE, fixing the `simple_pendulum` `theta` vs `sin(theta)` tie.
   - Fix cancelled column normalization (`W_norm` thresholding) and evaluate `SINDy` baselines on matched inputs.
5. **Upgrade LNN (`deep_learning.py`):** Add periodic angle embedding $(\sin\theta, \cos\theta)$ for rotational coordinates to enable full-circle OOD generalization, and support training from noisy position trajectories via trajectory shooting or smoothed derivatives.

---

## 5. Reproduction Commands

```powershell
# 1. Run full controlled benchmark, ablation suite, and verification probes
d:\Documents\DYNAMIQ\backend\.venv\Scripts\python.exe -W ignore::UserWarning -u d:\Documents\DYNAMIQ\backend\benchmarks\run_research_audit.py

# 2. Run core functional unit & integration tests
d:\Documents\DYNAMIQ\backend\.venv\Scripts\pytest.exe -v d:\Documents\DYNAMIQ\backend\tests
```
