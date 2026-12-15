# PCAMD Controlled Experimental Comparison

Controlled benchmark results comparing **Standard PySINDy STLSQ**, **Standard PySINDy SR3**, and **PCAMD** across identical trajectories, random seeds, noise levels, and unseen initial conditions.

---

## 1. Experimental Protocol & Reproducibility

- **Reproducible Command:**
  ```powershell
  d:\Documents\DYNAMIQ\backend\.venv\Scripts\python.exe -W ignore::UserWarning -u d:\Documents\DYNAMIQ\backend\benchmarks\run_research_audit.py
  ```
- **Raw Output Artifact:** [audit_results.json](backend/benchmarks/audit_results.json) (completed in `129.54 s`).
- **Random Seeds ($N=5$):** `[7, 19, 42, 101, 256]`
- **Relative Gaussian Noise Levels:** `[0.0, 0.005, 0.01, 0.03]` (scaled by feature standard deviation $\max(\operatorname{std}, 10^{-2})$)
- **Simulation Grid:** `DOP853` reference (`rtol=1e-10, atol=1e-12`), `t_end = 6.0 s`, `dt = 0.01 s` (`601` points).

### Five Method Configurations Evaluated
1. `SINDy-STLSQ-Shipped`: Exact `run_sindy_discovery` configuration (`Poly(2)+Fourier(1)`, `STLSQ(threshold=0.05, alpha=1e-4)`, `SmoothedFiniteDifference` when noisy, full noisy state $(q, \dot{q})$).
2. `SINDy-SR3-Shipped`: Exact `run_sindy_discovery` SR3 configuration (`SR3(reg_weight_lam=0.025, L0, max_iter=30)`).
3. `SINDy-STLSQ-Matched`: Controlled apples-to-apples PySINDy `STLSQ(threshold=0.05, alpha=1e-4)` receiving the **exact same position-only input $Q_{obs}$**, **exact same adaptive Savitzky-Golay $(q, \dot{q}, \ddot{q})$**, **exact same 5% boundary trim**, and **exact same candidate design matrix** as PCAMD (`trig` for `simple_pendulum`, `poly` for spring systems, `combined` for `double_pendulum`).
4. `SINDy-SR3-Matched`: Controlled `ps.SR3(reg_weight_lam=0.05, regularizer="L0", max_iter=300)` on the exact same smoothed matrix as PCAMD.
5. `PCAMD (Current)`: Exact `run_pcamd_discovery` algorithm (`lam` sweep `[0.01, 0.03, 0.08, 0.2, 0.5]`, `alpha=1e-6` ridge STLSQ, `1.5%` greedy backward pruning, constraint checks, composite ranking).

> **Note on Evaluation Fairness:** All methods are evaluated against **true noise-free ODE derivatives** `build_rhs(system_id, params)` and **true DOP853 rollouts on unseen initial conditions** (never against smoothed finite differences).

---

## 2. System 1: Simple Pendulum ($\ddot{\theta} = -9.81\sin\theta$)

- **Train IC:** `theta = 0.8, omega = 0.0` | **Unseen Test ICs:** `[0.5, 0.4]` and `[1.2, -0.3]`

| Noise | Method | Exact Support | F1 | Coeff Err (%) | Terms | Viol Rate | Unseen Deriv RMSE | Unseen Rollout RMSE | Bounded |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.000` | SINDy-STLSQ-Shipped | **100%** | 1.000 | 0.015% | 1.0 | 0% | 7.88e-4 | 9.42e-4 | 100% |
| `0.000` | SINDy-SR3-Shipped | 0% | 0.400 | 0.033% | 4.0 | 0% | 1.04e+4 | Diverged | 0% |
| `0.000` | SINDy-STLSQ-Matched | **100%** | 1.000 | **0.0001%** | 1.0 | 0% | **4.65e-6** | **2.82e-6** | 100% |
| `0.000` | SINDy-SR3-Matched | **100%** | 1.000 | 0.0008% | 1.0 | 0% | 4.42e-5 | 2.64e-5 | 100% |
| `0.000` | PCAMD (Current) | **100%** | 1.000 | **0.0001%** | 1.0 | 0% | **4.68e-6** | **2.84e-6** | 100% |
| `0.005` | SINDy-STLSQ-Shipped | 0% | 0.281 | 3.73% | 6.2 | 20% | 1.545 | 0.2824 | 60% |
| `0.005` | SINDy-SR3-Shipped | 0% | 0.288 | 3.48% | 6.0 | 0% | 2.105 | 0.2759 | 50% |
| `0.005` | SINDy-STLSQ-Matched | 0% | 0.333 | 4.77% | 5.0 | 0% | 1.218 | 0.1609 | 100% |
| `0.005` | SINDy-SR3-Matched | 0% | 0.407 | 4.52% | 4.0 | 0% | 1.111 | 0.1371 | 100% |
| `0.005` | PCAMD (Current) | **60%** | **0.600** | 40.10%* | **1.0** | 0% | **0.220** | **0.1149** | 100% |
| `0.010` | SINDy-STLSQ-Shipped | 0% | 0.267 | 7.03% | 6.6 | 20% | 2.815 | 0.4264 | 80% |
| `0.010` | SINDy-SR3-Shipped | 0% | 0.294 | 6.83% | 6.0 | 0% | 2.895 | 0.3807 | 70% |
| `0.010` | SINDy-STLSQ-Matched | 0% | 0.333 | 11.58% | 5.0 | 0% | 1.223 | 0.1655 | 100% |
| `0.010` | SINDy-SR3-Matched | 0% | 0.387 | 11.48% | 4.2 | 0% | 1.166 | 0.1787 | 100% |
| `0.010` | PCAMD (Current) | **60%** | **0.600** | 40.16%* | **1.0** | 0% | **0.225** | **0.1180** | 100% |
| `0.030` | SINDy-STLSQ-Shipped | 0% | 0.234 | 22.05% | 7.6 | 60% | 3.441 | 0.4004 | 80% |
| `0.030` | SINDy-SR3-Shipped | 0% | 0.257 | 20.44% | 6.8 | 20% | 4.002 | 0.3573 | 60% |
| `0.030` | SINDy-STLSQ-Matched | 0% | 0.413 | 18.25% | 4.2 | 0% | 1.089 | 0.1986 | 100% |
| `0.030` | SINDy-SR3-Matched | 0% | 0.373 | 18.33% | 4.4 | 0% | 1.090 | 0.1930 | 100% |
| `0.030` | PCAMD (Current) | **80%** | **0.800** | 20.54%* | **1.0** | 0% | **0.137** | **0.0735** | 100% |

*\*Diagnostic Note:* At `0.005/0.01` noise, PCAMD selected the linear `poly` candidate `-9.07 * theta` instead of `-9.81 * sin(theta)` on 2 of 5 seeds (`40.1%` mean error reflects `0.4 * 100% + 0.6 * 0.26%`), and on 1 of 5 seeds at `0.03` noise, because both have 1 term and `C=1.0` on moderate amplitude (`0.8` rad).

---

## 3. System 2: Spring-Mass ($\ddot{x} = -16 x$)

- **Train IC:** `x = 1.0, vx = 0.0` | **Unseen Test ICs:** `[0.7, 1.2]` and `[-1.3, 0.5]`

| Noise | Method | Exact Support | F1 | Coeff Err (%) | Terms | Viol Rate | Unseen Deriv RMSE | Unseen Rollout RMSE | Bounded |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.000` | SINDy-STLSQ-Shipped | **100%** | 1.000 | 0.026% | 1.0 | 0% | 3.07e-3 | 2.73e-3 | 100% |
| `0.000` | SINDy-SR3-Shipped | 0% | 0.400 | 0.025% | 4.0 | 0% | 1.72e+4 | Diverged | 0% |
| `0.000` | SINDy-STLSQ-Matched | **100%** | 1.000 | **0.0005%** | 1.0 | 0% | **5.84e-5** | **2.63e-5** | 100% |
| `0.000` | SINDy-SR3-Matched | 0% | 0.400 | 0.0005% | 4.0 | 0% | 3.412 | 0.3151 | 50% |
| `0.000` | PCAMD (Current) | **100%** | 1.000 | **0.0005%** | 1.0 | 0% | **5.85e-5** | **2.63e-5** | 100% |
| `0.005` | SINDy-STLSQ-Shipped | 0% | 0.290 | 1.46% | 6.0 | 0% | 0.673 | 0.1662 | 90% |
| `0.005` | SINDy-SR3-Shipped | 0% | 0.373 | 1.30% | 4.4 | 0% | 0.754 | 0.1896 | 100% |
| `0.005` | SINDy-STLSQ-Matched | 20% | 0.467 | 0.95% | 4.2 | 0% | 1.927 | 0.5315 | 90% |
| `0.005` | SINDy-SR3-Matched | 0% | 0.460 | 0.93% | 3.4 | 0% | 2.238 | 0.2407 | 90% |
| `0.005` | PCAMD (Current) | **100%** | **1.000** | **0.069%** | **1.0** | 0% | **0.0080** | **0.0036** | 100% |
| `0.010` | SINDy-STLSQ-Shipped | 0% | 0.271 | 2.96% | 6.4 | 0% | 0.928 | 0.1872 | 90% |
| `0.010` | SINDy-SR3-Shipped | 0% | 0.337 | 2.84% | 5.0 | 0% | 0.956 | 0.1989 | 100% |
| `0.010` | SINDy-STLSQ-Matched | 0% | 0.400 | 2.15% | 4.4 | 0% | 1.855 | 0.6208 | 100% |
| `0.010` | SINDy-SR3-Matched | 0% | 0.420 | 2.16% | 3.8 | 0% | 2.258 | 0.3104 | 100% |
| `0.010` | PCAMD (Current) | **100%** | **1.000** | **0.175%** | **1.0** | 0% | **0.0204** | **0.0091** | 100% |
| `0.030` | SINDy-STLSQ-Shipped | 0% | 0.273 | 7.64% | 6.4 | 0% | 1.960 | 0.2877 | 90% |
| `0.030` | SINDy-SR3-Shipped | 0% | 0.305 | 7.70% | 5.6 | 0% | 2.018 | 0.3474 | 90% |
| `0.030` | SINDy-STLSQ-Matched | 0% | 0.328 | 3.18% | 5.2 | 0% | 1.462 | 0.3559 | 100% |
| `0.030` | SINDy-SR3-Matched | 0% | 0.440 | 3.17% | 3.6 | 0% | 1.770 | 0.2240 | 100% |
| `0.030` | PCAMD (Current) | **100%** | **1.000** | **0.381%** | **1.0** | 0% | **0.0444** | **0.0198** | 100% |

*Critical Observation:* Both `SR3` variants and noisy `STLSQ-Matched` suffer from **energy-manifold collinearity** along a single conservative orbit ($1 - x^2 - \frac{1}{16}\dot{x}^2 \equiv 0$), retaining spurious `1`, `x^2`, `vx^2` terms that cause large unseen-IC error (`0.224–0.621`). PCAMD's backward pruning eliminates these nullspace artifacts cleanly.

---

## 4. System 3: Damped Spring-Mass ($\ddot{x} = -16 x - 0.8 \dot{x}$)

- **Train IC:** `x = 1.0, vx = 0.0` | **Unseen Test ICs:** `[0.8, 1.0]` and `[-1.1, -0.5]`

| Noise | Method | Exact Support | F1 | Coeff Err (%) | Terms | Viol Rate | Unseen Deriv RMSE | Unseen Rollout RMSE | Bounded |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.000` | SINDy-STLSQ-Shipped | **100%** | 1.000 | 0.038% | 2.0 | 0% | 1.30e-3 | 5.34e-4 | 100% |
| `0.000` | SINDy-SR3-Shipped | **100%** | 1.000 | 0.033% | 2.0 | 0% | 1.10e-3 | 4.85e-4 | 100% |
| `0.000` | SINDy-STLSQ-Matched | **100%** | 1.000 | **0.0003%** | 2.0 | 0% | **1.28e-5** | **2.68e-6** | 100% |
| `0.000` | SINDy-SR3-Matched | **100%** | 1.000 | **0.0003%** | 2.0 | 0% | **1.28e-5** | **2.68e-6** | 100% |
| `0.000` | PCAMD (Current) | **100%** | 1.000 | **0.0003%** | 2.0 | 0% | **1.29e-5** | **2.71e-6** | 100% |
| `0.005` | SINDy-STLSQ-Shipped | 0% | 0.514 | 0.72% | 5.8 | 0% | 0.0163 | **0.00156** | 100% |
| `0.005` | SINDy-SR3-Shipped | 0% | 0.603 | 0.84% | 4.8 | 0% | 0.0243 | 0.00251 | 100% |
| `0.005` | SINDy-STLSQ-Matched | 40% | 0.808 | 0.92% | 3.2 | 0% | 0.0405 | 0.00533 | 100% |
| `0.005` | SINDy-SR3-Matched | **100%** | **1.000** | **0.76%** | **2.0** | 0% | **0.0181** | 0.00374 | 100% |
| `0.005` | PCAMD (Current) | **100%** | **1.000** | 0.81% | **2.0** | 0% | **0.0181** | 0.00375 | 100% |
| `0.010` | SINDy-STLSQ-Shipped | 0% | 0.514 | 1.45% | 5.8 | 0% | 0.0322 | **0.00292** | 100% |
| `0.010` | SINDy-SR3-Shipped | 0% | 0.574 | 1.99% | 5.2 | 0% | 0.0487 | 0.00495 | 100% |
| `0.010` | SINDy-STLSQ-Matched | 20% | 0.722 | 1.07% | 3.8 | 0% | 0.0681 | 0.00816 | 100% |
| `0.010` | SINDy-SR3-Matched | 80% | 0.960 | **0.88%** | 2.2 | 0% | 0.0329 | 0.00607 | 100% |
| `0.010` | PCAMD (Current) | **100%** | **1.000** | 0.93% | **2.0** | 0% | **0.0237** | 0.00489 | 100% |
| `0.030` | SINDy-STLSQ-Shipped | 0% | 0.433 | 6.44% | 7.4 | 0% | 0.1165 | 0.01030 | 100% |
| `0.030` | SINDy-SR3-Shipped | 0% | 0.500 | 6.14% | 6.0 | 0% | 0.1488 | 0.01506 | 100% |
| `0.030` | SINDy-STLSQ-Matched | 0% | 0.590 | 2.16% | 4.8 | 0% | 0.1285 | 0.01332 | 100% |
| `0.030` | SINDy-SR3-Matched | 40% | 0.827 | 1.81% | 3.0 | 0% | 0.1049 | 0.01239 | 100% |
| `0.030` | PCAMD (Current) | **100%** | **1.000** | **1.52%** | **2.0** | 0% | **0.0401** | **0.00854** | 100% |

*Key Insight:* On damped spirals, energy decays continuously so the energy-manifold collinearity disappears; consequently `SINDy-SR3-Matched` closely matches PCAMD at `0.005–0.01` noise, while PCAMD pulls ahead on exact sparsity at `0.03` noise via threshold sweep + backward pruning.

---

## 5. System 4: Double Pendulum (2-DoF Coupled Multibody)

- **Train IC:** `theta1 = 0.6, theta2 = 0.8, omega1 = 0.0, omega2 = 0.0` | **Unseen Test IC:** `[0.4, 0.5, 0.2, -0.2]`
- **Representation Caveat:** Exact Euler-Lagrange accelerations contain rational denominators $1 / (m_1 + m_2 \sin^2(\theta_1 - \theta_2))$, which **none** of the linear-in-parameters libraries (`SINDy` or `PCAMD`) can represent identically; hence exact support recovery is marked N/A and comparison evaluates approximation RMSE, sparsity, and rollout stability.

| Noise | Method | Active Acc Terms | Unseen Deriv RMSE | Unseen Rollout RMSE | Bounded Rate |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0.000` | SINDy-STLSQ-Shipped | 30.0 | 33.011 | Diverged | 0% |
| `0.000` | SINDy-SR3-Shipped | 30.0 | 130.378 | Diverged | 0% |
| `0.000` | SINDy-STLSQ-Matched | 32.0 | **0.066** | **0.0110** | 100% |
| `0.000` | SINDy-SR3-Matched | 34.0 | 0.156 | 0.0196 | 100% |
| `0.000` | PCAMD (Current) | **7.0** | 0.198 | 0.0671 | 100% |
| `0.005` | SINDy-STLSQ-Shipped | 37.4 | 1.799 | 0.3508 | 20% |
| `0.005` | SINDy-SR3-Shipped | 30.4 | 1.852 | Diverged | 0% |
| `0.005` | SINDy-STLSQ-Matched | 42.2 | 4.907 | Diverged | 0% |
| `0.005` | SINDy-SR3-Matched | 37.4 | 9.225 | Diverged | 0% |
| `0.005` | PCAMD (Current) | **4.2** | **0.536** | **0.2151** | **100%** |
| `0.010` | SINDy-STLSQ-Shipped | 40.0 | 1.854 | 0.2999 | 40% |
| `0.010` | SINDy-SR3-Shipped | 34.0 | 1.864 | Diverged | 0% |
| `0.010` | SINDy-STLSQ-Matched | 44.2 | 6.039 | Diverged | 0% |
| `0.010` | SINDy-SR3-Matched | 39.2 | 13.484 | Diverged | 0% |
| `0.010` | PCAMD (Current) | **4.2** | **1.114** | **0.2348** | **100%** |
| `0.030` | SINDy-STLSQ-Shipped | 43.6 | 2.132 | Diverged | 0% |
| `0.030` | SINDy-SR3-Shipped | 39.6 | 2.147 | Diverged | 0% |
| `0.030` | SINDy-STLSQ-Matched | 43.6 | 3.862 | 0.5102 | 60% |
| `0.030` | SINDy-SR3-Matched | 39.6 | 8.237 | Diverged | 0% |
| `0.030` | PCAMD (Current) | **4.6** | **1.360** | **0.2250** | **100%** |

*Key Insight:* At `0.0` noise, `SINDy-STLSQ-Matched` (`32` terms) achieves `6x` lower rollout error than PCAMD (`0.0110` vs `0.0671`), showing PCAMD's `1.5%` backward pruning over-prunes valid nonlinear couplings when exact rational basis terms are absent. Under noise (`0.005–0.03`), dense SINDy fits diverge (`0–60%` boundedness), whereas PCAMD's sparsity + boundedness filter preserves `100%` bounded rollouts with `4.2–4.6` terms.
