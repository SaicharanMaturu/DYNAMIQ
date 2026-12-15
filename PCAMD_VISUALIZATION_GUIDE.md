# PCAMD 2.0 Visualization Guide (`/pcamd`)

## 1. Interactive 10-Stage Pipeline Visualizer
The PCAMD 2.0 Research Lab (`frontend/src/app/pcamd/page.tsx`, backed by `POST /api/discovery/pcamd-v2`) exposes all 10 genuinely implemented algorithmic steps inside `backend/app/engines/pcamd_v2.py`:

| Stage | Mathematical Operation | Observed Diagnostics in UI |
| :--- | :--- | :--- |
| **1. Observation Input** | Time series $Q_{\text{obs}}(t)$, optional $V_{\text{obs}}(t)$, strictly causal train/val split ($70\%/30\%$) before smoothing | Raw trajectory points plotted vs time (`stage_data.raw_q`) |
| **2. Noise Estimation** | 4th finite-difference Median Absolute Deviation (MAD) scale estimator | Relative noise estimate `smoothing.est_rel_noise` (%) |
| **3. Physical-Time Smoothing** | Spectral FFT dominant period $\tau_{\text{dom}}$ caps Savitzky-Golay window $\le 0.25\tau_{\text{dom}}$ | `dominant_period`, `window_pts`, `window_seconds`, Raw vs Smoothed Plotly chart |
| **4. Mechanics-Aware Library** | Builds basis functions gated purely on setup units (`rad` allows trig `sin`/`cos`; meters block ungrounded trig) | Dimension tags (`dim`: `L`, `L T^-1`, `1`) and transcendental flags |
| **5. Column & Target Normalization** | Unit-norm scaling $\tilde{\Theta}_{:,j} = \Theta_{:,j}/\|\Theta_{:,j}\|_2$, $\tilde{y} = y/\|y\|_2$ safely guarding zero columns | `col_norm_l2` and normalized weights per term |
| **6. Normalized STLSQ + Pruning** | Hard thresholding $|\tilde{w}_j| \ge \lambda$ inside normalized space + backward drop test (`rel_tol=1.012`) + unbiased physical OLS refit | Selected vs Pruned table showing normalized weights alongside physical coefficients |
| **7. Normalized OMP Candidates** | Greedy orthogonal correlation pursuit generating parsimonious supports ($1\dots 6$ terms) | Breaks single-orbit energy-manifold collinearity (e.g. $x$ vs $x^3 + x\dot{x}^2$) |
| **8. Five Physical Checks (Zero-Leakage)** | Regime priors inferred solely from training data (`dissipation`, `is_oscillatory`, `restoring_corr`), checking Dimension, Equilibrium, Stability, Restoring/Damping Jacobian, and Energy Envelope | Prior readout + 5 `PASS / FAIL / N/A` check cards (`selected_summary.physical_checks`) |
| **9. Validation Split Ranking** | Evaluates candidates on causal held-out validation rollout error + derivative residual + parsimony + physics penalty | Ranked `candidate_ranking` table with `rollout_nrmse` and `composite_score` |
| **10. Winner Refit & Unseen Test** | Refits selected support on full window, verifies boundedness, tests generalization on perturbed unseen initial condition | Final LaTeX ODE + Unseen IC RMSE (`unseen_ic_rollout_rmse`) |

## 2. Live Ablation Switches & Saved 5-Seed Benchmark Archive
Users can toggle each algorithmic component (`Column Normalization`, `Physical-Time Smoothing`, `Unit Gating`, `5 Physical Checks`, `Validation Ranking`, `OMP Candidates`, `Backward Pruning`) directly against live data, and inspect archived 5-seed empirical results (`GET /api/research/pcamd-benchmarks` reading `pcamd_v2_results.json`) comparing PCAMD v1.0, PCAMD 2.0, STLSQ, and SR3 across all noise levels.
