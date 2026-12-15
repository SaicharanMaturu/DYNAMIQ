# PCAMD 2.0 — Architecture & Implementation

## 1. Module Separation & Backwards Preservation

DYNAMIQ v1.0 remains completely untouched so existing routes, UI behavior, unit tests, and v1.0 audit artifacts stay reproducible:
- Preserved v1.0 implementation: `run_pcamd_discovery` in [discovery.py](file:///d:/Documents/DYNAMIQ/backend/app/engines/discovery.py)
- Preserved v1.0 audit artifacts: `RESEARCH_AUDIT.md`, `PCAMD_MATHEMATICAL_FORMULATION.md`, `PCAMD_BENCHMARK_RESULTS.md`, `ABLATION_STUDY.md`, `RESEARCH_LIMITATIONS.md`, and `backend/benchmarks/audit_results.json`
- Separated PCAMD 2.0 engine: [pcamd_v2.py](file:///d:/Documents/DYNAMIQ/backend/app/engines/pcamd_v2.py)
- Separated unit test suite: [test_pcamd_v2.py](file:///d:/Documents/DYNAMIQ/backend/tests/test_pcamd_v2.py)
- Separated benchmark/ablation runner & results: [run_pcamd_v2_benchmarks.py](file:///d:/Documents/DYNAMIQ/backend/benchmarks/run_pcamd_v2_benchmarks.py) and `backend/benchmarks/pcamd_v2_results.json`

## 2. Structural Summary: PCAMD v1.0 vs. PCAMD 2.0

| Design Dimension | PCAMD v1.0 (`discovery.py`) | PCAMD 2.0 (`pcamd_v2.py`) |
|---|---|---|
| **System leakage** | Accepts `system_id`; physical checks branch directly on `"simple_pendulum"`, `"spring_mass"`, `"damped_spring_mass"`, `"rotating_rigid_body"` | Zero `system_id` parameter; source audit confirms zero system identifier strings; relies solely on `coord_units` and observed signals |
| **Column normalization** | Normalizes $\Theta$, solves, converts `W = W_norm / col_norms`, then thresholds `abs(W) < lam` (cancels normalization) | Normalizes $\Theta_{:,j}$ and $y$, runs iterative ridge STLSQ + thresholding strictly in dimensionless space, converts to physical units only after support converges |
| **Zero/near-zero columns** | Clamps `max(norm, 1e-8)` without masking inactive features | Explicitly masks `norm <= 1e-12` columns to `0.0`; handles zero-target cleanly without `NaN` or `LinAlgError` |
| **Collinear orbit handling** | Dense STLSQ + backward pruning only | Normalized STLSQ + backward pruning + Normalized OMP (`k=1..6`) + complexity-stratified multi-DoF retention |
| **Smoothing & differentiation** | Index heuristic `11 + 600*rel_noise`, 2nd-diff MAD noise estimate, filters full trace | Spectral period $\tau_{\text{dom}}$ cap ($\Delta t_{\text{win}} \le 0.25\tau_{\text{dom}}$), 4th-diff MAD noise estimate, optional observed $V_{\text{obs}}$ first-derivative path |
| **Candidate library trig gating** | Heuristic `"theta" in coord_names` | Coordinate setup metadata check `_is_angular_unit(unit)` (`rad` vs `m`) |
| **Physical constraints** | Hardcoded symbol checks on `x`/`sin(theta)`, assumes restoring/damping by `system_id` | 5 applicability-gated checks: dimensional/transcendental validity, equilibrium residual, envelope-scaled boundedness, central-diff Jacobian ($\kappa_{\text{eff}}, \gamma_{\text{eff}}$), and regime-conditional energy envelope |
| **Model ranking & selection** | Ranks on in-sample `train_rollout_rmse` over full filtered trace | Causal chronological split (`70%` train / `30%` validation) prior to smoothing; selects support strictly on validation rollout + train residual + sparsity + physics consistency |
| **ODE evaluation performance** | SymPy parsing/lambdify during evaluation without stiffness cap | Vectorized numpy library + `math`-based `scalar_fn` compiled per `LibraryTerm` inside `_build_candidate_rhs`, guarded by terminal blowup event and `max_rhs_evals=4000` |

## 3. Public API & Ablation Configuration

`discover_equations_pcamd_v2` takes only generic time-series arrays and sensor metadata:
- Required inputs: `t`, `Q_obs`, `coord_names`, `coord_units`
- Optional inputs: `vel_names`, `acc_names`, `V_obs`, `config: PCAMDV2Config`

`PCAMDV2Config` exposes deterministic boolean flags so every algorithmic component can be disabled independently for controlled ablation testing:
- `enable_column_normalization`
- `enable_omp_candidates`
- `enable_physical_time_smoothing`
- `enable_unit_gating`
- `enable_physical_constraints`
- `enable_validation_ranking`
- `enable_backward_pruning`

## 4. Verification Status

Running the full backend test suite after all PCAMD 2.0 and benchmark edits yielded:
- Command: `d:\Documents\DYNAMIQ\backend\.venv\Scripts\pytest.exe -v d:\Documents\DYNAMIQ\backend\tests`
- Result: **`16 passed, 1 warning in 91.64s`** (12 preserved v1.0 engine/AI/vision/API tests + 4 new PCAMD 2.0 unit/regression tests in [test_pcamd_v2.py](file:///d:/Documents/DYNAMIQ/backend/tests/test_pcamd_v2.py)):
  1. `test_column_normalization_scale_invariance_and_zero_guards`: Verifies exact support invariance across $10^8$ column rescaling (`1e-4` to `1e4`) and target rescaling (`25x`), zero/near-zero column masking, unbiased physical conversion, and failure of unnormalized thresholding on the same scaled problem.
  2. `test_zero_system_id_leakage_with_anonymous_sensors`: Confirms `system_id` and `_ground_truth_equations` are absent from `pcamd_v2.py` and discovers $-\frac{g}{l}\sin(\phi_{\text{sensor}})$ from anonymous `phi_sensor` (`rad`) observations.
  3. `test_independent_physical_constraints_and_assumptions`: Verifies detection of `"near_conservative"`, `"dissipative"`, and `"non_oscillatory_or_insufficient"` regimes, dimensional rejection of `sin(meters)` and unstable positive restoring stiffness, and `applicable=False` gating on projectile trajectories.
  4. `test_coarse_dt_and_unseen_ic_generalization`: Verifies `sin(theta)` recovery and unseen-IC generalization (`RMSE < 0.08`) on coarse `dt = 0.05 s` sampling.

## 5. Reproducible Commands

```powershell
# Run complete backend unit & integration suite (v1.0 + PCAMD 2.0)
d:\Documents\DYNAMIQ\backend\.venv\Scripts\pytest.exe -v d:\Documents\DYNAMIQ\backend\tests

# Run full controlled benchmark, matched-baseline comparison, ablation study, and probes
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
d:\Documents\DYNAMIQ\backend\.venv\Scripts\python.exe -u -W ignore d:\Documents\DYNAMIQ\backend\benchmarks\run_pcamd_v2_benchmarks.py
```
