# PCAMD Component Ablation Study

Empirical ablation measurements disabling one PCAMD component at a time across `simple_pendulum`, `spring_mass`, and `damped_spring_mass` over `5` random seeds (`[7, 19, 42, 101, 256]`) and `3` noise levels (`0.0`, `0.01`, `0.03`). All numbers are taken directly from [audit_results.json](backend/benchmarks/audit_results.json).

---

## 1. Ablation Variants Tested

1. `full_pcamd`: Complete current `run_pcamd_discovery` algorithm.
2. `no_adaptive_smoothing`: Replaces MAD-adaptive Savitzky-Golay with unsmoothed 2nd-order `np.gradient` (`Q_smooth = Q_obs`).
3. `no_mechanics_lib_split`: Merges `trig` and `poly` bases into a single combined collinear library (`theta, sin(theta), cos(theta), theta^3, ...`).
4. `no_backward_pruning`: Disables greedy `1.5%` MSE backward term elimination.
5. `true_col_norm_threshold`: Fixes PCAMD's cancelled column normalization (`W_curr_norm < lam * ||Target||`) to test whether true column normalization changes outcomes.
6. `no_physical_constraints`: Sets physical consistency penalty weight `2.5 -> 0.0`.
7. `no_multi_criteria_ranking`: Selects candidate solely by lowest in-sample `derivative_rmse`.

---

## 2. Ablation Results: Simple Pendulum ($\ddot{\theta} = -9.81\sin\theta$)

| Noise | Variant | Exact Support | F1 | Coeff Err (%) | Terms | Viol Rate | Unseen Rollout RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `full_pcamd` | 100% | 1.000 | 0.0001% | 1.0 | 0% | 2.84e-6 |
| `0.00` | `no_adaptive_smoothing` | 100% | 1.000 | 0.0306% | 1.0 | 0% | 9.58e-4 |
| `0.00` | *(all other variants)* | 100% | 1.000 | 0.0001% | 1.0 | 0% | 2.84e-6 |
| `0.01` | `full_pcamd` | 60% | 0.600 | 40.16% | 1.0 | 0% | 0.1180 |
| `0.01` | `no_adaptive_smoothing` | 80% | 0.800 | 23.46% | 1.0 | 0% | 0.1796 |
| `0.01` | `no_mechanics_lib_split` | **100%** | **1.000** | **0.27%** | 1.0 | 0% | **0.0086** |
| `0.01` | `no_backward_pruning` | **0%** | **0.400** | 46.02% | 2.0 | 0% | 0.1144 |
| `0.01` | `true_col_norm_threshold` | 60% | 0.600 | 40.16% | 1.0 | 0% | 0.1180 |
| `0.01` | `no_physical_constraints` | 60% | 0.600 | 40.16% | 1.0 | 0% | 0.1180 |
| `0.01` | `no_multi_criteria_ranking` | 80% | 0.800 | 20.19% | 1.0 | 0% | 0.0633 |
| `0.03` | `full_pcamd` | **80%** | **0.800** | **20.54%** | **1.0** | **0%** | **0.0735** |
| `0.03` | `no_adaptive_smoothing` | 40% | 0.400 | 76.53% | 1.0 | 0% | 0.8630 |
| `0.03` | `no_mechanics_lib_split` | **20%** | **0.360** | **1,612,153%** | **2.2** | **40%** | **0.3852** |
| `0.03` | `no_backward_pruning` | **0%** | **0.133** | 82.29% | 1.6 | 0% | 0.1870 |
| `0.03` | `true_col_norm_threshold` | 80% | 0.800 | 20.54% | 1.0 | 0% | 0.0735 |
| `0.03` | `no_physical_constraints` | 80% | 0.800 | 20.54% | 1.0 | 0% | 0.0735 |
| `0.03` | `no_multi_criteria_ranking` | 40% | 0.400 | 60.37% | 1.0 | 0% | 0.1824 |

---

## 3. Ablation Results: Spring-Mass ($\ddot{x} = -16 x$)

| Noise | Variant | Exact Support | F1 | Coeff Err (%) | Terms | Unseen Rollout RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `full_pcamd` | 100% | 1.000 | 0.0005% | 1.0 | 2.63e-5 |
| `0.00` | `no_adaptive_smoothing` | 100% | 1.000 | 0.0533% | 1.0 | 2.77e-3 |
| `0.01` | `full_pcamd` | **100%** | **1.000** | **0.175%** | **1.0** | **0.0091** |
| `0.01` | `no_adaptive_smoothing` | 100% | 1.000 | **3.034%** | 1.0 | **0.1565** |
| `0.01` | `no_backward_pruning` | **60%** | **0.867** | **1.316%** | **1.4** | **0.0443** |
| `0.01` | `no_mech_split / true_col_norm / no_phys / no_rank` | 100% | 1.000 | 0.175% | 1.0 | 0.0091 |
| `0.03` | `full_pcamd` | **100%** | **1.000** | **0.381%** | **1.0** | **0.0198** |
| `0.03` | `no_adaptive_smoothing` | **0%** | **0.000** | **100.0%** | 1.0 | **1.0036** |
| `0.03` | `no_backward_pruning` | **60%** | **0.867** | **2.847%** | **1.4** | **0.0917** |
| `0.03` | `no_mech_split / true_col_norm / no_phys / no_rank` | 100% | 1.000 | 0.381% | 1.0 | 0.0198 |

---

## 4. Ablation Results: Damped Spring-Mass ($\ddot{x} = -16 x - 0.8 \dot{x}$)

| Noise | Variant | Exact Support | F1 | Coeff Err (%) | Terms | Unseen Rollout RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `full_pcamd` | 100% | 1.000 | 0.0003% | 2.0 | 2.71e-6 |
| `0.00` | `no_adaptive_smoothing` | 100% | 1.000 | 0.0656% | 2.0 | 5.62e-4 |
| `0.01` | `full_pcamd` | **100%** | **1.000** | **0.930%** | **2.0** | **0.0049** |
| `0.01` | `no_adaptive_smoothing` | **0%** | **0.667** | **51.27%** | **1.0** | **0.4615** |
| `0.01` | *(all other variants)* | 100% | 1.000 | 0.930% | 2.0 | 0.0049 |
| `0.03` | `full_pcamd` | **100%** | **1.000** | **1.516%** | **2.0** | **0.0085** |
| `0.03` | `no_adaptive_smoothing` | **0%** | **0.667** | **66.56%** | **1.0** | **0.6877** |
| `0.03` | *(all other variants)* | 100% | 1.000 | 1.516% | 2.0 | 0.0085 |

---

## 5. Key Causal Conclusions from Ablations

1. **Adaptive Savitzky-Golay Smoothing is the single highest-impact component:** Removing it collapses exact recovery to `0%` on `spring_mass` (3% noise) and `damped_spring_mass` (1% and 3% noise, losing the damping coefficient entirely) and raises unseen rollout RMSE by `12x–80x`.
2. **Backward Stepwise Pruning is essential for exact sparsity:** Disabling it drops exact support recovery from `60–80%` to `0%` on `simple_pendulum` and from `100%` to `60%` on noisy `spring_mass`.
3. **Mechanics Library Splitting prevents catastrophic collinearity at 3% noise (with a 1%-noise ranking caveat):** At `3%` noise on `simple_pendulum`, merging `theta` and `sin(theta)` causes `1.61e6%` coefficient explosion and `40%` physical constraint violations. However, at `1%` noise, splitting `trig` and `poly` exposed a ranking flaw where `full_pcamd` ranked linear `-9.07*theta` above `-9.81*sin(theta)` on `2/5` seeds (`60%` vs `100%` for `combined`).
4. **Column Normalization (`true_col_norm_threshold`) has near-zero impact:** Current code cancels normalization before thresholding, and even fixing it leaves metrics unchanged across 44 of 45 runs (`0.0000003%` difference on `damped_spring_mass`) because backward pruning dominates support selection.
5. **Physical Constraints (`no_physical_constraints`) had zero measurable effect on these systems:** Every pruned candidate already achieved `consistency = 1.0`, meaning the constraint penalty term `2.5*(1 - C)` stayed `0.0` across all selected models.
6. **Multi-Criteria Ranking helps at 3% pendulum noise (`80%` vs `40%`)** by rejecting noisy single-term linear approximations with worse rollout fit, though it shows slight tie-breaking sensitivity at `1%` noise (`60%` vs `80%`).
