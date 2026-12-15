# PCAMD 2.0 — Verified Limitations, Trade-offs & Boundary Conditions

In keeping with strict empirical reporting, this document records every verified weakness, unresolved trade-off, and non-claim observed during PCAMD 2.0 testing and benchmarking.

---

## 1. Honest Trade-Offs Observed in Benchmarks

1. **Position-Only (`V_obs=None`) Trade-Off vs. `PCAMD v1.0` on High-Noise `simple_pendulum`:**
   When velocity observations are withheld (`pcamd_v2_pos_only`) and second derivatives must be estimated solely from noisy position $\theta_{\text{obs}}$, holding out 30% of a `6.0 s` trajectory leaves only `4.2 s` (~2 cycles) for training S-G double differentiation. Consequently, at `0.01` and `0.03` noise, `pcamd_v2_pos_only` achieved `0.20` and `0.40` exact support vs `pcamd_v1`'s `0.60` and `0.80` (and vs `pcamd_v2_full`'s `1.00` and `0.60` when $V_{\text{obs}}$ is provided). At `0.05` noise, `pcamd_v2_pos_only` outperformed `v1` (`0.60` vs `0.20`). Thus, `pcamd_v2` shows clear dominance primarily when velocities are also observed (`V_obs` provided, matching PySINDy's input vector), or at coarse $\Delta t$, or when scale invariance matters.

2. **Single-Trajectory 70/30 Split Shrinks Effective Sample Size at High Noise:**
   At `0.03` and `0.05` noise on `simple_pendulum` ($\theta_0 = 0.8\text{ rad}$), the 3rd-harmonic anharmonic signal distinguishing $-\frac{g}{l}\sin(\theta)$ from the effective-frequency linearization $-\omega_{\text{eff}}^2\theta$ has peak displacement amplitude $\approx \theta_0^3/192 \approx 0.0027\text{ rad}$, which lies well below `3–5%` white measurement noise ($\sigma \approx 0.017\text{–}0.028\text{ rad}$). Comparing `full_pcamd_v2` (`0.60` exact at `0.03, 0.05`) vs `no_validation_ranking` (`1.00` using all `6.0 s` without holdout) confirms that shrinking training length from `6.0 s` to `4.2 s` reduces SNR on subtle nonlinear terms when only one trajectory is provided. Providing an explicit separate validation trajectory (multiple ICs) would eliminate this sample-size penalty.

3. **Double Pendulum Out-of-Distribution (OOD) Failure and Complexity-Accuracy Trade-Off:**
   - **OOD Probe (`double_pendulum_ood_probe`):** When `pcamd_v2` trained on `(theta1=0.5, theta2=0.3)` (`|\theta_1-\theta_2| \le 0.45\text{ rad}`) was rolled out on the wide excursion `(theta1=0.65, theta2=-0.25)` (`\Delta\theta = 0.90\text{ rad}`), its explicit 12-term linear trig surrogate still diverged past 50 rad (`ood_bounded_within_50rad = False`), because explicit linear-in-parameters libraries cannot represent the rational denominator $(m_1 + m_2\sin^2(\theta_1-\theta_2))^{-1}$ globally across unseen configurations.
   - **In-Regime Pareto Trade-Off:** On in-regime unseen ICs, `stlsq_matched_default` attained lower unseen RMSE at `0.005–0.05` noise (`0.62–0.80` vs `pcamd_v2` `0.80–1.22`) by retaining dense 33–38 term approximations, whereas `pcamd_v2` preferred sparse 4–7 term models (`1.00` boundedness across all noise levels). Neither represents true analytical mechanics; implicit/Lagrangian formulations (SINDy-PI or Lagrangian Neural Networks) remain strictly required for exact rational multibody discovery.

4. **Observability Limit on Single-Orbit Systems Without Multi-IC Diversity:**
   Even with Normalized OMP, single-orbit conservation introduces exact linear subspace dependencies ($x \equiv c_1 x^3 + c_2 x\dot{x}^2$, $\cos\theta \approx \text{const}$ at small angles). If `poly_degree` or library size grows large relative to orbit excitation, sparsity selection remains sensitive to subtle SNR margins.

5. **Unit-Gating Dependency on Supplied Metadata (`coord_units`):**
   Zero-leakage dimensional checks depend on accurate setup unit tags (`"m"` vs `"rad"`). If a user mislabels an angular coordinate as `"m"`, `enable_unit_gating=True` will exclude `sin/cos` basis functions.

6. **Unimplemented Cases / Future Scope:**
   - **Explicitly time-dependent / forced ODEs** (e.g., $F_0\cos(\omega_d t)$): `build_candidate_library_v2` builds autonomous libraries $f(q, \dot{q})$; Check 5 marks `growing_or_forced` energy checks `not_applicable`, which properly avoids false rejection, but time-dependent forcing basis terms are not yet included in `pcamd_v2.py`.
   - **Implicit ODEs ($M(q)\ddot{q} = f(q,\dot{q})$):** Outside current explicit $\ddot{q} = \Theta W$ scope.

---

## 2. Explicit Scope of Claims (No Overclaiming)

Based strictly on the verified experiments in [pcamd_v2_results.json](file:///d:/Documents/DYNAMIQ/backend/benchmarks/pcamd_v2_results.json):
- **Supported:** Removing `system_id` leakage, fixing normalized thresholding, incorporating unit metadata + observation-conditional physics checks + OMP candidate generation + physical-time smoothing, and ranking on held-out validation splits measurably improves sparse support recovery, unit-scale invariance, coarse-`dt` accuracy, and multi-DoF unseen boundedness relative to PCAMD v1.0 and standard matched `STLSQ`/`SR3` baselines under equalized full-state libraries on autonomous 1-DoF benchmarks.
- **Not Claimed:** Universal superiority over all sparse identification algorithms, exact rational Euler-Lagrange recovery on multibody `double_pendulum`, global OOD generalization outside training state excitation manifolds, or superiority over `pcamd_v1` in position-only 1-DoF high-noise (`1–3%`) scenarios on short single trajectories.
