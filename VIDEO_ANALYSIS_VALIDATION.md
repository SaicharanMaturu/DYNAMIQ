# Video Analysis Validation & DYNAMIQ 2.0 Benchmark Report

## 1. Validation Methodology & Separation Principle
Real external camera recordings were evaluated alongside deterministic synthetic benchmarks (`backend/benchmarks/vision_benchmark.py`, saved to `backend/benchmarks/vision_benchmark_results.json`). Following **DYNAMIQ Part 15**, synthetic studio renders and controlled stress perturbations are reported strictly as synthetic validation and must not be conflated with arbitrary unconstrained handheld real-world videos.

All numbers below come directly from executing:
```powershell
d:\Documents\DYNAMIQ\backend\.venv\Scripts\python.exe -u -m benchmarks.vision_benchmark
```

## 2. Clean Synthetic Scenario Benchmarks (7 Physics Archetypes)

| Scenario | Tracker | Classified As | Continuity | Extracted Parameters vs Ground Truth | Winning Competition Model (30% Holdout Val NRMSE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Projectile Motion** | `auto_motion` (zero-color) | `projectile` | `100.0%` | $g = 9.731 \pm 0.038\text{ m/s}^2$, $v_{x0} = 3.200$, $v_{y0} = 6.159$, $R^2 = 0.9995$ (true $9.81, 3.2, 6.2$) | `ideal_projectile_g981` (`0.0121`) |
| **Simple Pendulum** | `color_hsv` | `simple_pendulum` | `100.0%` | $l = 1.203 \pm 0.002\text{ m}$, $T = 2.293\text{ s}$, $g_{\text{implied}} = 9.655$ (true $1.2\text{ m}, 9.81$) | `simple_harmonic` (`0.0085`) |
| **Damped Spring-Mass** | `auto_motion` (zero-color) | `damped_oscillation` | `100.0%` | $k/m = 15.79\text{ s}^{-2}$, $c/m = 0.313\text{ s}^{-1}$ (true $16.0, 0.4$) | `damped_harmonic` (`0.1266`) |
| **Bouncing Ball (Silver Sphere)** | `auto_motion` (zero-color) | `collision_bouncing` | `100.0%` | $3$ impacts, mean restitution $e = 0.681$ (true $e = 0.78$) | `piecewise_inelastic_bounce` (`2.1925` vs divergent smooth poly) |
| **2-Disc Horizontal Collision** | `auto_motion` (2 objects) | `collision_bouncing` | `100.0%` | $2$ tracked objects, $1$ impact, mean restitution $e = 0.879$ (true $e = 0.85$) | `piecewise_inelastic_bounce` (`0.0459`) |
| **Double Pendulum (Dual-Bob)** | `dual_color` | `coupled_oscillation` | `100.0%` | $l_1 = 0.993\text{ m}$, $l_2 = 1.000\text{ m}$ (true $1.0, 1.0$) | `constant_velocity` (`0.2816` 1D fallback; coupled 2-DoF in PCAMD 2.0) |
| **Rotational Rotor** | `color_hsv` | `rotational_motion` | `100.0%` | $\bar{\omega} = -3.201\text{ rad/s}$, $r = 1.100\text{ m}$ (true $\pm 3.2, 1.1$) | `uniform_rotation` (`0.0021`) |

## 3. Multi-Seed Stress Perturbation Matrix (Seeds `[7, 21, 42]`)

| Perturbation Condition | Mean Continuity (%) | Total Occlusion Recoveries | Mean Rel. Error (%) | Honest Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| `projectile_gaussian_noise` ($\sigma = 18$ px intensity) | `100.0%` | `0` | Gravity $g$: **`12.07%`** | Morphological/NCC centroid variance propagates into quadratic vertical fit. |
| `projectile_low_15fps` (2x temporal downsampling) | `100.0%` | `0` | Gravity $g$: **`36.21%`** | Fewer samples (~19 frames) amplify Savitzky-Golay boundary smoothing shrinkage & $\propto 1/\Delta t^2$ quantization. |
| `pendulum_occlusion_gap` (frames `38–43` opaque bar) | `95.04%` | `3 / 3 seeds` | Period $T$: **`1.35%`** | Kalman coasting + widened NCC template window reliably re-acquires behind full occlusion. |
| `pendulum_camera_shake` ($\pm 5.5\text{ px}$ sinusoidal camera jitter) | `100.0%` | `0` | Period $T$: **`2.34%`** | Dynamic-masked RANSAC affine background stabilization cancels camera translation cleanly. |

## 4. Documented Limitations & Experimental Safeguards
- **Temporal Undersampling at Low FPS (`<= 15 fps`):** Smooth polynomial fitting and discrete differentiation suffer sharp accuracy loss on short fast arcs; higher frame rates (`>= 30 fps`) are flagged in the Missing Information Audit.
- **Discrete Restitution Discrepancy:** At `30 fps`, impact timing can fall between adjacent frames ($\pm 16.7\text{ ms}$ uncertainty), producing `~0.68` vs `0.78` on rapid downward/upward rebounds unless local linear slopes stay clear of contact frames.
- **Planar 2D Camera Projection & Massless Scaling:** Out-of-plane perspective shift and unknown object masses limit energy/momentum calculations to mass-normalized differential equations (`k/m`, `c/m`) and dimensionless restitution coefficients ($e$).
