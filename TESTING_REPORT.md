# DYNAMIQ Testing and Scientific Validation Report

**Verification Environment**
- **OS:** Windows 11 (AMD64)
- **Python Environment:** Python 3.12.5 (`backend/.venv`) with SymPy 1.14.0, NumPy 2.5.5, SciPy 1.18.1, PySINDy 2.1.0, PyTorch 2.15.0+cpu, OpenCV 5.1.0.95, FastAPI 0.168.1, google-genai 3.9.0, pytest 9.2.0
- **Frontend Toolchain:** Node.js v22.15.0, Next.js 15.5.29, React 19.0.0, TypeScript 5.7.3, Three.js 0.172.0, Plotly.js, KaTeX

---

## 1. Automated Backend Verification Suite (`pytest`)

Executed command:
```powershell
d:\Documents\DYNAMIQ\backend\.venv\Scripts\pytest.exe -v d:\Documents\DYNAMIQ\backend\tests
```
Result: **`12 passed, 1 warning in 72.10s`** (all 12 required unit and integration test modules passed after final code edits).

| # | Test Case | Status | Scope Verified |
| :---: | :--- | :---: | :--- |
| 1 | `test_01_verify_projectile_motion_equations` | PASSED | SymPy Lagrangian derivation for 2D projectile with/without linear drag (`c_drag`). |
| 2 | `test_02_verify_pendulum_equations` | PASSED | SymPy kinetic/potential energy and Euler-Lagrange ODEs for simple pendulum and coupled 2-DoF double pendulum. |
| 3 | `test_03_verify_spring_mass_and_custom_equations` | PASSED | SymPy harmonic oscillator, damped/forced oscillator, custom Lagrangian solver, and symbolic calculus. |
| 4 | `test_04_compare_numerical_with_analytical_solutions` | PASSED | Numerical accuracy vs exact closed-form analytical solutions across projectile, spring-mass, damped/forced oscillator, fixed-axis rotor, and small-angle pendulum. |
| 5 | `test_05_energy_conservation_in_ideal_conservative_systems` | PASSED | Mechanical energy conservation across spring-mass (`verlet`), simple pendulum, double pendulum, ideal projectile, and 3D torque-free Euler rigid body (`dop853`). |
| 6 | `test_06_energy_dissipation_in_damped_systems` | PASSED | Monotonic energy dissipation and Work-Energy Theorem residual check (`Delta E = W_nc`) on damped spring-mass; validation flags conservation as N/A. |
| 7 | `test_07_equation_discovery_synthetic_equations` | PASSED | PySINDy (`spring_mass`) and PCAMD (`simple_pendulum`) recover sparse governing equations from synthetic trajectories. |
| 8 | `test_08_parameter_estimation_ground_truth` | PASSED | SciPy nonlinear least squares + PyTorch differentiable RK4 shooting recover `k` and `c` on noisy damped oscillator observations (`1%` noise). |
| 9 | `test_09_robustness_under_noise_levels` | PASSED | Evaluated PCAMD and parameter estimation across `0%`, `1%`, and `3%` observation noise. |
| 10 | `test_10_generalization_on_unseen_initial_conditions_and_vision` | PASSED | Unseen-IC generalization for LNN and PCAMD, plus OpenCV projectile MP4 generation and HSV contour tracking. |
| 11 | `test_11_api_end_to_end_and_persistence` | PASSED | FastAPI `TestClient` end-to-end communication across library, derivation, simulation, validation, vision, datasets, workflow, and SQLite persistence. |
| 12 | `test_12_gemini_integration_and_fallback` | PASSED | Deterministic fallback without API key, mocked `genai.Client` response, 429 rate-limit fallback, API key non-exposure, and SQLite chat history. |

---

## 2. Numerical Accuracy & Conservation Benchmarks

Measured directly via `app.engines.simulation.run_simulation` and `app.engines.validation.validate_simulation`:

| System (`Integrator`) | Max Rel Energy Drift | Analytical Comparison Max Error | Analytical RMSE | Validation Status |
| :--- | :---: | :---: | :---: | :---: |
| `projectile` (`rk4`, drag=0) | `2.416e-15` | `y`: `1.172e-13`, `x`: `1.918e-13` | `y`: `5.647e-14`, `x`: `9.628e-14` | `PASS` |
| `spring_mass` (`rk4`) | `1.067e-09` | `x`: `3.147e-08` | `x`: `1.338e-08` | `PASS` |
| `spring_mass` (`verlet`) | `1.000e-04` | `x`: `3.931e-04` | `x`: `1.674e-04` | `PASS` |
| `damped_spring_mass` (`dop853`, forced) | `0.9998` *(Work-Energy verified)* | `x`: `2.148e-10` | `x`: `3.830e-11` | `PASS` |
| `simple_pendulum` (`dop853`, $\theta_0=0.05$ rad) | `4.552e-10` | $\theta$ vs linear ref: `8.607e-05` | $\theta$ vs linear ref: `3.989e-05` | `PASS` |
| `double_pendulum` (`dop853`) | `1.859e-10` | N/A (non-integrable) | N/A (validated via DOP853) | `PASS` |
| `rotating_rigid_body` (`rk4`, driven+damped) | `0.3799` *(Torque-Impulse verified)* | $\omega$: `3.642e-14` | $\omega$: `2.835e-14` | `PASS` |
| `euler_rigid_body` (`dop853`, torque-free) | `2.949e-10` | N/A (Jacobi elliptic) | N/A (invariant-checked) | `PASS` |

---

## 3. Equation Discovery Noise-Robustness & Generalization Metrics

Measured on unseen perturbed initial conditions (`t_end = 6.0 s`, `dt = 0.01 s`):

| System | Noise Std | PySINDy Deriv $R^2$ | PySINDy Unseen IC RMSE | PCAMD Unseen IC RMSE | PCAMD Top Equation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `spring_mass` | `0.00` | `0.999999998` | `0.00700` | `2.417e-05` | `ax = -15.9999 * x` |
| `spring_mass` | `0.01` | `0.999988` | `0.69492` | `0.00550` | `ax = -16.0184 * x` |
| `spring_mass` | `0.03` | `0.999872` | `0.38304` | `0.01757` | `ax = -16.0589 * x` |
| `simple_pendulum` | `0.00` | `0.999999998` | `0.00193` | `2.831e-06` | `alpha = -9.8100 * sin(theta)` |
| `simple_pendulum` | `0.01` | `0.999989` | `0.05057` | `0.00798` | `alpha = -9.8351 * sin(theta)` |
| `simple_pendulum` | `0.03` | `0.999727` | `0.12824` | `0.01867` | `alpha = -9.8689 * sin(theta)` |

---

## 4. Parameter Estimation Benchmarks (`1%` Gaussian Observation Noise)

| System | Parameter | Ground Truth | SciPy Estimate | PyTorch RK4 Estimate | SciPy Rel Error (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `damped_spring_mass` | `k` | `16.0` | `15.9997` | `16.0139` | `0.0021%` |
| `damped_spring_mass` | `c` | `0.8` | `0.8008` | `0.8077` | `0.0972%` |
| `simple_pendulum` | `l` | `1.2` | `1.2001` | `1.2049` | `0.0075%` |
| `simple_pendulum` | `b` | `0.15` | `0.1505` | `0.1328` | `0.3629%` |

---

## 5. Lagrangian Neural Network (LNN) Unseen Trajectory Generalization

Trained for `180` epochs (`n_trajectories = 5`, `hidden_dim = 64`, `w_data = 1.0`, `w_physics = 0.05`, `w_conservation = 0.02`) using Cholesky-SPD mass parameterization and evaluated on unseen initial conditions via fixed-step RK4:

| System | Final Data Loss | Final EL Residual Loss | Unseen IC Coordinate RMSE | Learned Hamiltonian Rel Drift |
| :--- | :---: | :---: | :---: | :---: |
| `spring_mass` | `0.08351` | `0.08348` | `0.04381` | `2.694e-05` |
| `simple_pendulum` | `0.02340` | `0.02341` | `0.04957` | `8.734e-06` |
| `double_pendulum` | `1.10258` | `3.12045` | `0.09968` | `5.253e-06` |

---

## 6. Computer Vision Motion Analysis Benchmark

Calibrated synthetic MP4 (`projectile`, `640x480`, `30 fps`, `60 px/m`, true `g = 9.81 m/s^2`, `vx0 = 3.20 m/s`, `vy0 = 6.20 m/s`) tracked with OpenCV HSV contour tracking:
- **Tracked Frames:** `43 / 76`
- **Recovered $g$:** `9.8159 m/s^2` (`0.06%` error under known scale calibration)
- **Recovered $(v_{x0}, v_{y0})$:** `(3.2004, 6.2056) m/s`
- **Parabolic Trajectory Fit $R^2$:** `0.99996`

---

## 7. Frontend Build & TypeScript Verification

Executed in `frontend/`:
- `npx tsc --noEmit` — Passed (`0` TypeScript errors).
- `npm run build` — Passed (`Next.js 15.5.29` compiled in `10.8s`; all `14/14` routes generated cleanly).
