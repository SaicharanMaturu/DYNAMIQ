# Visual & Interactive Platform Testing Report

**Date:** 2026-12-15  
**Scope:** Full verification of DYNAMIQ Complete Interactive Computational Physics Laboratory (Backend API + Engines, TypeScript & Production Build, Automated Pytest Suite, Live Headless Browser Verification of Demonstrations A–D and all 13 routes).

---

## 1. Automated Backend & Integration Test Suite (`pytest`)
Command executed after final backend edits:
```powershell
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"
d:\Documents\DYNAMIQ\backend\.venv\Scripts\pytest.exe -v d:\Documents\DYNAMIQ\backend\tests
```
**Observed Outcome:** **`20 passed, 2 non-blocking warnings in 92.64s`** (`0 failed`, `0 skipped`).

| Suite | Tests | Verified Scope | Status |
| :--- | :--- | :--- | :--- |
| `test_physics_engines.py` | `test_01`–`test_06` | SymPy projectile/pendulum/spring/custom derivations, analytical solver comparison, ideal conservation & damped dissipation | PASSED (6/6) |
| `test_ai_and_vision.py` | `test_07`–`test_10` | PySINDy/PCAMD synthetic recovery, PyTorch+SciPy parameter estimation, noise robustness, unseen IC & projectile vision calibration (`g ≈ 9.81`) | PASSED (4/4) |
| `test_api_and_assistant.py` | `test_11`–`test_12` | FastAPI DB persistence, workflow, reports, Gemini server-side integration & verified deterministic fallback | PASSED (2/2) |
| `test_pcamd_v2.py` | 4 unit suites | Column normalization scale invariance & zero guards, zero `system_id` leakage, 5 independent physics checks, coarse `dt=0.05` & unseen IC | PASSED (4/4) |
| `test_interactive_platform.py` | `test_13`–`test_16` | 9-step visual SymPy derivations (incl. Euler 3D & custom), RK4 `k1..k4` step trace & 5-solver comparison, PCAMD 2.0 & benchmark API, synthetic Projectile/Pendulum (uncal→2-pt cal→PCAMD)/Spring-Mass/Double-Pendulum vision suite | PASSED (4/4) |

---

## 2. Frontend TypeScript & Next.js Production Build
Command executed after final frontend edit (`PlotlyChart.tsx`):
```powershell
cd d:\Documents\DYNAMIQ\frontend
npx tsc --noEmit
npm run build
```
**Observed Outcome:**
- `npx tsc --noEmit`: Exited with code `0` (zero TypeScript errors).
- `npm run build`: Exited with code `0`; compiled cleanly in `4.0s` and statically generated all `17/17` routes (`/`, `/assistant`, `/comparison`, `/deep-learning`, `/derivation`, `/discovery`, `/experiments`, `/history`, `/library`, `/numerical`, `/pcamd`, `/simulation`, `/validation`, `/vision`, `/_not-found`).

---

## 3. Live End-to-End Browser Verification (Demonstrations A–D)
Running against live FastAPI (`http://127.0.0.1:8000`) + Next.js (`http://127.0.0.1:3000`) via automated headless Chromium inspection:
- **HTTP & Network Health:** `HTTP 200` on all 13 laboratory routes, `0` failed API/network requests, `0` console/page errors.
- **Home Dashboard (`/`):** Settled to `ONLINE (7 engines)`, Mechanical Systems: `7`, Verified Fallback indicator, and all 13 workspace cards + 9 workflow links rendered.
- **Demonstration A (`/library`, `/simulation`, `/derivation`):**
  - Interactive Three.js pendulum rendered alongside parameter sliders and Learning Mode (`Potential Energy V` triggered `Highlight: potential` and updated equations).
  - `/simulation` switched integrators (`RK4` -> `Verlet`), updating `Max Rel E-Drift` (`1.12e-8` -> `2.33e-4`) and `RMSE vs DOP853` (`1.33e-7` -> `8.30e-4`).
  - `/derivation` navigated Steps `1 of 9` -> `9 of 9`, rendering KaTeX Before/Operation/Result expressions and synchronized 3D animation focus (`ode`).
- **Demonstration B (`/numerical`):**
  - Rendered $z_1=\theta, z_2=\omega$ transformation, `k1`–`k4` RK4 cards, interactive **Advance 1 Step** (`Step 1 / 25` -> `Step 2 / 25`, weighted slope `-0.82886`, DOP853 error `3.10e-5`), local slope fan chart, and 5-solver benchmark table (`RK4`, `Velocity Verlet`, `RK45`, `DOP853`, `Radau IIA`).
- **Demonstration C (`/discovery`, `/pcamd`):**
  - `/discovery` rendered fair comparison cards (`PySINDy STLSQ`: 12 terms, Unseen IC RMSE `1.67e-2`; `PySINDy SR3`: 13 terms, `2.87e-2`; `PCAMD 2.0`: 1 term `sin(theta) (-9.819)`, `2.96e-3`), Feature Matrix $\Theta(X)$ inspection table, and Unseen IC overlay chart.
  - `/pcamd` displayed normalized coefficients (`sin(theta)` `SELECTED`, normalized weight `0.9939`), zero-leakage inferred priors (`dissipation=near_conservative`, `restoring_corr=-0.998`), 5/5 `PASS` checks, and archived 5-seed benchmark charts.
- **Demonstration D (`/vision`):**
  - Initial pendulum load enforced `UNCALIBRATED (PIXEL UNITS ONLY)` badge and rendered Frame 0 PNG image with `simple pendulum` classification (`87%`).
  - Switching to **Projectile Sample** displayed `projectile` (`95%`), `CALIBRATED (60.0 px/m)`, `gravity_g_m_s2: 9.8159 ± 0.0103`, `parabolic_r2: 1.0000`.
  - Clicking **Discover Equations (PCAMD 2.0 + SINDy), Estimate & Validate** persisted dataset `ds_a0950aff62b4`, reported Validation `PASS`, discovered `vy_dot = -9.8367 * 1 + 0.0046 * vy^2` (Rollout RMSE `0.0577`, Consistency `1.0`), and generated the Markdown report.
- **Other Labs & Visual Regressions Fixed:**
  - `/deep-learning`, `/validation`, `/comparison`, `/experiments` (`#exp_e06273cafd65` saved cleanly), `/assistant`, and `/history` all rendered live backend outputs.
  - **UI Issue Caught & Fixed During Visual Audit:** Horizontal Plotly legends initially collided slightly with `Time (s)` x-axis titles on `/library`; `PlotlyChart.tsx` was updated to place legends above the chart area (`y = 1.02`, `yanchor = "bottom"`), rebuilt, and visually verified overlap-free in Chromium (`step_36_shot_1.png`), while inline KaTeX formulas in saved reports were visually verified pixel-intact (`final_step_46.png`).
