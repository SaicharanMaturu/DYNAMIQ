# DYNAMIQ Interactive Demonstrations Guide

Follow these four reproducible walkthroughs in the running application (`http://localhost:3000` with FastAPI backend on `http://localhost:8000`) to demonstrate every scientific engine end-to-end.

## Demonstration A — Mathematical Physics (`/library`, `/simulation`, `/derivation`)
1. Open **`/library`** (`Mechanics Library`) and select **Simple Pendulum (1 DoF)**.
2. Adjust **Rod Length (`l`)** and **Gravity (`g`)** sliders and click **Apply & Solve** to regenerate SymPy equations and ODE trajectories.
3. Click **Potential Energy V** in **Interactive Scientific Learning Mode**; observe the 3D bob illumination (`Highlight: potential`), displayed formula $V = mgl(1-\cos\theta)$, and updated energy curves.
4. Open **`/simulation`** to switch integrators (`RK4` vs `Verlet`), compare phase-space orbits, or switch to **Double Pendulum** with the perturbed initial condition overlay enabled.
5. Open **`/derivation`** (`Math Derivation Lab`) with **Simple Pendulum** selected. Step through Steps `1 of 9` → `9 of 9` (`Define Generalized Coordinates` → `Kinematics` → `Kinetic Energy T` → `Potential Energy V` → `Lagrangian L = T - V` → `Euler-Lagrange` → `Symbolic Derivatives` → `Simplification` → $\ddot{\theta} = -\frac{b\dot{\theta}}{l^2 m} - \frac{g\sin\theta}{l}$), watching the 3D animation focus track each derivation stage.

## Demonstration B — Numerical Computation (`/numerical`)
1. Open **`/numerical`** (`Numerical Methods Lab`) for **Simple Pendulum** or **Damped Spring-Mass**.
2. Inspect Section 1 (**First-Order State-Space Conversion**: $z_1 = q$, $z_2 = \dot{q}$).
3. Adjust time step slider $h = \Delta t$ (e.g. `0.080 s`) and click **Compute Trace & Compare**.
4. In **Single-Step RK4 Inspector**, inspect $k_1, k_2, k_3, k_4$, click **Advance 1 Step** to step forward ($t_n \to t_n + h$), and inspect the slope-fan Plotly plot vs DOP853 reference.
5. Scroll to Section 3 (**Multi-Solver Comparison**) to compare RMSE, maximum relative energy drift, CPU time, and suitability across **RK4**, **Velocity Verlet**, **RK45**, **DOP853**, and **Radau IIA**.

## Demonstration C — AI Physics Discovery (`/discovery`, `/pcamd`)
1. Open **`/discovery`** (`AI Equation Discovery Lab`), select **Simple Pendulum**, set noise level to `2.0%`–`3.0%`, and click **Run Controlled Comparison**.
2. Compare discovered terms, complexity, and **Unseen IC Rollout RMSE** across **PySINDy STLSQ**, **PySINDy SR3**, and **PCAMD 2.0** under identical noisy observations.
3. Inspect the **Candidate Feature Matrix $\Theta(X)$** badges (`sin(theta)` highlighted green; spurious polynomial terms muted/strikethrough) and sampled matrix values.
4. Open **`/pcamd`** to step through all 10 internal stages (`Noise MAD` → `Physical-Time Smoothing` → `Normalized STLSQ` → `OMP` → `5 Physical Checks` → `Validation Ranking`) and explore saved 5-seed v1 vs v2 benchmark charts.

## Demonstration D — Video-to-Physics Analysis (`/vision`)
1. Open **`/vision`** (`Video-to-Physics Lab`). Upload a physics experiment video (`.mp4`, `.avi`, `.mov`) OR select a built-in synthetic calibration fixture (**Pendulum Sample** / **Projectile Sample**).
2. Inspect video resolution, FPS, quality score, and **Automatic Motion Classification** confidence + evidence (confirming category if flagged ambiguous).
3. If uncalibrated, note that only pixel-space kinematics (`px`, `px/s`) or dimensionless angles are reported. Click **2-Point Calib Ruler**, enter a known length (e.g., `1.0 m`), and click two reference points on the frame canvas (plus optionally set an **ROI Box** or click **Manual Point Fix**).
4. Inspect Raw vs Smoothed **2D Trajectory**, **Position/Angle**, **Velocity**, and **Acceleration** plots alongside smoothing uncertainty.
5. Click **Discover Equations (PCAMD 2.0 + SINDy), Estimate & Validate** to save the tracked trajectory to SQLite, recover the governing differential equation via PCAMD 2.0, validate physical consistency, and download the **Kinematics CSV** or **Analysis Report (.md)**.
