# DYNAMIQ Numerical Methods Guide

## 1. Purpose of the Numerical Methods Laboratory (`/numerical`)
The Numerical Methods Lab (`frontend/src/app/numerical/page.tsx`) exposes the internal mathematics behind DYNAMIQ's ODE solvers (`backend/app/engines/simulation.py`) rather than treating numerical integration as a black box.

## 2. Second-Order Mechanics to First-Order State Reduction
Mechanical Euler-Lagrange systems are second-order ODEs of the form $\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} = \mathbf{F}(t, \mathbf{q}, \dot{\mathbf{q}})$. Explicit and adaptive numerical solvers integrate first-order systems $\dot{\mathbf{z}} = \mathbf{f}(t, \mathbf{z})$.
- `POST /api/numerical/rk4-trace` (`compute_rk4_step_trace`) dynamically generates the coordinate-to-$z$ state table (`z_mapping`), for example on a damped spring-mass oscillator ($m\ddot{x} + c\dot{x} + kx = 0$):
  - $z_1 = x$ (position), $\dot{z}_1 = z_2$
  - $z_2 = \dot{x}$ (velocity), $\dot{z}_2 = -\frac{c}{m}z_2 - \frac{k}{m}z_1$

## 3. Single-Step Classical 4th-Order Runge-Kutta (RK4) Stage Inspector
For any selected system and time step $h = \Delta t$, `compute_rk4_step_trace` computes exact stage vectors over up to 120 steps:
1. $k_1 = f(t_n, y_n)$ — initial slope at start of step
2. $k_2 = f(t_n + h/2,\, y_n + \frac{h}{2}k_1)$ — midpoint predictor slope #1
3. $k_3 = f(t_n + h/2,\, y_n + \frac{h}{2}k_2)$ — midpoint predictor slope #2
4. $k_4 = f(t_n + h,\, y_n + h k_3)$ — endpoint predictor slope
5. Final update: $y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)$

Users can click **Advance 1 Step**, **Step Back**, and **Reset** while viewing a live Plotly slope-fan chart comparing $k_1$–$k_4$, the weighted RK4 update $y_{n+1}$, and a high-precision 8th-order **DOP853** reference ($\text{rtol}=10^{-11}$, $\text{atol}=10^{-13}$) with measured step-level $L_2$ error.

## 4. Multi-Solver Benchmark & Suitability (`POST /api/numerical/compare`)
Using identical parameters, initial conditions, and time step/horizon, `compare_numerical_solvers` runs all 5 implemented integrators:
| Solver | Classification | Key Physical Strength / Limitation |
| :--- | :--- | :--- |
| **RK4** | 4th-order explicit fixed step | Accurate non-stiff fixed-step baseline; exhibits gradual secular energy drift over very long conservative runs. |
| **Velocity Verlet** | 2nd-order symplectic | Preserves discrete phase-space volume and keeps Hamiltonian energy oscillation bounded over long conservative runs. |
| **RK45** | Adaptive Dormand-Prince 5(4) | Automatic step control adapts to sharp curvature changes in smooth non-stiff trajectories. |
| **DOP853** | 8th-order adaptive explicit | High-precision benchmark suitable for smooth nonlinear and chaotic multibody dynamics (e.g. double pendulum). |
| **Radau IIA** | 5th-order L-stable implicit | Implicit Newton method resilient on stiff heavily damped mechanical equations where explicit methods hit stability bounds. |

Each solver reports measured `rmse_vs_dop853`, `max_error_vs_dop853`, `max_rel_energy_drift`, `analytical_rmse` (when closed form exists), execution `elapsed_ms`, and stability status.
