# DYNAMIQ REST API Documentation

Base URL: `http://localhost:8000` (interactive OpenAPI docs available at `/docs`).

---

## Health & Mechanics Library

- `GET /api/health` — Returns backend status, version, loaded engines, and boolean `gemini_configured` (never exposes secrets).
- `GET /api/library/domains` — Lists all 11 classical mechanics domains.
- `GET /api/library/systems` — Lists all 7 mechanical systems with parameter ranges, generalized coordinates, and assumptions.
- `GET /api/library/systems/{system_id}` — Returns system specification plus SymPy derivation preview.

## Mathematical Derivation Engine

- `POST /api/derivation/derive`
  - Body: `{ "system_id": "simple_pendulum", "parameters": {"m": 1.0, "l": 1.0, "g": 9.81, "b": 0.0} }`
  - Returns: Kinetic energy, potential energy, Lagrangian, Hamiltonian, conjugate momenta, governing ODEs, equilibrium linearization, and ordered derivation steps with LaTeX.
- `POST /api/derivation/custom`
  - Body: `{ "coordinates": ["r", "theta"], "kinetic_energy": "...", "potential_energy": "...", "generalized_forces": {...} }`
- `POST /api/derivation/calculus`
  - Body: `{ "expression": "sin(omega*t)", "operation": "differentiate", "variable": "t" }`

## Physics Simulation & Validation Engines

- `POST /api/simulation/run`
  - Body: `{ "system_id": "spring_mass", "parameters": {...}, "initial_conditions": {...}, "t_end": 6.0, "dt": 0.01, "integrator": "rk4" }`
  - Integrators: `rk4`, `verlet`, `rk45`, `dop853`, `radau`.
- `POST /api/validation/validate`
  - Body: Either `{ "simulation_result": {...} }` or `{ "system_id": "...", "parameters": {...}, "integrator": "rk4" }`.
  - Returns: Energy conservation / work-energy balance, linear & angular momentum checks, dimensional consistency, ODE residuals, and integration accuracy.

## AI Equation Discovery & Deep Learning

- `POST /api/discovery/sindy` — Sparse identification via PySINDy (`library_type`: `polynomial`, `fourier`, `trig_poly`; `optimizer_type`: `stlsq`, `sr3`; optional `dataset_id`).
- `POST /api/discovery/parameters` — Parameter estimation via SciPy nonlinear least squares + PyTorch differentiable RK4 shooting.
- `POST /api/discovery/pcamd` — Runs experimental PCAMD 7-stage discovery pipeline and compares against baseline SINDy on unseen initial conditions.
- `POST /api/deep-learning/lnn/train` — Trains PyTorch Lagrangian Neural Network (`epochs`, `hidden_dim`, `w_data`, `w_physics`, `w_conservation`) and evaluates unseen IC rollout + Hamiltonian conservation.

## Computer Vision & Datasets

- `POST /api/vision/upload` — Multipart form (`file`, `tracker_method`, `pixels_per_meter`, `origin_mode`, `motion_model`, `use_kalman`).
- `POST /api/vision/sample` — Generates and tracks a physics-backed calibration MP4 (`projectile`, `pendulum`, `spring_mass`).
- `POST /api/datasets`, `GET /api/datasets`, `GET /api/datasets/{dataset_id}`, `DELETE /api/datasets/{dataset_id}`.

## Scientific Assistant & Experiments

- `POST /api/assistant/chat` — Sends question + optional `system_id` / `experiment_id` context to Gemini API (or verified grounded fallback) and stores conversation turns.
- `GET /api/assistant/history/{session_id}` — Retrieves saved conversation turns.
- `POST /api/experiments/run-workflow` — Executes full autonomous pipeline (`Derive -> Simulate -> Discover -> Validate -> Summarize`) and persists to SQLite.
- `GET /api/experiments`, `POST /api/experiments`, `GET /api/experiments/{experiment_id}`, `DELETE /api/experiments/{experiment_id}`.
- `GET /api/experiments/{experiment_id}/report` — Generates downloadable Markdown experiment report.
- `GET /api/runs` — Lists saved AI/ML/DL model runs.
