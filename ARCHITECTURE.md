# DYNAMIQ System Architecture

## 1. High-Level Modular Architecture

DYNAMIQ separates computational physics engines, persistence, API orchestration, and interactive 3D/scientific visualization into clean decoupled layers:

```text
+-----------------------------------------------------------------------------+
|                    Frontend (Next.js 15 / React 19 / TypeScript)            |
|  11 Pages: Dashboard | Library | Derivation | Simulation | Validation | ... |
|  Visualization: Three.js (3D) | Plotly.js (Charts) | KaTeX (Equations)      |
+--------------------------------------+--------------------------------------+
                                       | REST JSON / Multipart Video (HTTP)
+--------------------------------------v--------------------------------------+
|                      FastAPI Application (backend/app/main.py)              |
|                 CORS Middleware | Lifespan DB Init | Routes                 |
+---+---------------+----------------+----------------+----------------+------+
    |               |                |                |                |
    v               v                v                v                v
+---------+   +-----------+   +-------------+   +-----------+   +------------+
| SymPy   |   | NumPy /   |   | PySINDy /   |   | PyTorch   |   | OpenCV     |
| Deriv.  |   | SciPy Sim |   | PCAMD       |   | LNN       |   | Vision     |
| Engine  |   | & Valid.  |   | Discovery   |   | Engine    |   | Engine     |
+---------+   +-----------+   +-------------+   +-----------+   +------------+
    |               |                |                |                |
    +---------------+----------------+----------------+----------------+
                                     |
                                     v
                +----------------------------------------+
                | Google Gemini API (Server-Side)        |
                | + Verified-Engine Grounded Fallback    |
                +----------------------------------------+
                                     |
                                     v
                +----------------------------------------+
                | SQLite Database (SQLAlchemy 2.x)       |
                | experiments | datasets | model_runs |  |
                | chat_messages                          |
                +----------------------------------------+
```

---

## 2. Backend Module Layout (`backend/app/`)

- `core/config.py`: Pydantic-settings configuration (`DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `CORS_ORIGINS`). API keys remain strictly server-side.
- `core/database.py`: SQLAlchemy ORM tables (`ExperimentRecord`, `DatasetRecord`, `ModelRunRecord`, `ChatMessageRecord`) stored in `backend/data/dynamiq.db`.
- `engines/systems.py`: Single authoritative specification of 11 classical mechanics domains and 7 mechanical systems (`projectile`, `spring_mass`, `damped_spring_mass`, `simple_pendulum`, `double_pendulum`, `rotating_rigid_body`, `euler_rigid_body`).
- `engines/derivation.py`: Dynamic SymPy symbolic derivations (never hardcoded final answers), custom user Lagrangians, and symbolic calculus operations.
- `engines/simulation.py`: Custom RK4, symplectic Velocity Verlet, and SciPy `RK45` / `DOP853` / `Radau` integrators, exact energetics/momenta evaluation, analytical comparison, and step-halving stability checks.
- `engines/validation.py`: Independent validation of energy conservation / work-energy theorem, linear/angular momentum conservation, dimensional consistency, ODE residuals, and AI rollout errors.
- `engines/discovery.py`: PySINDy sparse regression, SciPy + PyTorch parameter estimation with spectral warm-starts, and experimental PCAMD candidate ranking.
- `engines/deep_learning.py`: PyTorch Lagrangian Neural Network (`torch.func.vmap(grad + hessian)`) with SPD kinetic regularization and physics-informed loss decomposition.
- `engines/vision.py`: OpenCV video motion analysis (`color_hsv`, `motion_mog2`, `optical_flow`, optional Kalman smoothing) plus physics-backed MP4 calibration video generator.
- `engines/assistant.py`: Server-side Google Gemini integration (`google-genai`) with context compaction, rate-limit retry, and deterministic fallback.
- `api/routes.py`: FastAPI REST endpoints bridging all engines and SQLite storage.

---

## 3. Frontend Module Layout (`frontend/src/`)

- `lib/api.ts`: Typed HTTP client and mechanical system TypeScript interfaces.
- `components/AppShell.tsx`: Persistent navigation across all 11 platform pages + live backend/Gemini health indicators.
- `components/MathBlock.tsx`: KaTeX equation renderer.
- `components/PlotlyChart.tsx`: Responsive dark-themed Plotly wrapper (`plotly.js-dist-min`).
- `components/PhysicsScene3D.tsx`: Three.js interactive 3D viewport with `OrbitControls` and real-time geometric playback for all 7 mechanical systems.
- `app/*`: Dedicated pages for Dashboard (`/`), Mechanics Library (`/library`), Mathematical Derivation Lab (`/derivation`), Physics Simulation Lab (`/simulation`), Physics Validation Lab (`/validation`), AI Discovery Lab (`/discovery`), Deep Learning Lab (`/deep-learning`), Video Motion Analysis (`/vision`), Experiment Dashboard (`/experiments`), AI Scientific Assistant (`/assistant`), and History & Reports (`/history`).
