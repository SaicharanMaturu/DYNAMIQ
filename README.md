<div align="center">

# DYNAMIQ

**Intelligent Computational Mechanics: A Unified Platform for Mathematical Derivation, Physics Simulation, and AI-Based Physical Law Discovery**

> *From Mathematical Formulation to Intelligent Physical Discovery.*

[![Live Web App](https://img.shields.io/badge/Live_App-dynamiq--eta.vercel.app-white?style=for-the-badge&logo=vercel&logoColor=black)](https://dynamiq-eta.vercel.app)
[![Live API](https://img.shields.io/badge/FastAPI_Cloud-dynamiq--api.vercel.app-000000?style=for-the-badge&logo=fastapi&logoColor=white)](https://dynamiq-api.vercel.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-000000?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Next.js 15](https://img.shields.io/badge/Next.js-15-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LNN-000000?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-000000?style=for-the-badge)](LICENSE)

<br />

**[Launch Live Web Lab (`https://dynamiq-eta.vercel.app`)](https://dynamiq-eta.vercel.app)** &nbsp;•&nbsp; **[API Docs (`https://dynamiq-api.vercel.app/docs`)](https://dynamiq-api.vercel.app/docs)**

<br />

<img src="docs/screenshots/obsidian-hero.png" alt="DYNAMIQ Obsidian Hero with Twin-Pendulum Chaos Divergence" width="100%" />

</div>

---

## Overview

**DYNAMIQ** connects classical analytical mechanics, high-accuracy numerical solvers, sparse AI equation discovery (**PySINDy** & **PCAMD 2.0**), **PyTorch Lagrangian Neural Networks**, **OpenCV Video-to-Physics tracking**, and an engine-grounded **Google Gemini Scientific Assistant** inside one interactive Obsidian (`#000000`) & Daylight (`#ffffff`) computational physics workspace.

Instead of mocking mathematical outputs or decoupling scripts from UI, every formula derivation, 3D trajectory, ODE discovery, video calibration, and validation audit runs on verified Python scientific engines exposed over REST APIs.

---

## Key Capabilities & 13 Interactive Laboratories

| Category | Lab Route | Core Functionality |
| :--- | :--- | :--- |
| **Workspace** | `/` | Interactive Twin-Pendulum RK4 Chaos Showcase ($\Delta\theta_0 = 0.004\text{ rad}$), live telemetry, formula bay & global `Ctrl+K` Command Palette |
| **Mechanics** | `/library` | 7 mechanical systems across 11 classical domains + interactive Concept Mode highlighting physical quantities in 3D |
| **Derivations** | `/derivation` | Dynamic **SymPy** derivation of kinetic energy $T$, potential $V$, $L=T-V$, Euler-Lagrange steps, Newtonians & custom Lagrangians |
| **Simulation** | `/simulation` | Interactive **Three.js** WebGL playback synchronized with phase portraits, energetics, angular momentum & chaos initial conditions |
| **Numerical** | `/numerical` | Second-order $\to$ first-order $\mathbf{z}$-reduction, single-step **RK4 ($k_1$–$k_4$)** stage inspector, and 5-solver benchmark (`RK4`, `Verlet`, `RK45`, `DOP853`, `Radau`) |
| **AI Discovery** | `/discovery` | Candidate library $\Theta(X)$ inspection + matched comparison across **PySINDy STLSQ**, **SR3**, and **PCAMD 2.0** |
| **Research** | `/pcamd` | 10-stage **PCAMD 2.0** pipeline visualizer, column normalization, independent physics constraints & archived 5-seed benchmarks |
| **Deep Learning** | `/deep-learning` | Genuine **PyTorch Lagrangian Neural Network** learning $L_\theta(q,\dot{q})$ via higher-order Hessian autograd & Hamiltonian conservation loss |
| **Computer Vision** | `/vision` | Upload MP4/AVI/MOV videos $\to$ HSV/MOG2/Lucas-Kanade/dual-bob tracking $\to$ 2-point metric calibration $\to$ kinematics & direct PCAMD 2.0 discovery |
| **Validation** | `/validation` | Regime-aware audit of Energy conservation, Work-Energy balance, Momentum, Dimensional consistency & ODE residuals |
| **Compare & Run** | `/comparison`, `/experiments` | Side-by-side multi-model trajectory overlays + full 12-stage automated workflow from System ID or Video Dataset |
| **Assistant & Archive** | `/assistant`, `/history` | Server-side Gemini explanations strictly separated from verified backend metrics + SQLite history & Markdown report export |

<br />

<div align="center">
<img src="docs/screenshots/vision-equations.png" alt="DYNAMIQ Video-to-Physics Equation Discovery with Interactive Slide and Wrap" width="76%" />
<br />
<sub><i>Video-to-Physics PCAMD 2.0 &amp; PySINDy ODE discovery directly from tracked motion with Validation PASS and scrollable/wrappable KaTeX equations.</i></sub>
</div>

---

## System Architecture

```mermaid
flowchart LR
    UI["Next.js 15 + Three.js + Plotly + KaTeX"] <-->|"REST API"| API["FastAPI Backend"]
    API --> Sym["SymPy Derivation Engine"]
    API --> Sim["NumPy / SciPy Solvers"]
    API --> ML["PySINDy & PCAMD 2.0"]
    API --> LNN["PyTorch Lagrangian NN"]
    API --> CV["OpenCV Video-to-Physics"]
    API --> Val["Physics Validation Engine"]
    API --> LLM["Gemini Scientific Assistant"]
    API <--> DB[("SQLite + Datasets + Cache")]
```

---

## PCAMD 2.0 Scientific Audit Highlights

DYNAMIQ includes an honest, benchmarked research implementation of **Physics-Constrained Adaptive Mechanics Discovery (PCAMD 2.0)**:

1. **Normalized Sparse Thresholding:** Applies STLSQ thresholding in unit-norm column space ($|\tilde{w}_j| \ge \lambda$) before unbiased OLS unscaling back to physical units.
2. **Leak-Free Physical Constraints:** Evaluates candidate equations via equilibrium checks, boundedness, restoring-force sign, and conservative vs dissipative checks without accessing hidden `system_id` ground truth.
3. **Causal Validation Selection:** Ranks OMP + STLSQ candidate models using a validation rollout horizon rather than in-sample derivative MSE or test-set leakage.

See [`PCAMD_V2_BENCHMARK_RESULTS.md`](PCAMD_V2_BENCHMARK_RESULTS.md), [`PCAMD_V2_ABLATION_STUDY.md`](PCAMD_V2_ABLATION_STUDY.md), and [`PCAMD_V2_LIMITATIONS.md`](PCAMD_V2_LIMITATIONS.md) for raw 5-seed benchmarks and documented failure modes.

---

## Local Quick Start

### Prerequisites
- Python **3.11 / 3.12**
- Node.js **20+**

### 1. Start the Backend (FastAPI + Scientific Python)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: configure Google Gemini API key (server-side only, never exposed to browser)
Copy-Item .env.example .env

# Run API server on http://localhost:8000
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Frontend (Next.js)

```powershell
cd frontend
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Open **`http://localhost:3000`** in your browser. (Or use [`start_dynamiq.ps1`](start_dynamiq.ps1) on Windows.)

### 3. Included Demo & Stress Videos

Test the Computer Vision Lab immediately using included synthetic ground-truth & edge-case videos inside [`demo_videos/`](demo_videos):
- `simple_pendulum_1.2m.mp4`, `projectile_motion.mp4`, `damped_spring_mass.mp4`, `double_pendulum_dual_bob.mp4`
- [`demo_videos/edge_cases/`](demo_videos/edge_cases): occlusion, high sensor noise, unknown Lissajous motion, and sustained total occlusion tests.

### 4. Run Automated Verification

```powershell
cd backend
pytest -v tests/
```

```powershell
cd frontend
npx tsc --noEmit && npm run build
```

---

## Deploying as a Public Live Website

DYNAMIQ splits cleanly into a **Next.js Frontend** + **Dockerized Scientific Python Backend**:

### 1. Deploy Backend (`backend/Dockerfile.vercel` or `backend/Dockerfile`)
Because SymPy, SciPy, PyTorch, PySINDy, and OpenCV require native Linux libraries:
- **Option A — Vercel Container Project (`backend/Dockerfile.vercel` + `backend/.vercelignore`):**
  - Import the repo with **Root Directory** set to `backend` (auto-detected as `Container`). Set `CORS_ORIGINS=*` (or your frontend domain) and optional `GEMINI_API_KEY`.
- **Option B — Persistent Container Host (Hugging Face Spaces Docker, Railway, or [`render.yaml`](render.yaml)):**
  - Recommended when handling video uploads `> 4.5 MB` or persistent SQLite disk storage across sessions.

### 2. Deploy Frontend on Vercel (Free)
1. Import the GitHub repo in **Vercel** and set **Root Directory** to `frontend`.
2. Add Environment Variable:
   ```text
   NEXT_PUBLIC_API_URL=https://your-backend-url
   ```
3. Click **Deploy** — Vercel serves your public Next.js 15 app with global CDN and connects straight to your FastAPI scientific backend.

---

## Repository Documentation Index

- **Architecture & APIs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) • [`API_DOCUMENTATION.md`](API_DOCUMENTATION.md)
- **Guides:** [`VISUAL_EXPERIENCE_GUIDE.md`](VISUAL_EXPERIENCE_GUIDE.md) • [`MATHEMATICAL_DERIVATION_GUIDE.md`](MATHEMATICAL_DERIVATION_GUIDE.md) • [`NUMERICAL_METHODS_GUIDE.md`](NUMERICAL_METHODS_GUIDE.md) • [`VIDEO_TO_PHYSICS_ARCHITECTURE.md`](VIDEO_TO_PHYSICS_ARCHITECTURE.md) • [`PCAMD_VISUALIZATION_GUIDE.md`](PCAMD_VISUALIZATION_GUIDE.md) • [`INTERACTIVE_DEMONSTRATIONS.md`](INTERACTIVE_DEMONSTRATIONS.md)
- **Research & PCAMD 2.0:** [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md) • [`RESEARCH_AUDIT.md`](RESEARCH_AUDIT.md) • [`PCAMD_V2_MATHEMATICAL_FORMULATION.md`](PCAMD_V2_MATHEMATICAL_FORMULATION.md) • [`PCAMD_V2_IMPLEMENTATION.md`](PCAMD_V2_IMPLEMENTATION.md) • [`PCAMD_V2_BENCHMARK_RESULTS.md`](PCAMD_V2_BENCHMARK_RESULTS.md) • [`PCAMD_V2_ABLATION_STUDY.md`](PCAMD_V2_ABLATION_STUDY.md) • [`PCAMD_V2_LIMITATIONS.md`](PCAMD_V2_LIMITATIONS.md)
- **Testing & Validation Reports:** [`TESTING_REPORT.md`](TESTING_REPORT.md) • [`VIDEO_ANALYSIS_VALIDATION.md`](VIDEO_ANALYSIS_VALIDATION.md) • [`VISUAL_TESTING_REPORT.md`](VISUAL_TESTING_REPORT.md)

---

<div align="center">
Built with SymPy, NumPy, SciPy, PyTorch, PySINDy, OpenCV, FastAPI, Next.js &amp; Three.js • <a href="LICENSE">MIT License</a>
</div>
