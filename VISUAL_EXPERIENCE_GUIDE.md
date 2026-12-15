# DYNAMIQ Visual Experience Guide

## 1. Scientific Interface Philosophy
DYNAMIQ's interactive platform provides a dark-theme computational mechanics laboratory engineered for clarity over decoration:
- **Color Palette:** Deep navy/charcoal surfaces (`#070b14`–`#0b1120`) paired with cyan (`#22d3ee`) for generalized geometry & active states, emerald (`#10b981`) for verified equations & conservative invariants, violet (`#a78bfa`) for potential/LNN residuals & neural architectures, and amber (`#f59e0b`) for uncertainty caveats and noisy measurements.
- **Mathematical Typography:** Inline and display equations render dynamically via KaTeX (`MathBlock` and `MarkdownProse`) tied directly to SymPy symbolic engine expressions, PySINDy, and PCAMD 2.0 weights.
- **Zero Static Mockups:** Every Three.js mechanical scene, Plotly chart, derivation step, RK4 slope trace, discovery comparison card, LNN rollout, validation verdict, and OpenCV tracking plot binds live to FastAPI engine computation (`backend/app/api/routes.py`).

## 2. Unified 13-Workspace Architecture (`frontend/src/app/`)
| Workspace Route | Scientific Purpose | Core Interactive Elements |
| :--- | :--- | :--- |
| `/` (`Home Dashboard`) | Platform health & entry launchpad | Live 7-engine status, SQLite dataset/experiment counters, clickable 9-stage pipeline map |
| `/library` (`Mechanics Library`) | Explore 7 mechanical systems & 11 physics domains | Domain filters, parameter sliders, Play/Pause/Reset/Speed controls, Learning Mode highlights |
| `/derivation` (`Math Derivation Lab`) | Step-by-step SymPy derivation inspection | Previous -> Operation -> Result stepper, synchronized 3D focus, Custom Lagrangian & Calculus tabs |
| `/simulation` (`Physics Simulation Lab`) | High-precision ODE & 3D comparison overlays | Comparison toggles (chaos perturbed IC, undamped vs damped, vacuum vs drag), Phase/Energy/Analytical charts |
| `/numerical` (`Numerical Methods Lab`) | Explicit ODE state-space & solver workbench | 1st-order $z$-state mapping, single-step RK4 ($k_1\dots k_4$) slope viewer, 5-solver benchmark table |
| `/discovery` (`AI Equation Discovery Lab`) | Sparse symbolic identification visualizer | Candidate library $\Theta(X)$ inspection table, controlled STLSQ vs SR3 vs PCAMD 2.0 comparison, Param Est. |
| `/pcamd` (`PCAMD 2.0 Research Lab`) | 10-stage PCAMD 2.0 & benchmark explorer | Stage-by-stage ablation toggles, zero-leakage priors, 5-seed benchmark explorer (`pcamd_v2_results.json`) |
| `/deep-learning` (`Deep Learning Lab`) | Lagrangian Neural Network (PyTorch) lab | Euler-Lagrange Hessian autograd pipeline, 3-term loss logs, unseen IC & Hamiltonian conservation audit |
| `/vision` (`Video-to-Physics Lab`) | OpenCV motion ingestion to ODE discovery | MP4/AVI/MOV frame scrubber, 2-point calibration ruler, ROI & manual point fixes, 1-click PCAMD 2.0 connect |
| `/validation` (`Physics Validation Lab`) | Independent physical consistency auditing | Structured 5-column checks (`What Was Tested`, `Why`, `Result`, `Threshold`, `Verdict`) & Work-Energy curves |
| `/comparison` (`Experiment Comparison Lab`) | Cross-paradigm trajectory & error overlay | DOP853 vs Analytical vs PySINDy STLSQ vs SR3 vs PCAMD 2.0 vs optional LNN comparison |
| `/experiments` (`Experiment Dashboard`) | End-to-end 12-stage automated execution | Starts from mechanical system or Vision/Simulation Dataset, persists complete SQLite report |
| `/assistant` & `/history` | Grounded AI insights & SQLite archives | Handoff button pre-attaches lab JSON to Gemini/Verified Fallback; history exports Markdown reports & datasets |

## 3. Shared Interactive Components (`frontend/src/components/`)
- **`PhysicsScene3D.tsx`**: Real Three.js WebGL renderer supporting all 7 systems with dynamic velocity/acceleration arrows, pivot/equilibrium references, `highlightConcept` focus lighting, and translucent `comparisonSim` overlays.
- **`LearningModePanel.tsx`**: Interactive physical concept bar (`Position`, `Velocity`, `Acceleration`, `Theta`, `Kinetic Energy`, `Potential Energy`, `Lagrangian`, `Euler-Lagrange Eq.`, `Governing ODE`) displaying plain-English intuition, LaTeX math, live frame values, and triggering synchronized 3D scene highlights.
- **`PlotlyChart.tsx`**: Responsive dark-theme Plotly wrapper configured with top horizontal legends above the plot area (`y = 1.02`, `yanchor = "bottom"`) so legends never obscure bottom axis labels (`Time (s)`).
- **`ExplainWithAssistantButton.tsx`**: Captures verified backend JSON payloads into `localStorage` and opens `/assistant` with pre-populated grounded context.
