# DYNAMIQ 2.0 Video-to-Physics Architecture

## 1. Architectural Overview
The upgraded **DYNAMIQ 2.0 Video-to-Physics Laboratory** (`backend/app/engines/vision.py`, `backend/app/engines/vision_intelligence.py`, `backend/app/api/routes.py`, `frontend/src/app/vision/page.tsx`, `frontend/src/components/vision/LivePhysicsPanel.tsx`, and `frontend/src/components/vision/VisionDeepPanels.tsx`) turns arbitrary uploaded or live physics recordings into experimental scene inventories, multi-object tracks, calibrated physical observables, model competitions, symbolic derivations, PCAMD 2.0 / PySINDy equations, LNN datasets, and 20-section research reports without requiring prior knowledge of the governing ODE.

```
MP4 / AVI / MOV Upload / Live Camera Buffer
   │
   ▼  1. Scene Inventory & Zero-Color Discovery (_detect_scene_inventory)
   │     • Median-background subtraction + frame differencing + RANSAC camera motion audit
   ▼  2. Universal Multi-Object Tracking (_track_hybrid_object / multi_object)
   │     • BGR Normalized Cross-Correlation + Pyramidal KLT Optical Flow + Foreground Contour + Kalman Re-ID
   │     • Explicit frame provenance tags: observed | reacquired | interpolated | manual
   ▼  3. Spatial Calibration Cascade
   │     • Uncalibrated (px/px_s only) | 2-Point Ruler | Reference Object | 4-Point Planar Homography + lens_k1
   ▼  4. Motion Reconstruction & Collision Physics
   │     • Savitzky-Golay vs Central Finite Diff | MAD velocity-jump outlier detection | Restitution e (local linear slopes)
   ▼  5. Automatic Experiment Understanding (build_experiment_understanding)
   │     • 12 motion archetypes + Unknown | Measurable vs Unavailable audit | 8 non-probabilistic diagnostic confidences
   ▼  6. Chronological 70/30 Holdout Model Competition & Cross-Engine Integration
         ├── Hierarchical 5-Tier Mathematical Formulation (SymPy Euler-Lagrange + Experimental Fit + AI ODEs)
         ├── Model Competition (Ideal g=9.81, Fitted g, Linear/Quadratic Drag, SHO, DHO, Nonlinear Pendulum/Duffing, Bounce)
         ├── PCAMD 2.0 & PySINDy STLSQ Discovery + Theory vs Experiment vs AI Overlay
         ├── Direct Bridge into ALL 14 DYNAMIQ Labs (Derivation, Sim, Numerical, Validation, LNN, PCAMD, Comparison, Workflow, History, Assistant)
         └── 20-Section Markdown Research Report, CSV Kinematics, Config JSON & Browser Print/PDF Export
```

## 2. Deployed Engine & API Surface
- **Headless / Vercel Production Compatibility:** Tracking runs strictly on standard OpenCV primitives (`absdiff`, `matchTemplate`, `calcOpticalFlowPyrLK`, `findHomography`, `estimateAffinePartial2D`, `undistortPoints`, `KalmanFilter`), avoiding `cv2.TrackerCSRT_create` or per-frame `TrackerMIL` Haar bottlenecks so both local and Vercel serverless deployments operate identically (`~10–65 fps`).
- **Browser Frame Fallback & Live Physics Mode (`Part 10`):** Large MP4 uploads automatically fall back to browser canvas extraction (`POST /api/vision/analyze-frames`). Live Webcam Capture tracks interactively on HTML5 Canvas, calls `POST /api/vision/live-prelim` for clearly labeled `PRELIMINARY` telemetry, and promotes recorded frames cleanly into OpenCV + PCAMD 2.0.
- **Bidirectional Video ↔ Plot Sync (`PlotlyChart`):** Clicking any data point on Trajectory, Position/Angle, Velocity, or Acceleration charts immediately jumps the video inspector to that exact frame.

## 3. Strict Scientific Integrity & Calibration Boundaries
1. **No Fabricated Metric Quantities:** Without `is_calibrated=True` backed by a 2-point ruler, reference object, 4-point planar homography, or explicit scale, `x`, `y`, `vx`, `vy`, `gravity_g_m_s2`, and `rod_length_m` remain suppressed.
2. **Non-Probabilistic Confidences:** All 8 diagnostic confidence indices in the Experiment Understanding report reflect heuristic continuity, SNR, calibration geometry, and holdout error — never calibrated Bayesian probabilities.
3. **Zero Ground-Truth Leakage:** Chronological 70/30 competition fits parameters strictly on the leading 70% training span and evaluates AICc/NRMSE on the unseen final 30% holdout; causal collision bounce propagation uses only training arcs and training-impact restitution.
4. **Honest Single-Camera Scope:** Out-of-plane 3D depth $z(t)$, unknown-mass kinetic energy in Joules, and impulse magnitude $J$ in $\text{N}\cdot\text{s}$ are explicitly listed as unavailable rather than invented.
