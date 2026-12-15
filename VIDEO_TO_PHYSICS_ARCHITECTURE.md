# DYNAMIQ Video-to-Physics Architecture

## 1. Architectural Overview
The Video-to-Physics pipeline (`backend/app/engines/vision.py`, `backend/app/api/routes.py`, `frontend/src/app/vision/page.tsx`) turns ordinary digital physics recordings into structured kinematic time series, calibrated physical observables, and verified differential equations through PCAMD 2.0 and PySINDy without requiring users to know the governing ODE beforehand.

```
MP4 / AVI / MOV Upload  ──►  OpenCV Stream Inspection (fps, resolution, Laplacian sharpness)
                                   │
                                   ▼
   Multi-Mode Object Tracking (HSV Color, Dual-Bob Color, MOG2, Lucas-Kanade Optical Flow)
   + ROI Box Filtering + Per-Frame Manual Centroid Override + Occlusion Linear Gap Recovery
                                   │
                                   ▼
   Geometric / Kinematic Motion Classifier (Projectile, Pendulum, Spring-Mass, Damped, Double Pendulum, Rotational, Unknown)
   + Confirmation Gate (manual_confirmation_required when ambiguous)
                                   │
                                   ▼
   Calibration Gate:
     - Uncalibrated (is_calibrated=False): STRICT px, px/s, px/s^2 + dimensionless theta(rad) ONLY
     - Calibrated (2-Pt Ruler or explicit px/m + tilt): metric x(m), y(m), v(m/s), a(m/s^2)
                                   │
                                   ▼
   Savitzky-Golay Raw vs Smoothed Kinematics + Uncertainty Quantification (position/velocity RMSE)
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
  CSV Export             POST /api/vision/to-physics      PNG Frame Overlay Server
  (/export-csv)          ├─ Saves DatasetRecord (SQLite)  (/vision/frame/{id}/{idx})
                         ├─ Runs PCAMD 2.0 & PySINDy
                         ├─ Estimates Params & Re-Simulates
                         └─ Physics Validation + Markdown Report
```

## 2. Codec-Independent Frame Inspection (`GET /api/vision/frame/{video_id}/{frame_idx}`)
Web browsers do not natively decode `.avi`, some `.mov` streams, or OpenCV `mp4v`-encoded `.mp4` files inside `<video>` tags. To guarantee reliable frame-by-frame inspection, interactive 2-point calibration, ROI cropping, and per-frame manual centroid clicks across every video container:
- Uploaded and sample videos persist on disk under `backend/data/uploads/` with JSON metadata sidecars (`{video_id}.meta.json` and `{video_id}.result.json`).
- Frames are rendered server-side cleanly via `render_video_frame_png` with optional live trajectory trails, secondary-bob markers, and 2-point calibration overlays served as PNGs.

## 3. Tracking Algorithms & Recovery
- **`color_hsv`:** Morphological HSV segmentation with spatial continuity scoring toward the previous centroid (`prev_pt`) to resist background clutter.
- **`dual_color`:** Tracks primary (amber) and secondary (cyan/blue) blobs simultaneously for **Double Pendulum** videos, reconstructing $\theta_1(t)$ and $\theta_2(t)$ from top pivot geometry.
- **`motion_mog2`:** Adaptive Gaussian mixture background subtraction for static camera setups regardless of object color.
- **`optical_flow`:** Pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) initialized from `goodFeaturesToTrack` in frame 0 (or manual click point / ROI).
- **Occlusion Recovery & Manual Correction:** Short detection gaps between valid frames are linearly interpolated with lowered per-frame confidence (`0.45`), while user-clicked `manual_points[frame_idx] = [u, v]` inject exact anchors before Kalman/Savitzky-Golay smoothing (`reanalyze_video`).

## 4. Strict Unit & Scientific Integrity Boundaries
1. **No Fake Metric Units:** Until `is_calibrated=True` is backed by an explicit scale or 2-point reference length calibration, metric arrays (`x`, `vx`, `ax`), `gravity_g_m_s2`, and `rod_length_m` are deliberately withheld and listed in `unavailable_without_calibration`.
2. **Non-Coercive Classification:** Ambiguous trajectories set `manual_confirmation_required = True` and offer `Other / Unknown Motion` (`"general"`) rather than forcing a physics parametric model.
3. **Documented Physical Limitations (`CAMERA_LIMITATIONS`):** Perspective out-of-plane parallax, calibration accuracy dependency, radial distortion, finite-fps second-derivative noise ($1/\Delta t^2$), and occlusion uncertainty are always included in outputs and reports.
