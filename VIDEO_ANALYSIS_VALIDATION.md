# Video Analysis Validation & Accuracy Report

## 1. Test Methodology (Synthetic Calibration Fixtures)
Real external video recordings were unavailable in the automated test environment, so DYNAMIQ renders labeled **synthetic test videos** (`generate_sample_motion_video` in `backend/app/engines/vision.py`) using OpenCV (`mp4v`, `640x480`, `30 fps`) driven strictly by 8th-order `DOP853` trajectories from `run_simulation`.

All quantitative accuracy results below were measured by running `POST /api/vision/sample`, `POST /api/vision/reanalyze/{video_id}`, `GET /api/vision/export-csv/{video_id}`, and `POST /api/vision/to-physics/{video_id}` on `2026-12-15`.

## 2. Calibrated Kinematics & Parameter Recovery Metrics

| Synthetic Scenario | Tracker Mode | True Parameters | Recovered Video Estimates | Measured Residual / Error |
| :--- | :--- | :--- | :--- | :--- |
| **Projectile Motion** (`2.5 s`, `60.0 px/m`) | `color_hsv` | $g = 9.81\text{ m/s}^2$, $v_{x0} = 3.2\text{ m/s}$, $v_{y0} = 6.2\text{ m/s}$ | $g = 9.8159 \pm 0.0103\text{ m/s}^2$, $v_{x0} = 3.2004\text{ m/s}$, $v_{y0} = 6.2056\text{ m/s}$ | Parabolic $R^2 = 0.999961$; fit RMSE $= 0.00498\text{ m}$; pos RMSE $= 0.424\text{ px}$ ($0.00707\text{ m}$) |
| **Simple Pendulum** (`4.0 s`, `150.0 px/m`, $\theta_0 = 0.6\text{ rad}$) | `color_hsv` | $l = 1.2\text{ m}$, $g = 9.81\text{ m/s}^2$ | $l = 1.2030 \pm 0.0019\text{ m}$, $g = 9.6554\text{ m/s}^2$, $f_0 = 0.4360\text{ Hz}$ | Rod length error $+0.25\%$; dynamic regression $g$ error $-1.58\%$; pos RMSE $= 0.367\text{ px}$ ($0.00245\text{ m}$) |
| **Damped Spring-Mass** (`4.0 s`, `140.0 px/m`) | `color_hsv` | $k/m = 16.0\text{ s}^{-2}$, $c/m = 0.4\text{ s}^{-1}$ | $k/m = 15.9224\text{ s}^{-2}$, $c/m = 0.4104\text{ s}^{-1}$, $\zeta = 0.0515$ | $k/m$ error $-0.48\%$; $c/m$ error $+2.60\%$; pos RMSE $= 0.284\text{ px}$ ($0.00203\text{ m}$) |
| **Double Pendulum** (`4.0 s`, `110.0 px/m`) | `dual_color` | $l_1 = 1.0\text{ m}$, $l_2 = 1.0\text{ m}$, $\theta_1(0) = 0.55\text{ rad}$, $\theta_2(0) = 0.35\text{ rad}$ | $l_1 \approx 0.9933\text{ m}$, $l_2 \approx 1.0002\text{ m}$, $\theta_1 \in [-0.5489, 0.5483]\text{ rad}$, $\theta_2 \in [-0.7216, 0.7519]\text{ rad}$ | Arm recovery within $0.67\%$; primary track pos RMSE $= 0.354\text{ px}$ ($0.00321\text{ m}$) |

## 3. Calibration Honesty, Reanalysis & Equation Discovery Verification
Executed directly in `backend/tests/test_interactive_platform.py::test_16_synthetic_video_to_physics_all_scenarios_and_calibration` (passed):
1. **Uncalibrated Unit Enforcement:** Submitting `pendulum` with `is_calibrated = False` sets `trajectory.metric_units_available = False`, omits `rod_length_m` and `implied_g_m_s2`, populates `unavailable_without_calibration`, and excludes `vx_m_s` from `/api/vision/export-csv/{video_id}` (retaining strictly `px`, `px/s`, and dimensionless `theta`).
2. **2-Point Ruler Calibration + Manual Centroid Override:** Re-analyzing the stored video via `POST /api/vision/reanalyze/{video_id}` with `[100, 100]`–`[250, 100]` (`calib_length_m = 1.0`) recovered exact `pixels_per_meter = 150.0` alongside a per-frame `manual_points` override on frame 3.
3. **End-to-End Video → PCAMD 2.0 Equation Discovery:** Running `POST /api/vision/to-physics/{video_id}` on the calibrated pendulum video and projectile video cleanly saved SQLite `DatasetRecord` rows and recovered `sin(theta)` on pendulum and `-9.8367 * 1` gravitational dynamics on projectile (`PASS` validation status, roll-out RMSE `0.0577` on projectile, Physical Consistency `1.0`).

## 4. Documented Limitations & Failure Modes
- **Discrete Integer Rendering Quantization:** Sub-pixel circle drawing (`~0.3–0.4 px` centroid quantization) limits uncalibrated finite-difference velocity accuracy to `~8.3–8.8 px/s` (`0.055–0.146 m/s`), making Savitzky-Golay smoothing essential prior to 2nd-derivative regression.
- **Short Clip Truncation on Projectile:** Full flight time (`flight_time_s`) and horizontal range (`range_m`) are intentionally reported as `None` (`Unavailable`) if the trajectory terminates mid-air before returning near launch height.
- **Single-Camera Depth & Perspective Blindness:** Out-of-plane motion, wide-angle radial lens distortion, camera roll, motion blur at low fps, or background clutter of matching HSV color degrade real-world camera accuracy unless mitigated via planar orthogonal framing, ROI boxes, and calibration checks.
