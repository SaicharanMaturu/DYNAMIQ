"""Comprehensive verification tests for DYNAMIQ 2.0 Experimental Mechanics & Video-to-Physics Upgrade."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.engines.vision import analyze_motion_video, generate_sample_motion_video
from app.main import app


client = TestClient(app)


def test_dynamiq2_auto_motion_homography_and_experiment_understanding(tmp_path: Path) -> None:
    """Verify zero-color universal tracking, 4-pt homography calibration, and 8-stage diagnostics."""
    vid_path = tmp_path / "proj_u.mp4"
    sample = generate_sample_motion_video(vid_path, scenario="projectile")
    ppm = float(sample["pixels_per_meter"])

    # 4-pt planar homography correspondence matching 1.0m = ppm px shifted from image plane
    h_img = [[100.0, 100.0], [100.0 + ppm, 100.0], [100.0 + ppm, 100.0 + ppm], [100.0, 100.0 + ppm]]
    h_world = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]

    analysis = analyze_motion_video(
        vid_path,
        tracker_method="auto_motion",
        is_calibrated=True,
        homography_img_pts=h_img,
        homography_world_pts_m=h_world,
        motion_model="auto",
    )
    assert analysis["video_metadata"]["tracked_frames"] >= 25
    assert "homography" in analysis["video_metadata"]["calibration_source"]
    assert abs(analysis["parameter_inference"]["estimated"]["gravity_g_m_s2"] - 9.81) < 0.5

    # API upload & understanding diagnostics check
    with vid_path.open("rb") as fh:
        up = client.post(
            "/api/vision/upload",
            files={"file": ("proj_u.mp4", fh, "video/mp4")},
            data={"tracker_method": "auto_motion", "pixels_per_meter": str(ppm), "is_calibrated": "true"},
        )
    assert up.status_code == 200
    body = up.json()
    und = body["experiment_understanding"]
    assert len(und["diagnostic_confidences"]) == 8
    assert und["scene"]["moving_object_count"] >= 1
    assert "out_of_plane_depth_z_m" in und["quantities"]["unavailable"]
    assert len(body["hierarchical_math"]["tier_1_essential"]) >= 1


def test_dynamiq2_collision_bouncing_and_two_object_tracking(tmp_path: Path) -> None:
    """Verify grey-sphere bouncing ball & dual-disc collision restitution + missing-mass honesty."""
    bounce = client.post(
        "/api/vision/sample",
        json={"scenario": "bouncing_ball", "tracker_method": "auto_motion", "is_calibrated": True},
    )
    assert bounce.status_code == 200
    bjson = bounce.json()
    assert bjson["motion_classification"]["predicted_category"] == "collision_bouncing"
    assert bjson["collision_analysis"]["detected"] is True
    e_b = bjson["collision_analysis"]["mean_restitution_e"]
    assert e_b is not None and 0.50 <= e_b <= 0.95

    # Collision physics into competition + 20-section report
    v2p = client.post(f"/api/vision/to-physics/{bjson['video_id']}", json={})
    assert v2p.status_code == 200
    v2pj = v2p.json()
    best = v2pj["model_competition"]["best_model"]
    assert best["model_id"] == "piecewise_inelastic_bounce"
    assert "## 20. Scientific Conclusion" in v2pj["markdown_report"]
    assert "## 14. Candidate Model Competition" in v2pj["markdown_report"]

    # Multi-object elastic/inelastic collision scenario
    coll = client.post(
        "/api/vision/sample",
        json={"scenario": "collision", "tracker_method": "auto_motion", "is_calibrated": True},
    )
    assert coll.status_code == 200
    cj = coll.json()
    assert len(cj["object_tracks"]) == 2
    assert cj["collision_analysis"]["detected"] is True
    assert "mass" in cj["collision_analysis"]["notes"].lower()


def test_dynamiq2_unknown_curve_discovery_without_forced_template(tmp_path: Path) -> None:
    """Synthetic arbitrary figure-eight/unlabeled video must not crash or leak forced system."""
    vid = tmp_path / "unknown_curve.mp4"
    w, h, fps, n_f = 480, 360, 30.0, 90
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_f):
        t = i / fps
        u = int(240 + 130 * math.sin(2.0 * t))
        v = int(180 + 75 * math.sin(4.0 * t))
        frame = np.full((h, w, 3), 25, dtype=np.uint8)
        cv2.circle(frame, (u, v), 14, (215, 220, 230), -1)
        writer.write(frame)
    writer.release()

    with vid.open("rb") as fh:
        up = client.post(
            "/api/vision/upload",
            files={"file": ("unknown_curve.mp4", fh, "video/mp4")},
            data={"tracker_method": "auto_motion", "motion_model": "auto", "is_calibrated": "false"},
        )
    assert up.status_code == 200
    upj = up.json()
    assert upj["experiment_understanding"]["requires_manual_confirmation"] is True

    # Unknown physics flows cleanly into competition & PCAMD 2.0 discovery
    v2p = client.post(f"/api/vision/to-physics/{upj['video_id']}", json={"system_id": "unknown"})
    assert v2p.status_code == 200
    rj = v2p.json()
    assert rj["system_id"] == "unknown"
    assert len(rj["model_competition"]["models"]) >= 2
    assert len(rj["pcamd_v2"]["equations"]) >= 1
    assert "## 17. Theory vs Experiment vs AI Comparison" in rj["markdown_report"]


def test_dynamiq2_theory_vs_experiment_vs_ai_and_video_lnn_training() -> None:
    """Verify full cross-engine flow: Pendulum -> Competition + 3-Way Alignment + LNN Training."""
    pend = client.post(
        "/api/vision/sample",
        json={"scenario": "pendulum", "tracker_method": "color_hsv", "is_calibrated": True},
    )
    assert pend.status_code == 200
    pj = pend.json()

    v2p = client.post(f"/api/vision/to-physics/{pj['video_id']}", json={})
    assert v2p.status_code == 200
    vj = v2p.json()
    comp3 = vj["theory_experiment_ai_comparison"]
    assert comp3["available"] is True
    pillars = [row["pillar"] for row in comp3["comparison_table"]]
    assert any("Theoretical" in p for p in pillars)
    assert any("Experimental" in p for p in pillars)
    assert any("PCAMD 2.0" in p for p in pillars)

    # Hierarchical math SymPy check
    hm = vj["hierarchical_math"]
    assert hm["tier_3_complete_derivation"]["lagrangian_applicable"] is True
    assert len(hm["tier_3_complete_derivation"]["steps"]) >= 4

    # Part 13 Section 9: Train PyTorch LNN directly from video Dataset ID
    lnn = client.post(
        "/api/deep-learning/lnn/train",
        json={
            "system_id": "simple_pendulum",
            "dataset_id": vj["dataset_id"],
            "epochs": 45,
            "hidden_dim": 32,
        },
    )
    assert lnn.status_code == 200
    lj = lnn.json()
    assert lj["data_source"] == "observed_video_or_dataset"
    assert lj["training_samples"] >= 20

    # Part 10 Live Preliminary endpoint
    live = client.post(
        "/api/vision/live-prelim",
        json={
            "time": [i * 0.033 for i in range(45)],
            "u_px": [320.0 + 70.0 * math.sin(2.6 * i * 0.033) for i in range(45)],
            "v_px": [250.0 - 15.0 * math.cos(2.6 * i * 0.033) for i in range(45)],
            "pixels_per_meter": 150.0,
            "is_calibrated": True,
        },
    )
    assert live.status_code == 200
    lv = live.json()
    assert lv["is_preliminary"] is True and lv["ready"] is True
