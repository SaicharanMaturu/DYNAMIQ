"""Tests 11-12: FastAPI integration, SQLite persistence, and Gemini assistant + fallback."""

from __future__ import annotations

from types import SimpleNamespace

from app.engines import assistant as assistant_mod


def test_11_api_end_to_end_and_persistence(api_client):
    """Verify REST API communication across derivation, simulation, validation, vision, and SQLite."""
    # Health & Library
    h = api_client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert "gemini_api_key" not in h.json()

    doms = api_client.get("/api/library/domains")
    assert doms.status_code == 200
    assert doms.json()["count"] == 11

    sys_list = api_client.get("/api/library/systems")
    assert sys_list.status_code == 200
    assert sys_list.json()["count"] >= 6

    # Derivation
    d = api_client.post("/api/derivation/derive", json={"system_id": "simple_pendulum"})
    assert d.status_code == 200
    assert "sin(theta)" in d.json()["governing_equations"][0]["rhs_expr"]

    # Simulation + Validation
    sim = api_client.post(
        "/api/simulation/run",
        json={"system_id": "spring_mass", "integrator": "rk4", "t_end": 2.0, "dt": 0.01},
    )
    assert sim.status_code == 200
    val = api_client.post("/api/validation/validate", json={"simulation_result": sim.json()})
    assert val.status_code == 200
    assert val.json()["validation"]["overall_status"] == "pass"

    # Vision sample + export dataset + run SINDy on dataset
    vis = api_client.post("/api/vision/sample", json={"scenario": "projectile", "tracker_method": "color_hsv"})
    assert vis.status_code == 200
    traj = vis.json()["trajectory"]
    ds_res = api_client.post(
        "/api/datasets",
        json={
            "name": "Projectile Vision Export",
            "source_type": "vision",
            "system_id": "projectile",
            "data": {"time": traj["time"], "x": traj["x"], "y": traj["y"], "vx": traj["vx"], "vy": traj["vy"]},
        },
    )
    assert ds_res.status_code == 200
    ds_id = ds_res.json()["id"]

    # Full Autonomous Workflow
    wf = api_client.post(
        "/api/experiments/run-workflow",
        json={
            "title": "Integration Workflow Test",
            "system_id": "spring_mass",
            "t_end": 4.0,
            "dt": 0.01,
            "discovery_method": "pcamd",
        },
    )
    assert wf.status_code == 200
    exp_id = wf.json()["experiment_id"]

    hist = api_client.get("/api/experiments")
    assert hist.status_code == 200
    assert any(e["id"] == exp_id for e in hist.json()["experiments"])

    rep = api_client.get(f"/api/experiments/{exp_id}/report")
    assert rep.status_code == 200
    assert "DYNAMIQ Experiment Report" in rep.json()["markdown_report"]
    assert ds_id != ""


def test_12_gemini_integration_and_fallback(api_client, monkeypatch):
    """Verify Gemini fallback without API key, mocked Gemini success, and rate-limit fallback."""
    from app.core.config import Settings, get_settings

    # 1. No API key configured -> verified_fallback mode (isolated from developer .env)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        assistant_mod,
        "get_settings",
        lambda: Settings(_env_file=None, gemini_api_key=None),
    )
    r1 = api_client.post(
        "/api/assistant/chat",
        json={
            "message": "Why is energy conserved or dissipated in this system?",
            "session_id": "test_sess",
            "system_id": "simple_pendulum",
        },
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["mode"] == "verified_fallback"
    assert body1["gemini_configured"] is False
    assert "Verified Engine Outputs" in body1["answer"]
    assert "theta_ddot" in body1["answer"]

    # 2. Mocked Gemini API key + client success
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key-never-exposed")
    monkeypatch.setattr(
        assistant_mod,
        "get_settings",
        lambda: Settings(_env_file=None, gemini_api_key="fake-test-key-never-exposed"),
    )
    get_settings.cache_clear()

    class _FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text="**Verified Engine Outputs**\n`theta_ddot = -g*sin(theta)/l`\n\n**Scientific Explanation**\nRestoring torque scales with sin(theta)."
            )

    class _FakeClient:
        def __init__(self, api_key: str):
            assert api_key == "fake-test-key-never-exposed"
            self.models = _FakeModels()

    monkeypatch.setattr(assistant_mod.genai, "Client", _FakeClient)

    r2 = api_client.post(
        "/api/assistant/chat",
        json={"message": "Explain the pendulum equation.", "session_id": "test_sess", "system_id": "simple_pendulum"},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["mode"] == "gemini"
    assert body2["gemini_configured"] is True
    assert "fake-test-key" not in r2.text

    # 3. Rate-limit / API failure graceful fallback
    class _FailingModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")

    class _FailingClient:
        def __init__(self, api_key: str):
            self.models = _FailingModels()

    monkeypatch.setattr(assistant_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(assistant_mod.genai, "Client", _FailingClient)

    r3 = api_client.post(
        "/api/assistant/chat",
        json={"message": "Explain again.", "session_id": "test_sess", "system_id": "simple_pendulum"},
    )
    assert r3.status_code == 200
    body3 = r3.json()
    assert body3["mode"] == "verified_fallback_on_error"
    assert "429" in body3["error"]

    # Check conversation persisted in SQLite
    hist = api_client.get("/api/assistant/history/test_sess")
    assert hist.status_code == 200
    assert len(hist.json()["messages"]) == 6
    get_settings.cache_clear()
