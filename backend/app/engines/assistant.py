"""Core Engine 6: LLM Scientific Assistant (Google Gemini API + Grounded Fallback).

Integrates Google's Gemini API strictly server-side via google-genai, injects
verified computational outputs from DYNAMIQ's symbolic, numerical, AI discovery,
and validation engines, enforces clear separation between verified facts and AI
explanations, handles rate limits/errors, and provides deterministic fallback
explanations when GEMINI_API_KEY is unconfigured.
"""

from __future__ import annotations

import json
import time
from typing import Any

from google import genai
from google.genai import types

from app.core.config import get_settings
from app.engines.derivation import derive_system_equations
from app.engines.systems import MECHANICAL_SYSTEMS, get_system_spec


SYSTEM_INSTRUCTION = """You are the DYNAMIQ Scientific Assistant for Computational Mechanics.

CRITICAL SCIENTIFIC INTEGRITY RULES:
1. You must NEVER independently invent, estimate, or mentally compute numerical simulation results, derivatives, errors, or discovered equation coefficients.
2. ALL mathematical formulas, numerical states, error metrics, conservation checks, SINDy/PCAMD equations, and LNN metrics MUST come strictly from the verified JSON block provided under <VERIFIED_ENGINE_OUTPUTS>.
3. If a required calculation is absent from <VERIFIED_ENGINE_OUTPUTS>, explicitly state that the corresponding DYNAMIQ engine must be run first instead of guessing numbers.
4. Always separate your response clearly into:
   - **Verified Engine Outputs** (citing exact equations and numbers from the provided engine data)
   - **Scientific Explanation** (physical intuition, mathematical interpretation, comparison of analytical vs numerical/AI models, and domain assumptions/limitations).
5. Use clear LaTeX notation ($...$ or $$...$$) when displaying equations from verified outputs.
6. Never make unverified claims of research novelty or superiority for PCAMD; describe its empirical accuracy/consistency trade-offs strictly from the observed metrics."""


def _compact_verified_context(
    system_id: str | None,
    verified_context: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble compact, strictly factual summary from engine payloads (trimming long time-series arrays)."""
    facts: dict[str, Any] = {}

    if system_id and system_id in MECHANICAL_SYSTEMS:
        spec = get_system_spec(system_id)
        facts["system"] = {
            "id": spec.id,
            "name": spec.name,
            "dof": spec.dof,
            "domains": spec.domains,
            "assumptions": spec.assumptions,
            "has_analytical_solution": spec.has_analytical_solution,
            "analytical_note": spec.analytical_note,
        }
        if not verified_context or "derivation" not in verified_context:
            deriv = derive_system_equations(system_id)
            facts["derivation"] = {
                "kinetic_energy": deriv["kinetic_energy"]["expr"],
                "potential_energy": deriv["potential_energy"]["expr"],
                "lagrangian": deriv["lagrangian"]["expr"],
                "governing_equations": [g["explicit_expr"] for g in deriv["governing_equations"]],
            }

    if not verified_context:
        return facts

    if "derivation" in verified_context and verified_context["derivation"]:
        d = verified_context["derivation"]
        facts["derivation"] = {
            "kinetic_energy": d.get("kinetic_energy", {}).get("expr"),
            "potential_energy": d.get("potential_energy", {}).get("expr"),
            "lagrangian": d.get("lagrangian", {}).get("expr"),
            "hamiltonian": d.get("hamiltonian", {}).get("expr"),
            "governing_equations": [g.get("explicit_expr") for g in d.get("governing_equations", [])],
            "linearized_equations": [l.get("expr") for l in d.get("linearized_equations", [])],
        }

    if "simulation" in verified_context and verified_context["simulation"]:
        s = verified_context["simulation"]
        ana = s.get("analytical_comparison", {})
        facts["simulation"] = {
            "integrator": s.get("integrator"),
            "parameters": s.get("parameters"),
            "initial_conditions": s.get("initial_conditions"),
            "duration_s": s.get("duration"),
            "dt_s": s.get("dt"),
            "energy": {
                "initial_J": s.get("energy", {}).get("initial_energy"),
                "final_J": s.get("energy", {}).get("final_energy"),
                "max_abs_drift_J": s.get("energy", {}).get("max_abs_drift"),
                "max_rel_drift": s.get("energy", {}).get("max_rel_drift"),
            },
            "analytical_comparison": {
                "available": ana.get("available"),
                "is_linear_approximation": ana.get("is_linear_approximation"),
                "errors": ana.get("errors"),
            },
            "stability": s.get("stability"),
        }

    if "validation" in verified_context and verified_context["validation"]:
        v = verified_context["validation"]
        facts["validation"] = {
            "overall_status": v.get("overall_status"),
            "checks": [
                {
                    "name": c.get("name"),
                    "status": c.get("status"),
                    "summary": c.get("summary"),
                    "metrics": c.get("metrics"),
                }
                for c in v.get("checks", [])
            ],
        }

    if "discovery" in verified_context and verified_context["discovery"]:
        disc = verified_context["discovery"]
        facts["discovery"] = {
            "method": disc.get("method"),
            "discovered_equations": disc.get("discovered_equations") or disc.get("best_candidate", {}).get("equations"),
            "ground_truth_equations": disc.get("ground_truth_equations"),
            "metrics": disc.get("metrics") or disc.get("best_candidate"),
            "parameter_estimates": disc.get("parameter_estimates"),
            "generalization_unseen_ic": {
                k: val
                for k, val in (disc.get("generalization_unseen_ic") or {}).items()
                if k in ("pcamd_unseen_rollout_rmse", "pcamd_unseen_bounded", "baseline_sindy_unseen_rollout_rmse")
            },
        }

    if "deep_learning" in verified_context and verified_context["deep_learning"]:
        dl = verified_context["deep_learning"]
        facts["deep_learning"] = {
            "method": dl.get("method"),
            "architecture": dl.get("architecture"),
            "loss_configuration": dl.get("loss_configuration", {}).get("explanations"),
            "metrics": dl.get("metrics"),
        }

    if "vision" in verified_context and verified_context["vision"]:
        vis = verified_context["vision"]
        facts["vision"] = {
            "video_metadata": vis.get("video_metadata"),
            "motion_classification": vis.get("motion_classification"),
            "parameter_inference": vis.get("parameter_inference"),
        }

    if "pcamd_v2" in verified_context and verified_context["pcamd_v2"]:
        p2 = verified_context["pcamd_v2"]
        facts["pcamd_v2"] = {
            "method": p2.get("method", "PCAMD 2.0"),
            "equations": p2.get("equations"),
            "selected_summary": p2.get("selected_summary"),
            "inferred_priors": p2.get("inferred_priors"),
            "smoothing": p2.get("smoothing"),
        }

    if "numerical" in verified_context and verified_context["numerical"]:
        num = verified_context["numerical"]
        facts["numerical"] = {
            "system_id": num.get("system_id"),
            "dt": num.get("dt"),
            "duration": num.get("duration"),
            "comparisons": [
                {
                    "integrator": c.get("integrator"),
                    "rmse_vs_dop853": c.get("rmse_vs_dop853"),
                    "max_rel_energy_drift": c.get("max_rel_energy_drift"),
                    "elapsed_ms": c.get("elapsed_ms"),
                }
                for c in (num.get("comparisons") or [])
            ],
        }

    return facts


def _generate_fallback_response(
    user_message: str,
    facts: dict[str, Any],
    fallback_reason: str,
) -> str:
    """Deterministic, zero-hallucination scientific explanation grounded strictly in verified facts."""
    lines: list[str] = []
    lines.append(
        f"> **Assistant Mode: Verified Engine Grounded Fallback** ({fallback_reason})\n"
    )
    lines.append("### Verified Engine Outputs")

    sys_info = facts.get("system")
    if sys_info:
        lines.append(
            f"- **System:** {sys_info['name']} (`{sys_info['id']}`, {sys_info['dof']} DoF) — Domains: {', '.join(sys_info['domains'])}"
        )

    deriv = facts.get("derivation")
    if deriv:
        lines.append(f"- **Kinetic Energy $T$:** `{deriv.get('kinetic_energy')}`")
        lines.append(f"- **Potential Energy $V$:** `{deriv.get('potential_energy')}`")
        lines.append(f"- **Lagrangian $L = T - V$:** `{deriv.get('lagrangian')}`")
        if deriv.get("governing_equations"):
            lines.append("- **Derived Governing ODE(s):** " + "; ".join(f"`{eq}`" for eq in deriv["governing_equations"]))

    sim = facts.get("simulation")
    if sim:
        en = sim.get("energy", {})
        lines.append(
            f"- **Simulation (`{sim.get('integrator')}`, $\\Delta t={sim.get('dt_s')}$ s, $T={sim.get('duration_s')}$ s):** "
            f"$E(0) = {en.get('initial_J'):.4f}$ J, $E(T) = {en.get('final_J'):.4f}$ J, "
            f"max relative energy drift $= {en.get('max_rel_drift'):.3e}$."
        )
        ana = sim.get("analytical_comparison", {})
        if ana.get("available") and ana.get("errors"):
            err_parts = [
                f"{var}: RMSE={vals['rmse']:.3e}, max={vals['max_abs_error']:.3e}"
                for var, vals in ana["errors"].items()
            ]
            label = "Small-angle linear reference" if ana.get("is_linear_approximation") else "Exact analytical comparison"
            lines.append(f"- **{label}:** " + "; ".join(err_parts))

    val = facts.get("validation")
    if val:
        lines.append(f"- **Physics Validation Overall:** `{val.get('overall_status', '').upper()}`")
        for c in val.get("checks", []):
            lines.append(f"  - `{c['name']}`: **{c['status']}** — {c['summary']}")

    disc = facts.get("discovery")
    if disc:
        eqs = disc.get("discovered_equations") or []
        eq_str = "; ".join(e.get("equation", str(e)) for e in eqs)
        if eq_str:
            lines.append(f"- **AI Discovered Equations ({disc.get('method')}):** `{eq_str}`")
        if disc.get("parameter_estimates"):
            p_str = "; ".join(
                f"{p['parameter']}: est={p['estimated_scipy']:.4f} vs true={p['true_value']:.4f} (rel err {p['rel_error_pct']:.2f}%)"
                for p in disc["parameter_estimates"]
            )
            lines.append(f"- **Parameter Estimation:** {p_str}")

    dl = facts.get("deep_learning")
    if dl:
        m = dl.get("metrics", {})
        lines.append(
            f"- **Lagrangian Neural Network (LNN):** unseen IC full-state RMSE = `{m.get('unseen_ic_full_state_rmse')}`, "
            f"learned Hamiltonian relative drift = `{m.get('learned_hamiltonian_rel_drift')}`."
        )

    vis = facts.get("vision")
    if vis:
        meta = vis.get("video_metadata", {})
        mc = vis.get("motion_classification", {})
        inf = vis.get("parameter_inference", {})
        cal_tag = "calibrated (m)" if meta.get("is_calibrated") else "uncalibrated (pixel space only)"
        lines.append(
            f"- **Computer Vision Tracking:** tracked {meta.get('tracked_frames')}/{meta.get('total_frames_read')} frames "
            f"at {meta.get('fps_used')} fps using `{meta.get('tracker_method')}` ({cal_tag}); "
            f"predicted motion `{mc.get('predicted_category', inf.get('motion_model'))}`; inferred `{inf.get('estimated')}`."
        )

    p2 = facts.get("pcamd_v2")
    if p2:
        eqs = p2.get("equations") or []
        eq_str = "; ".join(e.get("equation", str(e)) for e in eqs)
        summary = p2.get("selected_summary") or {}
        lines.append(
            f"- **PCAMD 2.0 Discovered Equations:** `{eq_str}` (active terms={summary.get('active_terms')}, "
            f"consistency={summary.get('physical_consistency_score')}, val rollout NRMSE={summary.get('val_rollout_nrmse')})."
        )

    num = facts.get("numerical")
    if num and num.get("comparisons"):
        parts = [
            f"`{c['integrator']}` (RMSE={c.get('rmse_vs_dop853'):.2e}, E-drift={c.get('max_rel_energy_drift'):.2e})"
            if isinstance(c.get("rmse_vs_dop853"), (int, float)) and isinstance(c.get("max_rel_energy_drift"), (int, float))
            else f"`{c['integrator']}`"
            for c in num["comparisons"]
        ]
        lines.append(f"- **Numerical Solver Comparison (`dt={num.get('dt')} s`):** " + "; ".join(parts) + ".")

    lines.append("\n### Scientific Explanation & Interpretation")
    q_lower = user_message.lower()
    if "conserv" in q_lower or "energy" in q_lower or "dissip" in q_lower:
        lines.append(
            "In Lagrangian mechanics, total mechanical energy $E = T + V$ is conserved via Noether's theorem "
            "whenever the Lagrangian has no explicit time dependence ($\\partial L/\\partial t = 0$) and generalized "
            "non-conservative forces vanish ($Q_{nc} = 0$). When viscous damping or external forcing is present, "
            "energy is transferred at rate $\\dot{E} = \\sum_i Q_i^{nc} \\dot{q}_i$, so validation checks the Work-Energy balance $\\Delta E = W_{nc}$ instead."
        )
    elif "lagrang" in q_lower or "lnn" in q_lower or "neural" in q_lower:
        lines.append(
            "A Lagrangian Neural Network learns a scalar function $L_\\theta(q, \\dot{q})$ and derives accelerations "
            "through exact automatic differentiation of the Euler-Lagrange equation rather than predicting $\\ddot{q}$ directly. "
            "Training combines acceleration Data Loss, Euler-Lagrange PDE Residual Loss, and Hamiltonian Conservation Loss "
            "so the learned dynamics respect symplectic/energetic structure on unseen initial conditions."
        )
    elif "sindy" in q_lower or "pcamd" in q_lower or "discover" in q_lower or "equation" in q_lower:
        lines.append(
            "SINDy identifies sparse symbolic terms from a candidate library via thresholded regression on smoothed state derivatives. "
            "PCAMD augments this by sweeping sparsity thresholds over mechanics-aware libraries (e.g. $\\sin\\theta$, odd restoring terms), "
            "filtering candidates via physical stability/sign constraints and ranking by accuracy, consistency, and parsimony."
        )
    elif "vision" in q_lower or "video" in q_lower or "camera" in q_lower:
        lines.append(
            "OpenCV motion analysis extracts pixel centroids $(u,v)$ and scales them via `pixels_per_meter` under planar-motion assumptions. "
            "Quantitative parameter recovery (such as $g$ or $l$) relies strictly on accurate scale calibration, negligible radial lens distortion, "
            "and sufficient frame rate to suppress differentiation noise."
        )
    else:
        lines.append(
            "The verified engine summary above reflects direct symbolic SymPy derivations and numerical SciPy/NumPy/PyTorch execution. "
            "Configure `GEMINI_API_KEY` in `backend/.env` to enable open-ended Gemini natural-language dialogue grounded in these exact engine results."
        )

    return "\n".join(lines)


def ask_scientific_assistant(
    user_message: str,
    system_id: str | None = None,
    verified_context: dict[str, Any] | None = None,
    conversation_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Answer user scientific questions using Gemini API (with grounded deterministic fallback)."""
    settings = get_settings()
    facts = _compact_verified_context(system_id, verified_context)
    api_key = settings.get_gemini_key()

    if not api_key:
        answer = _generate_fallback_response(
            user_message,
            facts,
            fallback_reason="GEMINI_API_KEY is not configured in backend environment",
        )
        return {
            "mode": "verified_fallback",
            "gemini_configured": False,
            "model": None,
            "answer": answer,
            "verified_facts": facts,
        }

    prompt_payload = (
        "<VERIFIED_ENGINE_OUTPUTS>\n"
        + json.dumps(facts, indent=2, default=str)
        + "\n</VERIFIED_ENGINE_OUTPUTS>\n\n"
        + f"USER QUESTION:\n{user_message}"
    )

    contents: list[types.Content] = []
    if conversation_history:
        for msg in conversation_history[-6:]:
            role = "user" if msg.get("role") == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg.get("content", ""))]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt_payload)]))

    client = genai.Client(api_key=api_key)
    candidate_models = list(
        dict.fromkeys([settings.gemini_model, "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-pro"])
    )
    last_error: str | None = None
    for model_name in candidate_models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,
                        max_output_tokens=1600,
                    ),
                )
                text = getattr(response, "text", None) or ""
                if not text.strip():
                    raise RuntimeError("Empty response received from Gemini API.")
                return {
                    "mode": "gemini",
                    "gemini_configured": True,
                    "model": model_name,
                    "answer": text,
                    "verified_facts": facts,
                }
            except Exception as exc:
                last_error = str(exc)
                err_lower = last_error.lower()
                is_transient = any(k in err_lower for k in ("429", "503", "rate", "resource_exhausted", "unavailable", "demand", "overloaded"))
                if is_transient and attempt == 0:
                    time.sleep(1.0)
                    continue
                break
        err_lower = (last_error or "").lower()
        if any(k in err_lower for k in ("404", "not_found", "no longer available", "503", "unavailable", "demand", "overloaded", "429", "resource_exhausted")):
            continue
        break

    fallback_text = _generate_fallback_response(
        user_message,
        facts,
        fallback_reason=f"Gemini API request failed ({last_error}); returned verified-engine summary",
    )
    return {
        "mode": "verified_fallback_on_error",
        "gemini_configured": True,
        "model": settings.gemini_model,
        "error": last_error,
        "answer": fallback_text,
        "verified_facts": facts,
    }
