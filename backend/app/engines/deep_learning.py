"""Core Engine 4: Deep Learning Module (PyTorch Lagrangian Neural Network).

Implements a genuine Lagrangian Neural Network (LNN) parameterized by a smooth
scalar MLP L_theta(q, q_dot) with exact higher-order automatic differentiation
to derive Euler-Lagrange accelerations:
    q_ddot = (d^2L/dq_dot^2)^(-1) * (dL/dq - (d^2L/(dq_dot dq)) * q_dot)
and trains with a decomposed physics-informed loss:
    Total Loss = w_data * L_data + w_physics * L_euler_lagrange + w_conservation * L_hamiltonian
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

from app.engines.pcamd_v2 import adaptive_savgol_smooth_and_diff
from app.engines.simulation import run_simulation
from app.engines.systems import default_initial_conditions, default_parameters, get_system_spec


SUPPORTED_LNN_SYSTEMS = ("spring_mass", "simple_pendulum", "double_pendulum", "projectile", "rotating_rigid_body")


class LagrangianMLP(nn.Module):
    """Smooth neural parameterization of a mechanical Lagrangian L_theta(q, q_dot).

    Decomposes L_theta(q, q_dot) = 0.5 * q_dot^T M_theta(q) q_dot - V_theta(q)
    with Cholesky factor M_theta(q) = L_c(q) L_c(q)^T + m_min * I so the kinetic
    Hessian d^2L/dq_dot^2 is provably symmetric positive-definite at all epochs
    while still computing all Euler-Lagrange derivatives via higher-order autograd.
    """

    def __init__(self, dof: int, hidden_dim: int = 64, num_layers: int = 3) -> None:
        super().__init__()
        self.dof = dof
        self.tril_dim = (dof * (dof + 1)) // 2

        # Potential energy network V_theta(q) -> scalar
        v_layers: list[nn.Module] = [nn.Linear(dof, hidden_dim), nn.Softplus(beta=1.0)]
        for _ in range(num_layers - 1):
            v_layers.append(nn.Linear(hidden_dim, hidden_dim))
            v_layers.append(nn.Softplus(beta=1.0))
        v_layers.append(nn.Linear(hidden_dim, 1))
        self.potential_net = nn.Sequential(*v_layers)

        # Configuration-dependent Cholesky mass factor L_c(q)
        m_layers: list[nn.Module] = [nn.Linear(dof, hidden_dim), nn.Softplus(beta=1.0)]
        m_layers.append(nn.Linear(hidden_dim, hidden_dim))
        m_layers.append(nn.Softplus(beta=1.0))
        m_layers.append(nn.Linear(hidden_dim, self.tril_dim))
        self.mass_net = nn.Sequential(*m_layers)

        for mod in list(self.potential_net.modules()) + list(self.mass_net.modules()):
            if isinstance(mod, nn.Linear):
                nn.init.xavier_normal_(mod.weight)
                nn.init.zeros_(mod.bias)

    def _mass_matrix_single(self, q: torch.Tensor) -> torch.Tensor:
        tril_params = self.mass_net(q.unsqueeze(0)).squeeze(0)
        zero = tril_params.new_zeros(())
        half = tril_params.new_full((), 0.5)
        min_diag = tril_params.new_full((), 0.25)
        rows: list[torch.Tensor] = []
        idx = 0
        for r in range(self.dof):
            row_elems: list[torch.Tensor] = []
            for c in range(self.dof):
                if c < r:
                    row_elems.append(tril_params[idx])
                    idx += 1
                elif c == r:
                    row_elems.append(half + torch.nn.functional.softplus(tril_params[idx]))
                    idx += 1
                else:
                    row_elems.append(zero)
            rows.append(torch.stack(row_elems))
        L_mat = torch.stack(rows)
        eye = torch.eye(self.dof, dtype=tril_params.dtype, device=tril_params.device)
        return L_mat @ L_mat.T + min_diag * eye

    def forward_scalar(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass for a single 1D state vector z = [q, q_dot] -> scalar Lagrangian L."""
        q = z[: self.dof]
        q_dot = z[self.dof :]
        M = self._mass_matrix_single(q)
        half = z.new_full((), 0.5)
        T = half * torch.dot(q_dot, M @ q_dot)
        V = self.potential_net(q.unsqueeze(0)).squeeze()
        return T - V

    def forward(self, z_batch: torch.Tensor) -> torch.Tensor:
        """Batched forward pass returning shape (B,)."""
        return torch.func.vmap(self.forward_scalar)(z_batch)


class LagrangianNeuralNetworkEngine:
    """Computes Euler-Lagrange dynamics and conserved Hamiltonian via PyTorch autograd."""

    def __init__(self, dof: int, hidden_dim: int = 64, num_layers: int = 3, damping_eps: float = 1e-4) -> None:
        self.dof = dof
        self.damping_eps = damping_eps
        self.model = LagrangianMLP(dof=dof, hidden_dim=hidden_dim, num_layers=num_layers).float()

    def _single_el_terms(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute dL/dq, dL/dq_dot, H_qqdot, H_qdotqdot, and scalar L for one sample z."""
        L_val = self.model.forward_scalar(z)
        grad_z = torch.func.grad(self.model.forward_scalar)(z)
        hess_z = torch.func.hessian(self.model.forward_scalar)(z)

        dL_dq = grad_z[: self.dof]
        dL_dqd = grad_z[self.dof :]
        H_qdq = hess_z[self.dof :, : self.dof]
        H_qdqd = hess_z[self.dof :, self.dof :]
        return L_val, dL_dq, dL_dqd, H_qdq, H_qdqd

    def forward_dynamics(self, z_batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Batched computation of predicted accelerations q_ddot, L, and learned Hamiltonian H."""
        L_vals, dL_dq, dL_dqd, H_qdq, H_qdqd = torch.func.vmap(self._single_el_terms)(z_batch)
        q_dot = z_batch[:, self.dof :]

        eye = torch.eye(self.dof, dtype=z_batch.dtype, device=z_batch.device).unsqueeze(0)
        M_reg = H_qdqd + self.damping_eps * eye
        rhs = dL_dq - torch.bmm(H_qdq, q_dot.unsqueeze(-1)).squeeze(-1)
        q_ddot = torch.linalg.solve(M_reg, rhs.unsqueeze(-1)).squeeze(-1)

        hamiltonian = torch.sum(q_dot * dL_dqd, dim=-1) - L_vals
        return {
            "q_ddot": q_ddot,
            "lagrangian": L_vals,
            "hamiltonian": hamiltonian,
            "dL_dq": dL_dq,
            "H_qdq": H_qdq,
            "H_qdqd": H_qdqd,
        }


def _generate_multi_ic_dataset(
    system_id: str,
    parameters: dict[str, float],
    n_trajectories: int,
    t_end: float,
    dt: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Generate diverse multi-trajectory training samples (z, q_ddot, traj_ids)."""
    spec = get_system_spec(system_id)
    rng = np.random.default_rng(seed)
    base_ic = default_initial_conditions(system_id)

    coord_names = [c.name for c in spec.coordinates]
    vel_names = [c.vel_name for c in spec.coordinates]
    acc_names = [c.acc_name for c in spec.coordinates]

    z_chunks: list[np.ndarray] = []
    acc_chunks: list[np.ndarray] = []
    traj_id_chunks: list[np.ndarray] = []

    for idx in range(n_trajectories):
        ic = dict(base_ic)
        if system_id == "simple_pendulum":
            ic["theta"] = float(rng.uniform(-1.3, 1.3))
            ic["omega"] = float(rng.uniform(-1.5, 1.5))
        elif system_id == "double_pendulum":
            ic["theta1"] = float(rng.uniform(-1.1, 1.1))
            ic["theta2"] = float(rng.uniform(-1.1, 1.1))
            ic["omega1"] = float(rng.uniform(-0.8, 0.8))
            ic["omega2"] = float(rng.uniform(-0.8, 0.8))
        elif system_id == "spring_mass":
            ic["x"] = float(rng.uniform(-1.5, 1.5))
            ic["vx"] = float(rng.uniform(-2.5, 2.5))
        elif system_id == "projectile":
            ic["x"] = 0.0
            ic["y"] = float(rng.uniform(0.0, 2.0))
            ic["vx"] = float(rng.uniform(5.0, 15.0))
            ic["vy"] = float(rng.uniform(6.0, 18.0))
        elif system_id == "rotating_rigid_body":
            ic["theta"] = float(rng.uniform(-1.0, 1.0))
            ic["omega"] = float(rng.uniform(1.0, 6.0))

        sim = run_simulation(
            system_id=system_id,
            parameters=parameters,
            initial_conditions=ic,
            t_end=t_end,
            dt=dt,
            integrator="dop853",
        )
        # Subsample points per trajectory for fast training speed
        stride = max(1, len(sim["time"]) // 28)
        q_mat = np.column_stack([np.asarray(sim["states"][c], dtype=float)[::stride] for c in coord_names])
        v_mat = np.column_stack([np.asarray(sim["states"][v], dtype=float)[::stride] for v in vel_names])
        a_mat = np.column_stack([np.asarray(sim["accelerations"][a], dtype=float)[::stride] for a in acc_names])

        z_chunks.append(np.hstack([q_mat, v_mat]))
        acc_chunks.append(a_mat)
        traj_id_chunks.append(np.full(len(q_mat), idx, dtype=int))

    return (
        np.vstack(z_chunks),
        np.vstack(acc_chunks),
        np.concatenate(traj_id_chunks),
        coord_names,
        vel_names,
    )


def train_and_evaluate_lnn(
    system_id: str = "simple_pendulum",
    parameters: dict[str, float] | None = None,
    epochs: int = 200,
    hidden_dim: int = 64,
    learning_rate: float = 1e-2,
    w_data: float = 1.0,
    w_physics: float = 0.05,
    w_conservation: float = 0.02,
    n_trajectories: int = 6,
    t_end: float = 4.0,
    dt: float = 0.02,
    unseen_initial_conditions: dict[str, float] | None = None,
    seed: int = 42,
    observed_t: list[float] | None = None,
    observed_states: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Train a Lagrangian Neural Network and evaluate on unseen test trajectories."""
    if system_id not in SUPPORTED_LNN_SYSTEMS:
        raise ValueError(
            f"System '{system_id}' is non-autonomous or non-Lagrangian; supported conservative/autonomous LNN systems: {SUPPORTED_LNN_SYSTEMS}."
        )

    spec = get_system_spec(system_id)
    params = dict(default_parameters(system_id))
    if parameters:
        params.update({k: float(v) for k, v in parameters.items() if k in params})
    # Ensure conservative setting when learning an autonomous time-invariant Lagrangian L(q, q_dot)
    for damp_key in ("b", "c", "c_drag", "b_rot"):
        if damp_key in params:
            params[damp_key] = 0.0
    if "tau" in params:
        params["tau"] = 0.0

    torch.manual_seed(seed)
    np.random.seed(seed)

    using_observed_dataset = bool(observed_t and observed_states)
    if using_observed_dataset:
        t_obs_arr = np.asarray(observed_t, dtype=float)
        coord_names = [c.name for c in spec.coordinates if c.name in observed_states]  # type: ignore[arg-type]
        if len(coord_names) != spec.dof:
            raise ValueError(
                f"Observed dataset must provide generalized coordinates {[c.name for c in spec.coordinates]} for '{system_id}'."
            )
        vel_names = [c.vel_name for c in spec.coordinates]
        q_raw = np.column_stack([np.asarray(observed_states[c], dtype=float) for c in coord_names])  # type: ignore[index]
        has_v = all(v in observed_states for v in vel_names)  # type: ignore[operator]
        v_raw = (
            np.column_stack([np.asarray(observed_states[v], dtype=float) for v in vel_names])  # type: ignore[index]
            if has_v
            else None
        )
        sm = adaptive_savgol_smooth_and_diff(t_obs_arr, q_raw, V_obs=v_raw, enable_physical_time=True)
        trim = sm["trim"]
        sl = slice(trim, len(t_obs_arr) - trim) if len(t_obs_arr) - 2 * trim >= 12 else slice(None)
        q_mat = sm["Q_smooth"][sl]
        v_mat = sm["V_smooth"][sl]
        acc_np = sm["Q_ddot"][sl]
        z_np = np.hstack([q_mat, v_mat])
        eff_n_traj = 1
        traj_ids_np = np.zeros(len(z_np), dtype=int)
    else:
        z_np, acc_np, traj_ids_np, coord_names, vel_names = _generate_multi_ic_dataset(
            system_id=system_id,
            parameters=params,
            n_trajectories=n_trajectories,
            t_end=t_end,
            dt=dt,
            seed=seed,
        )
        eff_n_traj = n_trajectories

    z_tensor = torch.tensor(z_np, dtype=torch.float32)
    acc_tensor = torch.tensor(acc_np, dtype=torch.float32)
    traj_ids_tensor = torch.tensor(traj_ids_np, dtype=torch.long)

    engine = LagrangianNeuralNetworkEngine(dof=spec.dof, hidden_dim=hidden_dim, num_layers=3)
    optimizer = torch.optim.Adam(engine.model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(epochs * 0.65), int(epochs * 0.85)],
        gamma=0.35,
    )

    loss_history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        out = engine.forward_dynamics(z_tensor)

        # 1. Data Loss: acceleration supervision MSE(q_ddot_pred, q_ddot_true)
        loss_data = torch.mean((out["q_ddot"] - acc_tensor) ** 2)

        # 2. Physics Residual Loss: normalized Euler-Lagrange PDE residual M*q_ddot_true + C*q_dot - dL/dq
        q_dot = z_tensor[:, spec.dof :]
        el_lhs = (
            torch.bmm(out["H_qdqd"], acc_tensor.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(out["H_qdq"], q_dot.unsqueeze(-1)).squeeze(-1)
            - out["dL_dq"]
        )
        m_scale = torch.clamp(torch.mean(torch.abs(out["H_qdqd"]).detach()), min=0.5)
        loss_physics = torch.mean((el_lhs / m_scale) ** 2)

        # 3. Conservation Loss: Intra-trajectory variance of learned Hamiltonian H_theta
        loss_cons = torch.tensor(0.0, dtype=torch.float32)
        for tid in range(eff_n_traj):
            mask = traj_ids_tensor == tid
            if torch.sum(mask) > 1:
                h_traj = out["hamiltonian"][mask]
                loss_cons = loss_cons + torch.var(h_traj, unbiased=False)
        loss_cons = loss_cons / max(1, eff_n_traj)

        # Warm up physics/conservation penalties cleanly
        phys_ramp = min(1.0, max(0.0, (epoch - 0.25 * epochs) / max(1.0, 0.25 * epochs)))
        total_loss = (
            w_data * loss_data
            + (w_physics * phys_ramp) * loss_physics
            + (w_conservation * phys_ramp) * loss_cons
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(engine.model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            loss_history.append({
                "epoch": epoch,
                "total_loss": float(total_loss.item()),
                "data_loss": float(loss_data.item()),
                "physics_residual_loss": float(loss_physics.item()),
                "conservation_loss": float(loss_cons.item()),
            })

    # Evaluate on unseen initial condition rollout
    unseen_ic = dict(default_initial_conditions(system_id))
    if unseen_initial_conditions:
        unseen_ic.update({k: float(v) for k, v in unseen_initial_conditions.items() if k in unseen_ic})
    else:
        if system_id == "simple_pendulum":
            unseen_ic = {"theta": 0.65, "omega": 0.3}
        elif system_id == "spring_mass":
            unseen_ic = {"x": 0.9, "vx": 0.8}
        elif system_id == "double_pendulum":
            unseen_ic = {"theta1": 0.7, "theta2": -0.5, "omega1": 0.1, "omega2": -0.1}
        elif system_id == "projectile":
            unseen_ic = {"x": 0.0, "y": 1.0, "vx": 10.0, "vy": 12.0}

    test_duration = min(4.0, t_end)
    test_dt = 0.02
    gt_sim = run_simulation(
        system_id=system_id,
        parameters=params,
        initial_conditions=unseen_ic,
        t_end=test_duration,
        dt=test_dt,
        integrator="dop853",
    )
    t_test = np.asarray(gt_sim["time"], dtype=float)
    y0_test = np.concatenate([
        [unseen_ic[c] for c in coord_names],
        [unseen_ic[v] for v in vel_names],
    ])

    def lnn_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        z_in = torch.tensor(y.reshape(1, -1), dtype=torch.float32)
        with torch.enable_grad():
            res = engine.forward_dynamics(z_in)
            acc_pred = res["q_ddot"].detach().numpy()[0]
        return np.concatenate([y[spec.dof :], np.clip(acc_pred, -1e4, 1e4)])

    # Deterministic fixed-step RK4 rollout (prevents adaptive solver hang on non-stiff/neural surfaces)
    lnn_states = np.zeros((len(t_test), len(y0_test)), dtype=float)
    lnn_states[0] = y0_test
    y_curr = y0_test.copy()
    rollout_ok = True
    for i in range(len(t_test) - 1):
        ti = float(t_test[i])
        h = float(t_test[i + 1] - t_test[i])
        k1 = lnn_rhs(ti, y_curr)
        k2 = lnn_rhs(ti + 0.5 * h, y_curr + 0.5 * h * k1)
        k3 = lnn_rhs(ti + 0.5 * h, y_curr + 0.5 * h * k2)
        k4 = lnn_rhs(ti + h, y_curr + h * k3)
        y_curr = y_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(y_curr)) or np.max(np.abs(y_curr)) > 1e3:
            rollout_ok = False
            break
        lnn_states[i + 1] = y_curr

    gt_states = np.column_stack(
        [np.asarray(gt_sim["states"][k], dtype=float) for k in (coord_names + vel_names)]
    )
    test_rmse = float(np.sqrt(np.mean((lnn_states - gt_states) ** 2))) if rollout_ok else float("inf")
    coord_rmse = float(np.sqrt(np.mean((lnn_states[:, : spec.dof] - gt_states[:, : spec.dof]) ** 2))) if rollout_ok else float("inf")

    # Compute learned Hamiltonian H_theta along the predicted rollout
    z_roll = torch.tensor(lnn_states, dtype=torch.float32)
    h_pred = engine.forward_dynamics(z_roll)["hamiltonian"].detach().numpy()
    h_drift = float(np.max(np.abs(h_pred - h_pred[0]))) if rollout_ok else float("inf")
    h_rel_drift = float(h_drift / max(abs(float(h_pred[0])), 1e-6)) if rollout_ok else float("inf")

    # Also compute analytical reference if available
    ana_series = gt_sim["analytical_comparison"]["series"] if gt_sim["analytical_comparison"].get("available") else None

    state_keys = coord_names + vel_names
    return {
        "method": "Lagrangian Neural Network (LNN)",
        "system_id": system_id,
        "system_name": spec.name,
        "data_source": "observed_video_or_dataset" if using_observed_dataset else "synthetic_multi_ic_simulation",
        "training_samples": int(len(z_np)),
        "conservative_parameters_used": params,
        "architecture": {
            "dof": spec.dof,
            "input_dim": 2 * spec.dof,
            "hidden_dim": hidden_dim,
            "activation": "Softplus",
            "total_trainable_params": sum(p.numel() for p in engine.model.parameters()),
            "euler_lagrange_autograd": "torch.func.vmap(grad + hessian)",
        },
        "loss_configuration": {
            "w_data": w_data,
            "w_physics": w_physics,
            "w_conservation": w_conservation,
            "explanations": {
                "data_loss": "MSE(q_ddot_LNN, q_ddot_true) supervises exact generalized accelerations inferred from Euler-Lagrange inversion.",
                "physics_residual_loss": "MSE(H_qdqd * q_ddot_true + H_qdq * q_dot - dL/dq) enforces the Euler-Lagrange PDE residual directly without matrix inversion error.",
                "conservation_loss": "Mean intra-trajectory variance Var(H_theta) encourages time-translation invariance (conserved learned Hamiltonian H = q_dot . dL/dq_dot - L).",
            },
        },
        "training_history": loss_history,
        "metrics": {
            "final_total_loss": loss_history[-1]["total_loss"],
            "final_data_loss": loss_history[-1]["data_loss"],
            "final_physics_residual_loss": loss_history[-1]["physics_residual_loss"],
            "final_conservation_loss": loss_history[-1]["conservation_loss"],
            "unseen_ic_rollout_ok": rollout_ok,
            "unseen_ic_full_state_rmse": test_rmse if math.isfinite(test_rmse) else None,
            "unseen_ic_coordinate_rmse": coord_rmse if math.isfinite(coord_rmse) else None,
            "learned_hamiltonian_max_drift": h_drift if math.isfinite(h_drift) else None,
            "learned_hamiltonian_rel_drift": h_rel_drift if math.isfinite(h_rel_drift) else None,
        },
        "unseen_evaluation": {
            "initial_conditions": unseen_ic,
            "time": t_test.tolist(),
            "ground_truth": {k: gt_states[:, i].tolist() for i, k in enumerate(state_keys)},
            "lnn_prediction": {k: lnn_states[:, i].tolist() for i, k in enumerate(state_keys)},
            "analytical_reference": ana_series,
            "learned_hamiltonian": h_pred.tolist(),
        },
    }
