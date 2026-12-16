"use client";

import React, { useEffect, useState } from "react";
import { AlertTriangle, Brain, Play } from "lucide-react";
import { apiRequest, mergeLocalDatasets, peekVisionHandoff } from "@/lib/api";
import { MathBlock } from "@/components/MathBlock";
import { PlotlyChart } from "@/components/PlotlyChart";
import { ExplainWithAssistantButton } from "@/components/ExplainWithAssistantButton";

export default function DeepLearningLabPage() {
  const [systemId, setSystemId] = useState("simple_pendulum");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [epochs, setEpochs] = useState(140);
  const [hiddenDim, setHiddenDim] = useState(64);
  const [wData, setWData] = useState(1.0);
  const [wPhysics, setWPhysics] = useState(0.05);
  const [wConservation, setWConservation] = useState(0.02);

  const [res, setRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const trainLnn = async (sidOverride?: string, dsOverride?: string) => {
    setLoading(true);
    setError(null);
    const effSys = sidOverride ?? systemId;
    const effDs = dsOverride !== undefined ? dsOverride : datasetId;
    try {
      const data = await apiRequest("/api/deep-learning/lnn/train", {
        method: "POST",
        body: JSON.stringify({
          system_id: effSys,
          dataset_id: effDs || null,
          epochs,
          hidden_dim: hiddenDim,
          w_data: wData,
          w_physics: wPhysics,
          w_conservation: wConservation,
          n_trajectories: 5,
          t_end: 4.0,
          dt: 0.02,
          seed: 42,
        }),
      });
      setRes(data);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const sp = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
    const qSys = sp ? sp.get("system") : null;
    const qDs = sp ? sp.get("dataset") : null;
    const handoff = peekVisionHandoff();
    const validLnn = (id: string | null) =>
      id && ["simple_pendulum", "spring_mass", "double_pendulum", "projectile", "rotating_rigid_body"].includes(id);
    const effSys = validLnn(qSys) ? qSys! : validLnn(handoff?.system_id || null) ? handoff!.system_id : "simple_pendulum";
    const effDs = qDs || (handoff?.system_id === effSys ? handoff?.dataset_id || "" : "") || "";
    setSystemId(effSys);
    setDatasetId(effDs);
    apiRequest("/api/datasets")
      .then((d) => setDatasets(mergeLocalDatasets(d.datasets || [])))
      .catch(() => setDatasets(mergeLocalDatasets([])));
    void trainLnn(effSys, effDs);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const coordName = res?.unseen_evaluation ? Object.keys(res.unseen_evaluation.ground_truth)[0] : "theta";
  const velName = res?.unseen_evaluation ? Object.keys(res.unseen_evaluation.ground_truth)[1] : "omega";

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Brain className="h-5 w-5 text-violet-400" />
            Deep Learning Lab — Lagrangian Neural Network (PyTorch)
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Learns scalar Lagrangian <MathBlock latex="L_\theta(q, \dot{q})" display={false} /> and derives accelerations via automatic Hessian inversion of the Euler-Lagrange equation.
          </p>
        </div>
        {res && (
          <ExplainWithAssistantButton
            systemId={systemId}
            question={`Explain how L_theta predicts dynamics via Euler-Lagrange autograd, interpret its 3 loss components, and discuss whether unseen generalization succeeded.`}
            contextPayload={{ deep_learning: res }}
          />
        )}
      </div>

      {/* Scientific Architecture Diagram (SVG + Math) */}
      <div className="sci-panel p-4 space-y-3">
        <div className="text-xs font-semibold uppercase tracking-wider text-violet-300">
          Lagrangian Neural Network Autograd Architecture
        </div>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <div className="sci-subsurface border-cyan-500/30 p-3 space-y-1">
            <div className="font-semibold text-white">Inputs <MathBlock latex="(q, \dot{q})" display={false} /></div>
            <div className="text-[11px] text-slate-400">
              Generalized coordinate + velocity state <MathBlock latex={`\\mathbf{z} \\in \\mathbb{R}^{${res?.architecture?.input_dim || 2}}`} display={false} />
            </div>
          </div>
          <div className="sci-subsurface border-violet-500/30 p-3 space-y-1">
            <div className="font-semibold text-white">MLP <MathBlock latex="\mathcal{L}_\theta" display={false} /> ({hiddenDim}×2 Softplus)</div>
            <div className="text-[11px] text-slate-400">
              <MathBlock latex="C^\infty" display={false} /> smooth network predicting scalar Lagrangian ({res?.architecture?.total_trainable_params || "—"} params)
            </div>
          </div>
          <div className="sci-subsurface border-emerald-500/30 p-3 space-y-1">
            <div className="font-semibold text-white">Exact Autograd Hessian</div>
            <div className="text-[11px] text-slate-400">
              <code>torch.func</code> computes <MathBlock latex="\nabla_q \mathcal{L},\; H_{q,\dot{q}},\; H_{\dot{q},\dot{q}}" display={false} />
            </div>
          </div>
          <div className="sci-subsurface border-amber-500/30 p-3 space-y-1">
            <div className="font-semibold text-white">Euler-Lagrange Inversion</div>
            <div className="text-[11px] text-slate-400">
              <MathBlock latex="\ddot{q} = H_{\dot{q},\dot{q}}^{-1}(\nabla_q \mathcal{L} - H_{q,\dot{q}}\dot{q})" display={false} /> + RK4 rollout
            </div>
          </div>
        </div>

        <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <strong>Scientific Caveat:</strong> Low training MSE does not automatically prove physical invariance. Always verify Euler-Lagrange PDE residuals, Hamiltonian drift <MathBlock latex="\Delta H_\theta" display={false} />, and closed-loop trajectory errors on <strong>unseen initial conditions</strong>.
          </div>
        </div>
      </div>

      {/* Controls */}
      <div className="sci-panel p-4 flex flex-wrap items-end gap-3">
        <div className="min-w-[180px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">Conservative System</label>
          <select value={systemId} onChange={(e) => setSystemId(e.target.value)} className="sci-input w-full text-xs">
            <option value="simple_pendulum">Simple Pendulum</option>
            <option value="spring_mass">Spring-Mass System</option>
            <option value="double_pendulum">Double Pendulum (Coupled 2-DoF)</option>
            <option value="projectile">Projectile Motion</option>
            <option value="rotating_rigid_body">Rotating Rigid Body</option>
          </select>
        </div>
        <div className="min-w-[190px] flex-1">
          <label className="block text-[11px] text-slate-400 mb-1">Training Source (Video / Multi-IC)</label>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className="sci-input w-full text-xs">
            <option value="">Multi-IC Conservative Sim</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name} ({d.source_type})</option>
            ))}
          </select>
        </div>
        <div className="w-24">
          <label className="block text-[11px] text-slate-400 mb-1">Epochs</label>
          <input type="number" min={20} max={400} step={20} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
        </div>
        <div className="w-24">
          <label className="block text-[11px] text-slate-400 mb-1">Hidden Dim</label>
          <input type="number" min={16} max={128} step={16} value={hiddenDim} onChange={(e) => setHiddenDim(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
        </div>
        <div className="w-24">
          <label className="block text-[11px] text-slate-400 mb-1">w_data</label>
          <input type="number" step="0.1" value={wData} onChange={(e) => setWData(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
        </div>
        <div className="w-24">
          <label className="block text-[11px] text-slate-400 mb-1">w_physics</label>
          <input type="number" step="0.01" value={wPhysics} onChange={(e) => setWPhysics(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
        </div>
        <div className="w-24">
          <label className="block text-[11px] text-slate-400 mb-1">w_conserv.</label>
          <input type="number" step="0.01" value={wConservation} onChange={(e) => setWConservation(Number(e.target.value))} className="sci-input w-full text-xs font-mono" />
        </div>
        <button onClick={() => trainLnn()} disabled={loading} className="sci-btn-primary">
          <Play className="h-3.5 w-3.5" />
          {loading ? "Training PyTorch LNN..." : "Train & Evaluate LNN"}
        </button>
      </div>

      {error && (
        <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">{error}</div>
      )}

      {res && (
        <div className="space-y-4">
          {/* Metric Summary Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            {[
              { label: "Final Total Loss", val: Number(res.metrics.final_total_loss).toExponential(2), color: "text-white" },
              { label: "Physics PDE Residual", val: Number(res.metrics.final_physics_residual_loss).toExponential(2), color: "text-violet-300" },
              { label: "Unseen Coordinate RMSE", val: res.metrics.unseen_ic_coordinate_rmse ? Number(res.metrics.unseen_ic_coordinate_rmse).toExponential(2) : "Failed", color: "text-emerald-300" },
              { label: "Unseen Full-State RMSE", val: res.metrics.unseen_ic_full_state_rmse ? Number(res.metrics.unseen_ic_full_state_rmse).toExponential(2) : "Failed", color: "text-cyan-300" },
              { label: "Learned Hamiltonian Drift", val: res.metrics.learned_hamiltonian_rel_drift ? Number(res.metrics.learned_hamiltonian_rel_drift).toExponential(2) : "N/A", color: "text-amber-300" },
            ].map((m) => (
              <div key={m.label} className="sci-panel p-3">
                <div className="text-[11px] text-slate-400">{m.label}</div>
                <div className={`text-base font-mono font-bold mt-1 ${m.color}`}>{m.val}</div>
              </div>
            ))}
          </div>

          {/* Loss component explanations */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            {Object.entries(res.loss_configuration.explanations || {}).map(([k, desc]: any) => (
              <div key={k} className="sci-panel p-3 space-y-1">
                <div className="font-mono font-semibold text-cyan-300">{k.replace(/_/g, " ").toUpperCase()}</div>
                <p className="text-slate-400 leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>

          {/* Plots */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="sci-panel p-3">
              <PlotlyChart
                title="Physics-Informed Training Loss Components (Log Scale)"
                xLabel="Epoch"
                yLabel="Loss"
                yLog
                height={270}
                traces={[
                  { x: res.training_history.map((h: any) => h.epoch), y: res.training_history.map((h: any) => Math.max(h.total_loss, 1e-10)), name: "Total Loss", line: { color: "#ffffff", width: 2 } },
                  { x: res.training_history.map((h: any) => h.epoch), y: res.training_history.map((h: any) => Math.max(h.data_loss, 1e-10)), name: "Data Loss", line: { color: "#22d3ee", width: 1.8 } },
                  { x: res.training_history.map((h: any) => h.epoch), y: res.training_history.map((h: any) => Math.max(h.physics_residual_loss, 1e-10)), name: "Euler-Lagrange Residual", line: { color: "#a78bfa", width: 1.8 } },
                  { x: res.training_history.map((h: any) => h.epoch), y: res.training_history.map((h: any) => Math.max(h.conservation_loss, 1e-10)), name: "Hamiltonian Conservation", line: { color: "#10b981", width: 1.5, dash: "dot" } },
                ]}
              />
            </div>

            <div className="sci-panel p-3">
              <PlotlyChart
                title={`Unseen Initial Condition Prediction (${coordName})`}
                xLabel="Time (s)"
                yLabel={coordName}
                height={270}
                traces={[
                  { x: res.unseen_evaluation.time, y: res.unseen_evaluation.ground_truth[coordName], name: "DOP853 Ground Truth", line: { color: "#22d3ee", width: 2.2 } },
                  { x: res.unseen_evaluation.time, y: res.unseen_evaluation.lnn_prediction[coordName], name: "LNN Predicted Rollout", line: { color: "#10b981", width: 2, dash: "dash" } },
                ]}
              />
            </div>

            <div className="sci-panel p-3">
              <PlotlyChart
                title={`Unseen Phase Space Comparison (${coordName} vs ${velName})`}
                xLabel={coordName}
                yLabel={velName}
                height={260}
                traces={[
                  { x: res.unseen_evaluation.ground_truth[coordName], y: res.unseen_evaluation.ground_truth[velName], name: "True Phase Orbit", line: { color: "#22d3ee", width: 2 } },
                  { x: res.unseen_evaluation.lnn_prediction[coordName], y: res.unseen_evaluation.lnn_prediction[velName], name: "LNN Phase Orbit", line: { color: "#a78bfa", width: 2, dash: "dash" } },
                ]}
              />
            </div>

            <div className="sci-panel p-3">
              <PlotlyChart
                title="Learned Hamiltonian H_theta(t) Conservation Audit"
                xLabel="Time (s)"
                yLabel="Learned Hamiltonian"
                height={260}
                traces={[
                  { x: res.unseen_evaluation.time, y: res.unseen_evaluation.learned_hamiltonian, name: "H_theta(t)", line: { color: "#f59e0b", width: 2 } },
                ]}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
