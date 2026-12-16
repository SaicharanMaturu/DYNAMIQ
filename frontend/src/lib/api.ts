"use client";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface ParameterSpec {
  name: string;
  label: string;
  symbol_latex: string;
  unit: string;
  default: number;
  min: number;
  max: number;
  description: string;
}

export interface CoordinateSpec {
  name: string;
  vel_name: string;
  acc_name: string;
  symbol_latex: string;
  vel_latex: string;
  acc_latex: string;
  unit: string;
  default_pos: number;
  default_vel: number;
  description: string;
}

export interface SystemSpec {
  id: string;
  name: string;
  subtitle: string;
  description: string;
  domains: string[];
  dof: number;
  coordinates: CoordinateSpec[];
  parameters: ParameterSpec[];
  has_analytical_solution: boolean;
  analytical_note: string;
  assumptions: string[];
  default_duration: number;
  default_dt: number;
  supports_3d_euler: boolean;
}

export interface PhysicsDomain {
  id: string;
  name: string;
  summary: string;
  key_quantities: string[];
  systems: string[];
}

export async function apiRequest<T = any>(
  path: string,
  options?: RequestInit
): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      ...(options?.body instanceof FormData
        ? {}
        : { "Content-Type": "application/json" }),
      ...(options?.headers || {}),
    },
  });
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `HTTP ${res.status} error calling ${path}`);
  }
  return data as T;
}

export function getDefaultParams(spec: SystemSpec): Record<string, number> {
  const out: Record<string, number> = {};
  for (const p of spec.parameters) {
    out[p.name] = p.default;
  }
  return out;
}

export function getDefaultICs(spec: SystemSpec): Record<string, number> {
  const out: Record<string, number> = {};
  for (const c of spec.coordinates) {
    out[c.name] = c.default_pos;
    if (!spec.supports_3d_euler) {
      out[c.vel_name] = c.default_vel;
    }
  }
  return out;
}

export const VISION_HANDOFF_KEY = "dynamiq_vision_handoff_v1";

export interface VisualDerivationStep {
  step: number;
  title: string;
  previous_latex: string;
  operation: string;
  result_latex: string;
  plain_english: string;
  physical_interpretation: string;
  highlighted_variables: string[];
  animation_focus: string;
}

export function visionFrameUrl(
  videoId: string,
  frameIdx: number,
  showOverlay = true,
  fmt: "png" | "jpg" = "png"
): string {
  return `${API_BASE_URL}/api/vision/frame/${encodeURIComponent(videoId)}/${frameIdx}?show_overlay=${showOverlay ? "true" : "false"}&fmt=${fmt}`;
}

export function visionVideoUrl(videoId: string): string {
  return `${API_BASE_URL}/api/vision/video/${encodeURIComponent(videoId)}`;
}

export function visionCsvUrl(videoId: string): string {
  return `${API_BASE_URL}/api/vision/export-csv/${encodeURIComponent(videoId)}`;
}

const LS_EXPERIMENTS_KEY = "dynamiq_local_experiments_v1";
const LS_DATASETS_KEY = "dynamiq_local_datasets_v1";
const LS_RUNS_KEY = "dynamiq_local_runs_v1";
const LS_REPORTS_KEY = "dynamiq_local_reports_v1";

function readLocalList<T = any>(key: string): T[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(key);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeLocalList(key: string, items: any[], maxItems = 40): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(items.slice(0, maxItems)));
  } catch {
    // ignore storage quota errors
  }
}

export function saveLocalExperiment(exp: any, markdownReport?: string): void {
  if (!exp?.id) return;
  const list = readLocalList(LS_EXPERIMENTS_KEY).filter((x: any) => x.id !== exp.id);
  list.unshift({
    id: exp.id,
    title: exp.title,
    system_id: exp.system_id,
    validation_status: exp.validation_status,
    created_at: exp.created_at || new Date().toISOString(),
  });
  writeLocalList(LS_EXPERIMENTS_KEY, list);
  if (markdownReport && typeof window !== "undefined") {
    try {
      const repMap = JSON.parse(window.localStorage.getItem(LS_REPORTS_KEY) || "{}");
      repMap[exp.id] = { experiment_id: exp.id, markdown_report: markdownReport };
      window.localStorage.setItem(LS_REPORTS_KEY, JSON.stringify(repMap));
    } catch {
      // ignore quota errors
    }
  }
}

export function deleteLocalExperiment(id: string): void {
  if (typeof window === "undefined") return;
  writeLocalList(
    LS_EXPERIMENTS_KEY,
    readLocalList(LS_EXPERIMENTS_KEY).filter((x: any) => x.id !== id)
  );
  try {
    const repMap = JSON.parse(window.localStorage.getItem(LS_REPORTS_KEY) || "{}");
    delete repMap[id];
    window.localStorage.setItem(LS_REPORTS_KEY, JSON.stringify(repMap));
  } catch {
    // ignore
  }
}

export function getLocalExperimentReport(id: string): { experiment_id: string; markdown_report: string } | null {
  if (typeof window === "undefined") return null;
  try {
    const repMap = JSON.parse(window.localStorage.getItem(LS_REPORTS_KEY) || "{}");
    return repMap[id] || null;
  } catch {
    return null;
  }
}

export function mergeLocalExperiments(remote: any[]): any[] {
  const map = new Map<string, any>();
  for (const r of remote || []) map.set(r.id, r);
  for (const l of readLocalList(LS_EXPERIMENTS_KEY)) {
    if (!map.has(l.id)) map.set(l.id, l);
  }
  return Array.from(map.values()).sort(
    (a, b) => new Date(b.created_at || 0).getTime() - new Date(a.created_at || 0).getTime()
  );
}

export function saveLocalDataset(ds: any): void {
  if (!ds?.id) return;
  const list = readLocalList(LS_DATASETS_KEY).filter((x: any) => x.id !== ds.id);
  list.unshift({
    id: ds.id,
    name: ds.name,
    source_type: ds.source_type || "vision",
    system_id: ds.system_id,
    row_count: ds.row_count || 0,
    columns: ds.columns || [],
    created_at: ds.created_at || new Date().toISOString(),
  });
  writeLocalList(LS_DATASETS_KEY, list);
}

export function mergeLocalDatasets(remote: any[]): any[] {
  const map = new Map<string, any>();
  for (const r of remote || []) map.set(r.id, r);
  for (const l of readLocalList(LS_DATASETS_KEY)) {
    if (!map.has(l.id)) map.set(l.id, l);
  }
  return Array.from(map.values());
}

export function saveLocalRun(run: any): void {
  if (!run?.id) return;
  const list = readLocalList(LS_RUNS_KEY).filter((x: any) => x.id !== run.id);
  list.unshift(run);
  writeLocalList(LS_RUNS_KEY, list);
}

export function mergeLocalRuns(remote: any[]): any[] {
  const map = new Map<string, any>();
  for (const r of remote || []) map.set(r.id, r);
  for (const l of readLocalList(LS_RUNS_KEY)) {
    if (!map.has(l.id)) map.set(l.id, l);
  }
  return Array.from(map.values());
}


export interface VisionHandoffPayload {
  video_id: string;
  system_id: string;
  dataset_id?: string | null;
  is_calibrated?: boolean;
  parameters?: Record<string, number> | null;
  initial_conditions?: Record<string, number> | null;
  motion_category?: string | null;
  pcamd_v2?: any;
  model_competition?: any;
  theory_experiment_ai_comparison?: any;
  experiment_understanding?: any;
  markdown_report?: string | null;
  created_at: string;
}

export function saveVisionHandoff(payload: Omit<VisionHandoffPayload, "created_at">): void {
  if (typeof window === "undefined") return;
  try {
    const full: VisionHandoffPayload = {
      ...payload,
      created_at: new Date().toISOString(),
    };
    window.localStorage.setItem(VISION_HANDOFF_KEY, JSON.stringify(full));
  } catch {
    // ignore storage errors
  }
}

export function peekVisionHandoff(): VisionHandoffPayload | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(VISION_HANDOFF_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as VisionHandoffPayload;
    return parsed && parsed.system_id ? parsed : null;
  } catch {
    return null;
  }
}

export function clearVisionHandoff(): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.removeItem(VISION_HANDOFF_KEY);
  } catch {
    // ignore storage errors
  }
}
