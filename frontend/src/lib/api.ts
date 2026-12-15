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
