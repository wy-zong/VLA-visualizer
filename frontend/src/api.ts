import type { DatasetOpenRequest, DatasetOpenResponse, InferenceRequest, InferenceResponse, ModelSpec, ModelStatus } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8001";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${text}`);
  }
  return response.json() as Promise<T>;
}

export function getModelStatus(): Promise<ModelStatus> {
  return request<ModelStatus>("/models/status");
}

export function loadModel(spec: ModelSpec): Promise<ModelStatus> {
  return request<ModelStatus>("/models/load", {
    method: "POST",
    body: JSON.stringify(spec),
  });
}

export function openDataset(body: DatasetOpenRequest): Promise<DatasetOpenResponse> {
  return request<DatasetOpenResponse>("/inputs/dataset/open", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function startLive(body: { camera_indices: Record<string, number>; default_task: string; state_schema: string[] }) {
  return request<{ started: boolean; cameras: string[]; message?: string }>("/inputs/live/start", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runInference(body: InferenceRequest): Promise<InferenceResponse> {
  return request<InferenceResponse>("/inference/step", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function getBackendLogs(lines = 200): Promise<{ lines: string[] }> {
  return request<{ lines: string[] }>(`/logs/backend?lines=${lines}`);
}

export function websocketUrl(): string {
  const url = new URL(API_BASE);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.pathname = "/ws";
  return url.toString();
}
