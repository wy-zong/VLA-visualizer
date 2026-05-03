export type PolicyType = "pi0" | "pi05" | "smolvla";
export type InputMode = "manual" | "dataset" | "live";
export type RuntimeMode = "lerobot" | "fake";

export interface ModelSpec {
  policy_type: PolicyType;
  runtime_mode: RuntimeMode;
  checkpoint?: string | null;
  lora_adapter?: string | null;
  device: string;
  dtype: "auto" | "float32" | "float16" | "bfloat16";
  camera_map: Record<string, string>;
  state_schema: string[];
  action_schema: string[];
  merge_lora: boolean;
}

export interface EnvCheck {
  name: string;
  ok: boolean;
  version?: string | null;
  detail?: string | null;
}

export interface LoraMetadata {
  source?: string | null;
  detected: boolean;
  rank?: number | null;
  target_modules: string[];
  base_model_name_or_path?: string | null;
  merged: boolean;
  error?: string | null;
}

export interface ModelStatus {
  loaded: boolean;
  active_model?: ModelSpec | null;
  resolved_checkpoint?: string | null;
  lora: LoraMetadata;
  environment: EnvCheck[];
  error?: string | null;
}

export interface DatasetOpenRequest {
  repo_id?: string;
  root?: string;
  episodes?: number[];
  episode_index?: number | null;
  revision?: string;
  download_videos?: boolean;
  video_backend?: string;
  force_cache_sync?: boolean;
  task?: string;
}

export interface DatasetOpenResponse {
  opened: boolean;
  source: string;
  repo_id?: string | null;
  root?: string | null;
  rows?: number | null;
  features: Record<string, unknown>;
  camera_keys: string[];
  video_keys: string[];
  state_shape?: number[] | null;
  action_shape?: number[] | null;
  fps?: number | null;
  episode_count?: number | null;
  task_count?: number | null;
  tasks: string[];
  message?: string | null;
}

export interface Contribution {
  key: string;
  percent: number;
  delta: number;
  available: boolean;
  reason?: string | null;
}

export interface AttributionResult {
  cameras: Contribution[];
  modalities: Contribution[];
  metric: string;
}

export interface AttentionLayer {
  layer: string;
  head: string;
  camera?: string | null;
  heatmap: number[][];
  score: number;
}

export interface ImagePreview {
  camera: string;
  data_url: string;
  width: number;
  height: number;
  shape: number[];
  source?: string | null;
}

export interface InferenceRequest {
  session_id?: string | null;
  input_mode: InputMode;
  step_index?: number | null;
  language_instruction: string;
  state: number[];
  frames: Record<string, string>;
  run_attribution: boolean;
  capture_attention: boolean;
  seed: number;
}

export interface InferenceResponse {
  session_id: string;
  step_index: number;
  policy_type: string;
  action_chunk: number[][];
  action_schema: string[];
  attribution?: AttributionResult | null;
  attention_summary: AttentionLayer[];
  image_previews: ImagePreview[];
  trace_path: string;
  timings_ms: Record<string, number>;
  warnings: string[];
}

export interface WebSocketEvent {
  type: string;
  payload: Record<string, unknown>;
}
