from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


PolicyType = Literal["pi0", "pi05", "smolvla"]
DType = Literal["auto", "float32", "float16", "bfloat16"]
RuntimeMode = Literal["lerobot", "fake"]


class InputMode(str, Enum):
    dataset = "dataset"
    live = "live"
    manual = "manual"


class ModelSpec(BaseModel):
    policy_type: PolicyType
    runtime_mode: RuntimeMode = "lerobot"
    checkpoint: str | None = None
    lora_adapter: str | None = None
    device: str = "auto"
    dtype: DType = "auto"
    camera_map: dict[str, str] = Field(default_factory=dict)
    state_schema: list[str] = Field(default_factory=list)
    action_schema: list[str] = Field(default_factory=list)
    merge_lora: bool = False


class LoraMetadata(BaseModel):
    source: str | None = None
    detected: bool = False
    rank: int | None = None
    target_modules: list[str] = Field(default_factory=list)
    base_model_name_or_path: str | None = None
    merged: bool = False
    error: str | None = None


class EnvCheck(BaseModel):
    name: str
    ok: bool
    version: str | None = None
    detail: str | None = None


class ModelRuntimeStatus(BaseModel):
    loaded: bool = False
    active_model: ModelSpec | None = None
    resolved_checkpoint: str | None = None
    lora: LoraMetadata = Field(default_factory=LoraMetadata)
    environment: list[EnvCheck] = Field(default_factory=list)
    error: str | None = None


class DatasetOpenRequest(BaseModel):
    repo_id: str | None = None
    root: str | None = None
    local_path: str | None = None
    episodes: list[int] | None = None
    episode_index: int | None = None
    revision: str | None = None
    download_videos: bool = True
    video_backend: str | None = None
    force_cache_sync: bool = False
    split: str = "train"
    task: str | None = None


class DatasetOpenResponse(BaseModel):
    opened: bool
    source: str
    repo_id: str | None = None
    root: str | None = None
    rows: int | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    camera_keys: list[str] = Field(default_factory=list)
    video_keys: list[str] = Field(default_factory=list)
    state_shape: list[int] | None = None
    action_shape: list[int] | None = None
    fps: int | None = None
    episode_count: int | None = None
    task_count: int | None = None
    tasks: list[str] = Field(default_factory=list)
    message: str | None = None


class LiveStartRequest(BaseModel):
    camera_indices: dict[str, int] = Field(default_factory=dict)
    default_task: str = ""
    state_schema: list[str] = Field(default_factory=list)


class LiveStartResponse(BaseModel):
    started: bool
    cameras: list[str] = Field(default_factory=list)
    message: str | None = None


class InferenceRequest(BaseModel):
    session_id: str | None = None
    input_mode: InputMode = InputMode.manual
    step_index: int | None = None
    language_instruction: str = ""
    state: list[float] | dict[str, float] = Field(default_factory=list)
    frames: dict[str, str] = Field(default_factory=dict)
    run_attribution: bool = True
    capture_attention: bool = True
    seed: int = 0


class Contribution(BaseModel):
    key: str
    percent: float
    delta: float
    available: bool = True
    reason: str | None = None


class AttributionResult(BaseModel):
    cameras: list[Contribution] = Field(default_factory=list)
    modalities: list[Contribution] = Field(default_factory=list)
    metric: str = "action_l2_delta"


class AttentionLayer(BaseModel):
    layer: str
    head: str = "mean"
    camera: str | None = None
    heatmap: list[list[float]] = Field(default_factory=list)
    score: float = 0.0


class ImagePreview(BaseModel):
    camera: str
    data_url: str
    width: int
    height: int
    shape: list[int] = Field(default_factory=list)
    source: str | None = None


class InferenceResponse(BaseModel):
    session_id: str
    step_index: int
    policy_type: str
    action_chunk: list[list[float]]
    action_schema: list[str] = Field(default_factory=list)
    attribution: AttributionResult | None = None
    attention_summary: list[AttentionLayer] = Field(default_factory=list)
    image_previews: list[ImagePreview] = Field(default_factory=list)
    trace_path: str
    timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class TraceStepResponse(BaseModel):
    session_id: str
    step_index: int
    data: dict[str, Any]


class AttentionResponse(BaseModel):
    session_id: str
    step_index: int
    layers: list[AttentionLayer]


class AttributionResponse(BaseModel):
    session_id: str
    step_index: int
    attribution: AttributionResult


class WebSocketEvent(BaseModel):
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
