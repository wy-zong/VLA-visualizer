from __future__ import annotations

import base64
import io
from time import perf_counter
from typing import Any, Callable

import numpy as np
from PIL import Image

from .attribution import compute_ablation_attribution
from .environment import check_environment, dependency_errors_for_real_models
from .inputs import DatasetManager, LiveManager
from .logging_utils import configure_logging
from .policies import Observation, PolicyAdapter, make_policy_adapter, observation_from_payload
from .schemas import (
    AttentionResponse,
    AttributionResponse,
    DatasetOpenRequest,
    DatasetOpenResponse,
    ImagePreview,
    InferenceRequest,
    InferenceResponse,
    InputMode,
    LiveStartRequest,
    LiveStartResponse,
    ModelRuntimeStatus,
    ModelSpec,
)
from .trace_store import TraceStore


EventCallback = Callable[[str, dict], None]
logger = configure_logging()
PREVIEW_MAX_SIZE = (360, 270)

POSE_PLACEHOLDER_SCHEMAS = {
    ("x", "y", "z", "roll", "pitch", "yaw"),
    ("x", "y", "z", "roll", "pitch", "yaw", "gripper"),
    ("x", "y", "z", "rx", "ry", "rz"),
    ("x", "y", "z", "rx", "ry", "rz", "gripper"),
}


def _generic_action_schema(action_dim: int) -> list[str]:
    return [f"action_{index}" for index in range(action_dim)]


def _is_pose_placeholder_schema(schema: list[str]) -> bool:
    return tuple(name.lower() for name in schema) in POSE_PLACEHOLDER_SCHEMAS


def _sanitized_model_spec(spec: ModelSpec) -> ModelSpec:
    if spec.runtime_mode == "lerobot" and _is_pose_placeholder_schema(spec.action_schema):
        return spec.model_copy(update={"action_schema": []})
    return spec


def _resolved_action_schema(spec: ModelSpec, action_dim: int) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    schema = list(spec.action_schema)

    if spec.runtime_mode == "lerobot" and _is_pose_placeholder_schema(schema):
        warnings.append(
            "Ignored placeholder pose action schema for real LeRobot inference; displaying generic action dimensions."
        )
        return _generic_action_schema(action_dim), warnings

    if len(schema) == action_dim:
        return schema, warnings

    if schema:
        warnings.append(
            f"Action schema length ({len(schema)}) does not match model output dimension ({action_dim}); "
            "displaying generic action dimensions."
        )
    return _generic_action_schema(action_dim), warnings


def _preview_array(frame: Any) -> tuple[np.ndarray, list[int]]:
    array = np.asarray(frame)
    shape = [int(item) for item in array.shape]
    if array.size == 0:
        raise ValueError("empty frame")

    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)

    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    elif array.ndim == 3 and array.shape[-1] > 4:
        array = array[..., :3]
    elif array.ndim not in (2, 3):
        raise ValueError(f"unsupported frame rank {array.ndim}")

    if np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if array.size and float(array.max()) <= 1.0:
            array = array * 255.0

    return np.clip(array, 0, 255).astype(np.uint8), shape


def _encode_image_previews(observation: Observation) -> tuple[list[ImagePreview], list[str]]:
    previews: list[ImagePreview] = []
    warnings: list[str] = []
    source = observation.metadata.get("source")
    source_text = str(source) if source is not None else "observation"

    for camera, frame in sorted(observation.frames.items()):
        try:
            array, shape = _preview_array(frame)
            image = Image.fromarray(array).convert("RGB")
            image.thumbnail(PREVIEW_MAX_SIZE, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=82, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            previews.append(
                ImagePreview(
                    camera=camera,
                    data_url=f"data:image/jpeg;base64,{encoded}",
                    width=image.width,
                    height=image.height,
                    shape=shape,
                    source=source_text,
                )
            )
        except Exception as exc:  # noqa: BLE001 - preview failure should not block inference.
            warnings.append(f"Unable to encode image preview for {camera}: {type(exc).__name__}: {exc}")

    return previews, warnings


def _inference_finished_payload(response: InferenceResponse) -> dict[str, Any]:
    action_rows = len(response.action_chunk)
    action_dim = len(response.action_chunk[0]) if action_rows else 0
    return {
        "session_id": response.session_id,
        "step_index": response.step_index,
        "policy_type": response.policy_type,
        "action_shape": [action_rows, action_dim],
        "attention_layers": len(response.attention_summary),
        "image_previews": [
            {
                "camera": preview.camera,
                "width": preview.width,
                "height": preview.height,
                "shape": preview.shape,
                "source": preview.source,
            }
            for preview in response.image_previews
        ],
        "trace_path": response.trace_path,
        "timings_ms": response.timings_ms,
        "warnings": response.warnings,
    }


class RuntimeService:
    def __init__(self, runs_root: str = "runs", event_callback: EventCallback | None = None):
        self.trace_store = TraceStore(runs_root)
        self.dataset = DatasetManager()
        self.live = LiveManager()
        self.adapter: PolicyAdapter | None = None
        self.status = ModelRuntimeStatus(environment=check_environment())
        self.event_callback = event_callback

    def emit(self, event_type: str, payload: dict) -> None:
        if event_type.endswith("error"):
            logger.error("%s %s", event_type, payload)
        else:
            logger.info("%s %s", event_type, payload)
        if self.event_callback:
            self.event_callback(event_type, payload)

    def model_status(self) -> ModelRuntimeStatus:
        self.status.environment = check_environment()
        if self.status.active_model is not None:
            self.status.active_model = _sanitized_model_spec(self.status.active_model)
        return self.status

    def load_model(self, spec: ModelSpec) -> ModelRuntimeStatus:
        spec = _sanitized_model_spec(spec)
        self.emit("model_loading", {"policy_type": spec.policy_type, "checkpoint": spec.checkpoint})
        self.status = ModelRuntimeStatus(loaded=False, active_model=spec, environment=check_environment())

        if spec.runtime_mode == "lerobot":
            dependency_errors = dependency_errors_for_real_models()
            if dependency_errors:
                self.status.error = "Real model dependencies are not ready: " + "; ".join(dependency_errors)
                self.emit("model_error", {"error": self.status.error})
                return self.status

        try:
            adapter = make_policy_adapter(spec)
            adapter.load()
            self.adapter = adapter
            self.status.loaded = True
            self.status.resolved_checkpoint = adapter.resolved_checkpoint
            self.status.lora = adapter.lora_metadata
            self.status.error = None
            self.emit("model_loaded", self.status.model_dump())
        except Exception as exc:  # noqa: BLE001
            self.adapter = None
            self.status.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Model load failed")
            self.emit("model_error", {"error": self.status.error})
        return self.status

    def open_dataset(self, request: DatasetOpenRequest) -> DatasetOpenResponse:
        self.emit("dataset_opening", request.model_dump())
        response = self.dataset.open(request)
        reset = getattr(self.adapter, "reset_runtime_state", None)
        if callable(reset):
            reset()
        self.emit("dataset_opened", response.model_dump())
        return response

    def start_live(self, request: LiveStartRequest) -> LiveStartResponse:
        response = self.live.start(request)
        self.emit("live_started", response.model_dump())
        return response

    def inference_step(self, request: InferenceRequest) -> InferenceResponse:
        if self.adapter is None or self.status.active_model is None:
            raise RuntimeError("Please load a LeRobot model before running inference.")

        started = perf_counter()
        session_id = self.trace_store.ensure_session(request.session_id, self.status.active_model)
        step_index = self.trace_store.next_step_index(session_id, request.step_index)
        self.emit("inference_started", {"session_id": session_id, "step_index": step_index})

        if request.input_mode == InputMode.dataset:
            observation = self.dataset.get_step(step_index if request.step_index is None else request.step_index)
            logger.info(
                "dataset_observation keys=%s task=%r state_shape=%s cameras=%s",
                sorted((observation.raw_batch or {}).keys()),
                observation.language_instruction,
                tuple(observation.state.shape),
                list(observation.frames),
            )
        elif request.input_mode == InputMode.live:
            state = observation_from_payload("", request.state, {}).state if request.state else None
            observation = self.live.capture(
                state=state,
                language_instruction=request.language_instruction or None,
                allow_synthetic=self.status.active_model.runtime_mode == "fake",
            )
            if request.frames:
                manual = observation_from_payload(request.language_instruction, request.state, request.frames)
                observation.frames.update(manual.frames)
        else:
            observation = observation_from_payload(request.language_instruction, request.state, request.frames)

        missing = self.adapter.missing_input_keys(observation)
        if missing:
            available = sorted(set(observation.raw_batch or {}) | set(observation.frames))
            if observation.state.size:
                available.append("observation.state")
            raise RuntimeError(
                "Model/dataset feature mismatch. Missing required LeRobot input keys: "
                f"{', '.join(missing)}. Available keys: {', '.join(available) or 'none'}"
            )

        output = self.adapter.infer(observation, seed=request.seed, capture_attention=request.capture_attention)
        action_dim = int(output.action_chunk.shape[-1]) if output.action_chunk.ndim else 1
        action_schema, schema_warnings = _resolved_action_schema(self.status.active_model, action_dim)
        output.warnings.extend(schema_warnings)
        image_previews, preview_warnings = _encode_image_previews(observation)
        output.warnings.extend(preview_warnings)
        attribution = None
        if request.run_attribution:
            self.emit("attribution_started", {"session_id": session_id, "step_index": step_index})
            attribution = compute_ablation_attribution(self.adapter, observation, output, seed=request.seed)

        payload = {
            "policy_type": self.status.active_model.policy_type,
            "observation": {
                "language_instruction": observation.language_instruction,
                "state": observation.state.tolist(),
                "cameras": list(observation.frames),
                "metadata": observation.metadata,
            },
            "action_chunk": output.action_chunk.tolist(),
            "action_schema": action_schema,
            "attention_summary": [item.model_dump() for item in output.attention],
            "image_previews": [item.model_dump() for item in image_previews],
            "attribution": attribution.model_dump() if attribution else None,
            "timings_ms": {**output.timings_ms, "total": (perf_counter() - started) * 1000.0},
            "warnings": output.warnings,
        }
        trace_path = self.trace_store.write_step(
            session_id,
            step_index,
            payload,
            tensors=output.tensors,
            attribution=attribution,
        )

        response = InferenceResponse(
            session_id=session_id,
            step_index=step_index,
            policy_type=self.status.active_model.policy_type,
            action_chunk=output.action_chunk.tolist(),
            action_schema=action_schema,
            attribution=attribution,
            attention_summary=output.attention,
            image_previews=image_previews,
            trace_path=str(trace_path),
            timings_ms=payload["timings_ms"],
            warnings=output.warnings,
        )
        self.emit("inference_finished", _inference_finished_payload(response))
        return response

    def trace_step(self, session_id: str, step_index: int) -> dict:
        return self.trace_store.read_step(session_id, step_index)

    def trace_attention(self, session_id: str, step_index: int) -> AttentionResponse:
        data = self.trace_store.read_step(session_id, step_index)
        return AttentionResponse(session_id=session_id, step_index=step_index, layers=data.get("attention_summary", []))

    def trace_attribution(self, session_id: str, step_index: int) -> AttributionResponse:
        data = self.trace_store.read_step(session_id, step_index)
        attribution = data.get("attribution")
        if attribution is None:
            raise FileNotFoundError(f"No attribution stored for {session_id} step {step_index}")
        return AttributionResponse(session_id=session_id, step_index=step_index, attribution=attribution)
