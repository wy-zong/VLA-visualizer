from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from .lerobot_compat import install_lerobot_import_guards
from .hook_capture import ActivationRecorder
from .schemas import AttentionLayer, LoraMetadata, ModelSpec


DEFAULT_CHECKPOINTS = {
    "pi0": "lerobot/pi0_base",
    "pi05": "lerobot/pi05_base",
    "smolvla": "lerobot/smolvla_base",
}


@dataclass
class Observation:
    language_instruction: str = ""
    state: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    frames: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_batch: dict[str, Any] | None = None


@dataclass
class PolicyOutput:
    action_chunk: np.ndarray
    attention: list[AttentionLayer] = field(default_factory=list)
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class PolicyAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.resolved_checkpoint = spec.checkpoint or DEFAULT_CHECKPOINTS[spec.policy_type]
        self.lora_metadata = LoraMetadata()

    def load(self) -> None:
        raise NotImplementedError

    def infer(self, observation: Observation, seed: int = 0, capture_attention: bool = True) -> PolicyOutput:
        raise NotImplementedError

    def missing_input_keys(self, observation: Observation) -> list[str]:
        return []

    def reset_runtime_state(self) -> None:
        return None


def decode_frame(value: str, size: tuple[int, int] = (160, 120)) -> np.ndarray:
    if value.startswith("synthetic://"):
        name = value.removeprefix("synthetic://")
        return synthetic_frame(name, size=size)

    if value.startswith("data:image"):
        _, encoded = value.split(",", 1)
        raw = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    path = Path(value)
    if path.exists():
        image = Image.open(path).convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    raise ValueError(f"Unsupported frame payload or missing file: {value[:80]}")


def synthetic_frame(name: str, size: tuple[int, int] = (160, 120)) -> np.ndarray:
    width, height = size
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    color = np.array([digest[0], digest[1], digest[2]], dtype=np.uint8)
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    x_plane = np.broadcast_to(x, (height, width))
    y_plane = np.broadcast_to(y, (height, width))
    base = np.stack(
        [
            (x_plane * 255 + color[0]) % 255,
            (y_plane * 255 + color[1]) % 255,
            ((x_plane + y_plane) * 128 + color[2]) % 255,
        ],
        axis=-1,
    )
    return base.astype(np.uint8)


def observation_from_payload(
    language_instruction: str,
    state: list[float] | dict[str, float],
    frames: dict[str, str],
    metadata: dict[str, Any] | None = None,
) -> Observation:
    if isinstance(state, dict):
        state_values = np.asarray(list(state.values()), dtype=np.float32)
    else:
        state_values = np.asarray(state, dtype=np.float32)
    decoded_frames = {camera: decode_frame(payload) for camera, payload in frames.items()}
    return Observation(
        language_instruction=language_instruction,
        state=state_values,
        frames=decoded_frames,
        metadata=metadata or {},
    )


def clone_with_ablation(observation: Observation, key: str, value: str) -> Observation:
    frames = {name: frame.copy() for name, frame in observation.frames.items()}
    language = observation.language_instruction
    state = observation.state.copy()

    if key == "camera" and value in frames:
        frames[value] = np.zeros_like(frames[value])
    elif key == "modality" and value == "vision":
        frames = {name: np.zeros_like(frame) for name, frame in frames.items()}
    elif key == "modality" and value == "language":
        language = ""
    elif key == "modality" and value == "proprio":
        state = np.zeros_like(state)

    return replace(observation, language_instruction=language, state=state, frames=frames, raw_batch=None)


def detect_lora_metadata(source: str | None, merged: bool = False) -> LoraMetadata:
    if not source:
        return LoraMetadata()

    metadata = LoraMetadata(source=source, merged=merged)
    config: dict[str, Any] | None = None
    local = Path(source)

    try:
        if local.exists():
            adapter_config = local / "adapter_config.json" if local.is_dir() else local
            if adapter_config.exists() and adapter_config.name == "adapter_config.json":
                config = json.loads(adapter_config.read_text(encoding="utf-8"))
                metadata.detected = True
            elif local.is_dir() and any(local.glob("adapter_model.*")):
                metadata.detected = True
        else:
            from huggingface_hub import hf_hub_download, list_repo_files

            files = list_repo_files(source)
            metadata.detected = "adapter_config.json" in files or any(name.startswith("adapter_model.") for name in files)
            if "adapter_config.json" in files:
                config_path = hf_hub_download(source, "adapter_config.json")
                config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - this is surfaced to the UI.
        metadata.error = f"{type(exc).__name__}: {exc}"

    if config:
        metadata.rank = config.get("r")
        targets = config.get("target_modules") or []
        if isinstance(targets, str):
            targets = [targets]
        metadata.target_modules = [str(item) for item in targets]
        metadata.base_model_name_or_path = config.get("base_model_name_or_path")

    return metadata


class FakePolicyAdapter(PolicyAdapter):
    def load(self) -> None:
        self.resolved_checkpoint = "fake"
        self.lora_metadata = detect_lora_metadata(self.spec.lora_adapter, self.spec.merge_lora)

    def infer(self, observation: Observation, seed: int = 0, capture_attention: bool = True) -> PolicyOutput:
        start = perf_counter()
        action_dim = max(1, len(self.spec.action_schema) or 7)
        horizon = 8
        rng = np.random.default_rng(self._seed(observation, seed))

        language_score = (sum(ord(ch) for ch in observation.language_instruction) % 1000) / 1000.0
        state_score = float(np.tanh(observation.state.mean())) if observation.state.size else 0.0
        frame_score = 0.0
        camera_scores: dict[str, float] = {}
        for name, frame in sorted(observation.frames.items()):
            digest = frame.astype(np.float32).mean(axis=(0, 1)) / 255.0
            score = float(digest.mean())
            camera_scores[name] = score
            frame_score += score
        if observation.frames:
            frame_score /= len(observation.frames)

        base = np.linspace(-0.2, 0.2, action_dim, dtype=np.float32)
        time = np.linspace(0, 1, horizon, dtype=np.float32)[:, None]
        action = (
            base[None, :]
            + 0.35 * math.sin(language_score * math.pi) * (time + 1.0)
            + 0.25 * state_score
            + 0.4 * frame_score
            + rng.normal(0, 0.015, size=(horizon, action_dim))
        ).astype(np.float32)

        attention: list[AttentionLayer] = []
        tensors: dict[str, np.ndarray] = {}
        if capture_attention:
            for layer_idx in range(6):
                for camera, score in (camera_scores or {"no_camera": 0.0}).items():
                    heat = self._fake_heatmap(layer_idx, score, camera)
                    attention.append(
                        AttentionLayer(
                            layer=f"layer_{layer_idx}",
                            head="mean",
                            camera=None if camera == "no_camera" else camera,
                            heatmap=heat.tolist(),
                            score=float(heat.mean()),
                        )
                    )
                    tensors[f"attention_layer_{layer_idx}_{camera}"] = heat.astype(np.float32)

        return PolicyOutput(
            action_chunk=action,
            attention=attention,
            tensors=tensors,
            timings_ms={"infer": (perf_counter() - start) * 1000.0},
        )

    def _seed(self, observation: Observation, seed: int) -> int:
        h = hashlib.sha256()
        h.update(str(seed).encode("utf-8"))
        h.update(observation.language_instruction.encode("utf-8"))
        h.update(observation.state.tobytes())
        for name, frame in sorted(observation.frames.items()):
            h.update(name.encode("utf-8"))
            h.update(frame.mean(axis=(0, 1)).astype(np.float32).tobytes())
        return int.from_bytes(h.digest()[:8], "little", signed=False)

    def _fake_heatmap(self, layer_idx: int, camera_score: float, camera: str) -> np.ndarray:
        digest = hashlib.sha256(f"{layer_idx}:{camera}".encode("utf-8")).digest()
        cx = 4 + digest[0] % 8
        cy = 4 + digest[1] % 8
        grid_y, grid_x = np.mgrid[0:16, 0:16]
        sigma = 2.0 + (layer_idx % 3)
        heat = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (2 * sigma**2))
        heat += camera_score * 0.35
        heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-6)
        return heat.astype(np.float32)


class LeRobotPolicyAdapter(PolicyAdapter):
    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self.policy: Any | None = None
        self.policy_config: Any | None = None
        self.preprocessor: Any | None = None
        self.postprocessor: Any | None = None
        self.load_warnings: list[str] = []
        self.recorder = ActivationRecorder()

    def load(self) -> None:
        self.resolved_checkpoint = self.spec.checkpoint or DEFAULT_CHECKPOINTS[self.spec.policy_type]
        try:
            install_lerobot_import_guards()
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unable to import LeRobot policy factory: {exc}") from exc

        policy_class = get_policy_class(self.spec.policy_type)
        if not hasattr(policy_class, "from_pretrained"):
            raise RuntimeError(f"LeRobot policy class for {self.spec.policy_type} does not expose from_pretrained")

        try:
            self.policy = policy_class.from_pretrained(self.resolved_checkpoint)
        except TypeError:
            self.policy = policy_class.from_pretrained(pretrained_name_or_path=self.resolved_checkpoint)

        self._configure_device_and_dtype()
        self.policy_config = getattr(self.policy, "config", None)
        if self.policy_config is None:
            raise RuntimeError("Loaded LeRobot policy does not expose policy.config")

        try:
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                policy_cfg=self.policy_config,
                pretrained_path=self.resolved_checkpoint,
            )
        except Exception as saved_processors_exc:  # noqa: BLE001
            try:
                self.preprocessor, self.postprocessor = make_pre_post_processors(
                    policy_cfg=self.policy_config,
                    pretrained_path=None,
                    dataset_stats=None,
                )
                self.load_warnings.append(
                    "Saved LeRobot processor configs were not loaded; created processors from policy.config instead: "
                    f"{type(saved_processors_exc).__name__}: {saved_processors_exc}"
                )
            except Exception as factory_exc:  # noqa: BLE001
                raise RuntimeError(
                    "Unable to create LeRobot pre/post processors for this checkpoint: "
                    f"{type(factory_exc).__name__}: {factory_exc}"
                ) from factory_exc

        if self.spec.lora_adapter:
            self.lora_metadata = detect_lora_metadata(self.spec.lora_adapter, self.spec.merge_lora)
            try:
                from peft import PeftModel

                self.policy = PeftModel.from_pretrained(self.policy, self.spec.lora_adapter)
                if self.spec.merge_lora and hasattr(self.policy, "merge_and_unload"):
                    self.policy = self.policy.merge_and_unload()
                    self.lora_metadata.merged = True
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Unable to load LoRA adapter {self.spec.lora_adapter}: {exc}") from exc

        if self.policy is not None and hasattr(self.policy, "eval"):
            self.policy.eval()
            self.recorder.attach(self.policy)

    def infer(self, observation: Observation, seed: int = 0, capture_attention: bool = True) -> PolicyOutput:
        if self.policy is None:
            raise RuntimeError("Model is not loaded")

        import torch

        start = perf_counter()
        self.recorder.clear()
        batch = self._observation_to_lerobot_batch(observation)

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            if self.preprocessor is not None:
                batch = self.preprocessor(batch)
            if hasattr(self.policy, "select_action"):
                self.reset_runtime_state()
                output = self.policy.select_action(batch)
            elif hasattr(self.policy, "predict_action_chunk"):
                output = self.policy.predict_action_chunk(batch)
            else:
                output = self.policy(batch)
            if self.postprocessor is not None:
                output = self.postprocessor(output)

        action = self._action_to_numpy(output)
        if action.ndim == 1:
            action = action[None, :]

        attention: list[AttentionLayer] = []
        tensors: dict[str, np.ndarray] = {}
        if capture_attention:
            for index, captured in enumerate(self.recorder.captured):
                attention.append(
                    AttentionLayer(
                        layer=captured.name,
                        head="mean",
                        camera=None,
                        heatmap=captured.heatmap,
                        score=captured.score,
                    )
                )
                tensors[f"hook_{index}_{captured.name.replace('.', '_')}"] = np.asarray(captured.heatmap, dtype=np.float32)

        warnings = list(self.load_warnings)
        if capture_attention and not attention:
            warnings.append(
                "No model attention tensors were captured from forward hooks; attention explorer is empty for this step."
            )

        return PolicyOutput(
            action_chunk=action.astype(np.float32),
            attention=attention,
            tensors=tensors,
            timings_ms={"infer": (perf_counter() - start) * 1000.0},
            warnings=warnings,
        )

    def close(self) -> None:
        self.recorder.close()

    def reset_runtime_state(self) -> None:
        if self.policy is None:
            return
        for policy in _iter_policy_objects(self.policy):
            _clear_action_queue(getattr(policy, "_action_queue", None))
            queues = getattr(policy, "_queues", None)
            if isinstance(queues, dict):
                for key, queue in queues.items():
                    if _is_action_queue_key(key):
                        _clear_action_queue(queue)

    def _configure_device_and_dtype(self) -> None:
        if self.policy is None:
            return
        import torch

        device = self.spec.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = None
        if self.spec.dtype == "float16":
            dtype = torch.float16
        elif self.spec.dtype == "bfloat16":
            dtype = torch.bfloat16
        elif self.spec.dtype == "float32":
            dtype = torch.float32

        if hasattr(self.policy, "to"):
            if dtype is not None:
                self.policy.to(device=device, dtype=dtype)
            else:
                self.policy.to(device=device)
        config = getattr(self.policy, "config", None)
        if config is not None and hasattr(config, "device"):
            config.device = device

    def _observation_to_lerobot_batch(self, observation: Observation) -> dict[str, Any]:
        import torch

        device = self.spec.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        batch: dict[str, Any] = {}
        if observation.raw_batch:
            batch.update(self._prepare_raw_batch(observation.raw_batch))

        if observation.language_instruction:
            batch["task"] = [observation.language_instruction]
        elif "task" not in batch:
            batch["task"] = [""]

        if observation.state.size:
            state = torch.as_tensor(observation.state, dtype=torch.float32)
            if state.ndim == 1:
                state = state.unsqueeze(0)
            batch["observation.state"] = state

        camera_map = self.spec.camera_map or {camera: f"observation.images.{camera}" for camera in observation.frames}
        for camera, frame in observation.frames.items():
            feature_key = camera if camera.startswith("observation.") else camera_map.get(camera, f"observation.images.{camera}")
            image = torch.as_tensor(frame, dtype=torch.float32)
            if image.ndim != 3:
                raise ValueError(f"Frame for {camera} must be HWC RGB")
            if image.shape[-1] in (1, 3):
                image = image.permute(2, 0, 1)
            if image.max() > 1.0:
                image = image / 255.0
            batch[feature_key] = image.unsqueeze(0)
        return batch

    def _prepare_raw_batch(self, raw_batch: dict[str, Any]) -> dict[str, Any]:
        import torch

        prepared: dict[str, Any] = {}
        feature_shapes = self._feature_shapes()
        for key, value in raw_batch.items():
            if value is None:
                continue
            if key in {"task", "subtask"}:
                if isinstance(value, list):
                    prepared[key] = value
                else:
                    prepared[key] = [str(value)]
                continue
            if isinstance(value, str):
                prepared[key] = value
                continue
            tensor = self._value_to_tensor(value)
            if tensor is None:
                continue
            expected_shape = feature_shapes.get(key)
            if (
                expected_shape
                and len(expected_shape) == 3
                and expected_shape[0] in (1, 3)
                and tensor.ndim == 3
                and int(tensor.shape[-1]) == expected_shape[0]
            ):
                tensor = tensor.permute(2, 0, 1)
            if key.startswith("observation.image") and tensor.is_floating_point() and tensor.numel() and tensor.max() > 1:
                tensor = tensor / 255.0
            if key in feature_shapes:
                expected_rank = len(feature_shapes[key])
                if tensor.ndim == expected_rank:
                    tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 0:
                tensor = tensor.unsqueeze(0)
            prepared[key] = tensor
        return prepared

    def _feature_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {}
        config = self.policy_config or getattr(self.policy, "config", None)
        if config is None:
            return shapes
        for container_name in ("input_features", "output_features"):
            features = getattr(config, container_name, None) or {}
            for key, feature in features.items():
                shape = getattr(feature, "shape", None)
                if shape is not None:
                    shapes[key] = tuple(int(item) for item in shape)
        return shapes

    def _value_to_tensor(self, value: Any):
        import torch

        if isinstance(value, torch.Tensor):
            tensor = value.detach()
        elif isinstance(value, np.ndarray):
            tensor = torch.from_numpy(value)
        elif hasattr(value, "numpy"):
            tensor = torch.as_tensor(value.numpy())
        elif isinstance(value, (list, tuple)):
            tensor = torch.as_tensor(value)
        elif isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)):
            tensor = torch.as_tensor(value)
        else:
            try:
                tensor = torch.as_tensor(np.asarray(value))
            except Exception:
                return None

        if tensor.dtype == torch.uint8:
            tensor = tensor.float()
            if tensor.ndim >= 3 and tensor.max() > 1:
                tensor = tensor / 255.0
        elif tensor.is_floating_point():
            tensor = tensor.float()
        return tensor

    def missing_input_keys(self, observation: Observation) -> list[str]:
        config = self.policy_config or getattr(self.policy, "config", None)
        features = getattr(config, "input_features", None) or {}
        if not features:
            return []

        available = set(observation.raw_batch or {})
        if observation.state.size:
            available.add("observation.state")
        camera_map = self.spec.camera_map or {}
        for camera in observation.frames:
            if camera.startswith("observation."):
                available.add(camera)
            else:
                available.add(camera_map.get(camera, f"observation.images.{camera}"))

        return [key for key in features if key not in available]

    def _action_to_numpy(self, output: Any) -> np.ndarray:
        import torch

        if isinstance(output, dict):
            for key in ("action", "actions", "action_chunk", "predicted_action"):
                if key in output:
                    return self._action_to_numpy(output[key])
            first = next(iter(output.values()))
            return self._action_to_numpy(first)
        if isinstance(output, (tuple, list)):
            return self._action_to_numpy(output[0])
        if isinstance(output, torch.Tensor):
            return output.detach().float().cpu().numpy().squeeze(0)
        return np.asarray(output, dtype=np.float32)


def make_policy_adapter(spec: ModelSpec) -> PolicyAdapter:
    if spec.runtime_mode == "fake":
        return FakePolicyAdapter(spec)
    return LeRobotPolicyAdapter(spec)


def _clear_action_queue(queue: Any) -> None:
    if hasattr(queue, "clear"):
        try:
            queue.clear()
        except Exception:
            pass


def _is_action_queue_key(key: Any) -> bool:
    text = str(key).lower()
    return text == "action" or text.startswith("action.") or text.endswith(".action")


def _iter_policy_objects(policy: Any, seen: set[int] | None = None, depth: int = 0):
    if policy is None or depth > 3:
        return
    if seen is None:
        seen = set()
    identity = id(policy)
    if identity in seen:
        return
    seen.add(identity)
    yield policy
    for attribute in ("base_model", "model", "module", "policy"):
        try:
            child = getattr(policy, attribute, None)
        except Exception:
            continue
        yield from _iter_policy_objects(child, seen, depth + 1)
