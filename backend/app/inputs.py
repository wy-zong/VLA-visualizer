from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .policies import Observation, synthetic_frame
from .schemas import DatasetOpenRequest, DatasetOpenResponse, LiveStartRequest, LiveStartResponse


@dataclass
class DatasetSource:
    request: DatasetOpenRequest
    dataset: Any | None = None
    rows: int | None = None
    message: str | None = None
    camera_keys: list[str] = field(default_factory=list)

    def get_step(self, index: int) -> Observation:
        if self.dataset is None:
            raise RuntimeError("No LeRobot dataset is open. Open a dataset before using dataset replay.")

        item = self.dataset[index % len(self.dataset)]
        return self._item_to_observation(item, index)

    def _item_to_observation(self, item: dict[str, Any], index: int) -> Observation:
        language = _extract_task_text(item, self.dataset, self.request.task)
        raw_batch = dict(item)
        if language and "task" not in raw_batch:
            raw_batch["task"] = language

        state_value = item.get("observation.state", item.get("state", []))
        state = _to_numpy(state_value).reshape(-1).astype(np.float32)

        frames: dict[str, np.ndarray] = {}
        for key, value in item.items():
            lower = key.lower()
            if key not in self.camera_keys and "image" not in lower and "camera" not in lower:
                continue
            array = _to_numpy(value)
            if array.size == 0:
                continue
            if array.ndim == 4:
                array = array[0]
            if array.ndim == 3 and array.shape[0] in (1, 3):
                array = np.moveaxis(array, 0, -1)
            if array.max() <= 1.0:
                array = array * 255.0
            frames[key] = array.astype(np.uint8)

        return Observation(
            language_instruction=language,
            state=state,
            frames=frames,
            metadata={
                "source": "lerobot_dataset",
                "dataset_index": index,
                "repo_id": self.request.repo_id,
                "root": self.request.root or self.request.local_path,
            },
            raw_batch=raw_batch,
        )


def _to_numpy(value: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except Exception:
        pass
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "numpy"):
        return value.numpy()
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    try:
        array = np.asarray(value)
        return array if array.ndim > 0 else np.asarray([])
    except Exception:
        return np.asarray([])


def _extract_task_text(item: dict[str, Any], dataset: Any | None, fallback: str | None) -> str:
    for key in ("task", "language_instruction", "instruction", "prompt"):
        if key not in item:
            continue
        value = item[key]
        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        text = str(value).strip()
        if text:
            return text

    task_index = _to_int(item.get("task_index"))
    tasks = getattr(getattr(dataset, "meta", None), "tasks", None)
    if task_index is not None and tasks is not None:
        try:
            text = str(tasks.iloc[task_index].name).strip()
            if text:
                return text
        except Exception:
            pass

    return fallback or ""


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    array = _to_numpy(value).reshape(-1)
    if array.size == 0:
        return None
    try:
        return int(array[0])
    except Exception:
        return None


class DatasetManager:
    def __init__(self) -> None:
        self.source: DatasetSource | None = None

    def open(self, request: DatasetOpenRequest) -> DatasetOpenResponse:
        root = request.root or request.local_path
        repo_id = request.repo_id or _infer_repo_id_from_root(root)
        if not repo_id:
            raise ValueError(
                "LeRobotDataset requires repo_id. Provide the dataset Hub repo id, or use a local root whose "
                "metadata includes repo_id."
            )

        episodes = request.episodes
        if episodes is None and request.episode_index is not None:
            episodes = [request.episode_index]

        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            dataset = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                episodes=episodes,
                revision=request.revision,
                force_cache_sync=request.force_cache_sync,
                download_videos=request.download_videos,
                video_backend=request.video_backend,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unable to open LeRobotDataset repo_id={repo_id!r}, root={root!r}: {exc}") from exc

        rows = len(dataset)
        metadata = _dataset_metadata(dataset)
        request = request.model_copy(update={"repo_id": repo_id, "root": str(getattr(dataset, "root", root or "")) or root})
        self.source = DatasetSource(
            request=request,
            dataset=dataset,
            rows=rows,
            message="LeRobot dataset opened",
            camera_keys=metadata["camera_keys"],
        )
        return DatasetOpenResponse(
            opened=True,
            source=f"lerobot:{repo_id}",
            repo_id=repo_id,
            root=str(getattr(dataset, "root", root or "")) or root,
            rows=rows,
            features=metadata["features"],
            camera_keys=metadata["camera_keys"],
            video_keys=metadata["video_keys"],
            state_shape=metadata["state_shape"],
            action_shape=metadata["action_shape"],
            fps=metadata["fps"],
            episode_count=metadata["episode_count"],
            task_count=metadata["task_count"],
            tasks=metadata["tasks"],
            message="LeRobot dataset opened",
        )

    def get_step(self, index: int) -> Observation:
        if self.source is None:
            raise RuntimeError("No LeRobot dataset is open. Open a dataset before using dataset replay.")
        assert self.source is not None
        return self.source.get_step(index)


def _infer_repo_id_from_root(root: str | None) -> str | None:
    if not root:
        return None

    root_path = Path(root)
    info_path = root_path / "meta" / "info.json"
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            for key in ("repo_id", "dataset_repo_id", "hub_repo_id"):
                value = info.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except Exception:
            pass

    if root_path.parent.name and root_path.parent.name not in {"hub", "lerobot", "datasets"}:
        return f"{root_path.parent.name}/{root_path.name}"
    return None


def _dataset_metadata(dataset: Any) -> dict[str, Any]:
    meta = getattr(dataset, "meta", None)
    features = _json_safe(getattr(dataset, "features", None) or getattr(meta, "features", {}) or {})
    camera_keys = [str(item) for item in list(getattr(meta, "camera_keys", []) or [])]
    video_keys = [str(item) for item in list(getattr(meta, "video_keys", []) or [])]
    tasks = _tasks_to_list(getattr(meta, "tasks", None))

    return {
        "features": features,
        "camera_keys": camera_keys,
        "video_keys": video_keys,
        "state_shape": _feature_shape(features.get("observation.state")),
        "action_shape": _feature_shape(features.get("action")),
        "fps": int(getattr(dataset, "fps", 0) or getattr(meta, "fps", 0) or 0) or None,
        "episode_count": int(getattr(dataset, "num_episodes", 0) or getattr(meta, "total_episodes", 0) or 0) or None,
        "task_count": int(getattr(meta, "total_tasks", 0) or len(tasks) or 0) or None,
        "tasks": tasks,
    }


def _feature_shape(feature: Any) -> list[int] | None:
    if not isinstance(feature, dict):
        return None
    shape = feature.get("shape")
    if shape is None:
        return None
    return [int(item) for item in shape]


def _tasks_to_list(tasks: Any) -> list[str]:
    if tasks is None:
        return []
    index = getattr(tasks, "index", None)
    if index is not None and not callable(index):
        return [str(item) for item in tasks.index.tolist()]
    if isinstance(tasks, dict):
        return [str(item) for item in tasks]
    if isinstance(tasks, (list, tuple)):
        return [str(item) for item in tasks]
    return []


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


@dataclass
class LiveManager:
    cameras: dict[str, int] = field(default_factory=dict)
    default_task: str = ""
    state_schema: list[str] = field(default_factory=list)

    def start(self, request: LiveStartRequest) -> LiveStartResponse:
        self.cameras = dict(request.camera_indices)
        self.default_task = request.default_task
        self.state_schema = request.state_schema
        return LiveStartResponse(started=True, cameras=list(self.cameras), message="Live input configured")

    def capture(
        self,
        state: np.ndarray | None = None,
        language_instruction: str | None = None,
        allow_synthetic: bool = False,
    ) -> Observation:
        frames: dict[str, np.ndarray] = {}
        if self.cameras:
            try:
                import cv2

                for name, index in self.cameras.items():
                    cap = cv2.VideoCapture(index)
                    ok, frame = cap.read()
                    cap.release()
                    if ok:
                        frames[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            except Exception:
                frames = {}

        if not frames and allow_synthetic:
            frames = {name: synthetic_frame(f"live-{name}") for name in (self.cameras or {"front": 0})}
        elif not frames:
            raise RuntimeError("No live camera frames were captured. Check camera_indices.")

        return Observation(
            language_instruction=language_instruction if language_instruction is not None else self.default_task,
            state=state if state is not None else np.zeros(len(self.state_schema) or 6, dtype=np.float32),
            frames=frames,
            metadata={"source": "live"},
        )
