from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .schemas import AttributionResult, ModelSpec


class TraceStore:
    def __init__(self, root: str | Path = "runs"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def ensure_session(self, session_id: str | None, model: ModelSpec | None) -> str:
        if session_id:
            path = self.session_path(session_id)
            path.mkdir(parents=True, exist_ok=True)
            return session_id

        new_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_") + uuid.uuid4().hex[:8]
        path = self.session_path(new_id)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "session_id": new_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": model.model_dump() if model else None,
        }
        (path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return new_id

    def session_path(self, session_id: str) -> Path:
        return self.root / session_id

    def next_step_index(self, session_id: str, requested: int | None = None) -> int:
        if requested is not None:
            return requested
        steps = sorted(self.session_path(session_id).glob("step_*.json"))
        return len(steps)

    def write_step(
        self,
        session_id: str,
        step_index: int,
        payload: dict[str, Any],
        tensors: dict[str, np.ndarray] | None = None,
        attribution: AttributionResult | None = None,
    ) -> Path:
        path = self.session_path(session_id)
        path.mkdir(parents=True, exist_ok=True)
        payload = dict(payload)
        payload["session_id"] = session_id
        payload["step_index"] = step_index
        payload["created_at"] = datetime.now(timezone.utc).isoformat()

        step_path = path / f"step_{step_index}.json"
        step_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        with (path / "steps.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

        if tensors:
            np.savez_compressed(path / f"step_{step_index}_tensors.npz", **tensors)

        if attribution:
            rows = []
            for group_name, items in (("camera", attribution.cameras), ("modality", attribution.modalities)):
                for item in items:
                    rows.append({"group": group_name, **item.model_dump()})
            if rows:
                (path / f"step_{step_index}_attribution.json").write_text(
                    json.dumps(rows, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        return step_path

    def read_step(self, session_id: str, step_index: int) -> dict[str, Any]:
        path = self.session_path(session_id) / f"step_{step_index}.json"
        if not path.exists():
            raise FileNotFoundError(f"No trace step found at {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def read_tensors(self, session_id: str, step_index: int) -> dict[str, np.ndarray]:
        path = self.session_path(session_id) / f"step_{step_index}_tensors.npz"
        if not path.exists():
            return {}
        with np.load(path) as data:
            return {key: data[key] for key in data.files}
