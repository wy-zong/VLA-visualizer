from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _to_numpy(value: Any) -> np.ndarray | None:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().float().cpu().numpy()
    except Exception:
        pass

    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    if isinstance(value, (list, tuple)) and value:
        return _to_numpy(value[0])
    if isinstance(value, dict):
        for item in value.values():
            converted = _to_numpy(item)
            if converted is not None:
                return converted
    return None


def summarize_tensor_to_heatmap(array: np.ndarray, size: int = 16) -> list[list[float]]:
    if array.size == 0:
        return []

    data = np.abs(array).astype(np.float32)
    while data.ndim > 2:
        data = data.mean(axis=0)
    if data.ndim == 1:
        side = int(np.ceil(np.sqrt(data.shape[0])))
        padded = np.zeros(side * side, dtype=np.float32)
        padded[: data.shape[0]] = data
        data = padded.reshape(side, side)

    y_bins = np.array_split(data, min(size, data.shape[0]), axis=0)
    reduced = np.array([chunk.mean(axis=0) for chunk in y_bins], dtype=np.float32)
    x_bins = np.array_split(reduced, min(size, reduced.shape[1]), axis=1)
    reduced = np.array([chunk.mean(axis=1) for chunk in x_bins], dtype=np.float32).T

    if reduced.max() > reduced.min():
        reduced = (reduced - reduced.min()) / (reduced.max() - reduced.min())
    return reduced.tolist()


@dataclass
class CapturedTensor:
    name: str
    kind: str
    shape: tuple[int, ...]
    heatmap: list[list[float]]
    score: float


@dataclass
class ActivationRecorder:
    max_modules: int = 24
    captured: list[CapturedTensor] = field(default_factory=list)
    _handles: list[Any] = field(default_factory=list)

    def attach(self, model: Any) -> None:
        if not hasattr(model, "named_modules"):
            return

        keywords = ("attn", "attention", "vision", "encoder", "decoder")
        for name, module in model.named_modules():
            lower = name.lower()
            if not any(keyword in lower for keyword in keywords):
                continue
            if len(self._handles) >= self.max_modules:
                break
            if not hasattr(module, "register_forward_hook"):
                continue
            self._handles.append(module.register_forward_hook(self._make_hook(name)))

    def clear(self) -> None:
        self.captured.clear()

    def close(self) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()

    def _make_hook(self, name: str):
        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if len(self.captured) >= self.max_modules:
                return
            array = _to_numpy(output)
            if array is None:
                return
            kind = "attention" if "attn" in name.lower() or "attention" in name.lower() else "activation"
            heatmap = summarize_tensor_to_heatmap(array)
            self.captured.append(
                CapturedTensor(
                    name=name,
                    kind=kind,
                    shape=tuple(int(v) for v in array.shape),
                    heatmap=heatmap,
                    score=float(np.abs(array).mean()) if array.size else 0.0,
                )
            )

        return hook
