from __future__ import annotations

import numpy as np

from .policies import Observation, PolicyAdapter, PolicyOutput, clone_with_ablation
from .schemas import AttributionResult, Contribution


def _delta(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape:
        min_rows = min(reference.shape[0], candidate.shape[0])
        min_cols = min(reference.shape[-1], candidate.shape[-1])
        reference = reference[:min_rows, :min_cols]
        candidate = candidate[:min_rows, :min_cols]
    return float(np.linalg.norm(reference - candidate))


def _normalize(items: list[Contribution]) -> list[Contribution]:
    available = [item for item in items if item.available]
    total = sum(max(item.delta, 0.0) for item in available)
    if total <= 1e-9:
        if not available:
            return items
        equal = 100.0 / len(available)
        return [
            item.model_copy(update={"percent": equal if item.available else 0.0})
            for item in items
        ]
    return [
        item.model_copy(update={"percent": 100.0 * max(item.delta, 0.0) / total if item.available else 0.0})
        for item in items
    ]


def compute_ablation_attribution(
    adapter: PolicyAdapter,
    observation: Observation,
    baseline: PolicyOutput,
    seed: int = 0,
) -> AttributionResult:
    camera_items: list[Contribution] = []
    if observation.frames:
        for camera in observation.frames:
            ablated = clone_with_ablation(observation, "camera", camera)
            result = adapter.infer(ablated, seed=seed, capture_attention=False)
            camera_items.append(
                Contribution(
                    key=camera,
                    percent=0.0,
                    delta=_delta(baseline.action_chunk, result.action_chunk),
                )
            )
    else:
        camera_items.append(
            Contribution(
                key="camera",
                percent=0.0,
                delta=0.0,
                available=False,
                reason="No camera frames were provided",
            )
        )

    modality_items: list[Contribution] = []
    modality_specs = [
        ("language", bool(observation.language_instruction.strip()), "No language instruction was provided"),
        ("vision", bool(observation.frames), "No camera frames were provided"),
        ("proprio", bool(observation.state.size), "No proprioceptive state was provided"),
    ]
    for modality, available, reason in modality_specs:
        if not available:
            modality_items.append(
                Contribution(key=modality, percent=0.0, delta=0.0, available=False, reason=reason)
            )
            continue
        ablated = clone_with_ablation(observation, "modality", modality)
        result = adapter.infer(ablated, seed=seed, capture_attention=False)
        modality_items.append(
            Contribution(
                key=modality,
                percent=0.0,
                delta=_delta(baseline.action_chunk, result.action_chunk),
            )
        )

    return AttributionResult(cameras=_normalize(camera_items), modalities=_normalize(modality_items))
