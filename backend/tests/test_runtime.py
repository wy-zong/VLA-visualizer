from __future__ import annotations

import tempfile
import os
import sys
import types
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from app.inputs import DatasetManager, DatasetSource
from app.model_runtime import RuntimeService
from app.policies import FakePolicyAdapter, LeRobotPolicyAdapter, Observation, PolicyOutput, detect_lora_metadata, make_policy_adapter
from app.schemas import DatasetOpenRequest, InferenceRequest, InputMode, ModelSpec


TEMP_ROOT = Path(os.environ.get("TEST_TMP_RUNTIME_ROOT", "test_tmp_runtime"))
TEMP_ROOT.mkdir(exist_ok=True)


class RuntimeServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment_patch = patch("app.model_runtime.check_environment", return_value=[])
        self.environment_patch.start()
        self.addCleanup(self.environment_patch.stop)

    def test_fake_policy_inference_writes_trace_and_normalizes_attribution(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmpdir:
            events = []
            service = RuntimeService(runs_root=tmpdir, event_callback=lambda event_type, payload: events.append((event_type, payload)))
            status = service.load_model(
                ModelSpec(
                    policy_type="smolvla",
                    runtime_mode="fake",
                    checkpoint="fake",
                    camera_map={"front": "observation.images.front", "wrist": "observation.images.wrist"},
                    state_schema=["x", "y", "z"],
                    action_schema=["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
                )
            )
            self.assertTrue(status.loaded)

            response = service.inference_step(
                InferenceRequest(
                    input_mode=InputMode.manual,
                    language_instruction="pick up the red cube",
                    state=[0.1, 0.2, 0.3],
                    frames={"front": "synthetic://front", "wrist": "synthetic://wrist"},
                    run_attribution=True,
                    seed=42,
                )
            )

            self.assertEqual(response.policy_type, "smolvla")
            self.assertEqual(len(response.action_chunk), 8)
            self.assertTrue(Path(response.trace_path).exists())
            self.assertIsNotNone(response.attribution)
            assert response.attribution is not None
            self.assertAlmostEqual(sum(item.percent for item in response.attribution.cameras), 100.0, places=5)
            self.assertAlmostEqual(
                sum(item.percent for item in response.attribution.modalities if item.available),
                100.0,
                places=5,
            )
            self.assertGreater(len(response.attention_summary), 0)
            self.assertEqual([item.camera for item in response.image_previews], ["front", "wrist"])
            self.assertTrue(all(item.data_url.startswith("data:image/jpeg;base64,") for item in response.image_previews))
            self.assertTrue(all(item.width > 0 and item.height > 0 for item in response.image_previews))

            trace = service.trace_step(response.session_id, response.step_index)
            self.assertEqual(
                [item["camera"] for item in trace["image_previews"]],
                [item.camera for item in response.image_previews],
            )
            self.assertEqual(
                [item["data_url"] for item in trace["image_previews"]],
                [item.data_url for item in response.image_previews],
            )

            finished_payload = [payload for event_type, payload in events if event_type == "inference_finished"][-1]
            self.assertEqual(finished_payload["action_shape"], [8, 7])
            self.assertEqual(
                [item["camera"] for item in finished_payload["image_previews"]],
                ["front", "wrist"],
            )
            self.assertNotIn("data_url", finished_payload["image_previews"][0])

    def test_inference_requires_loaded_model(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmpdir:
            service = RuntimeService(runs_root=tmpdir)
            with self.assertRaisesRegex(RuntimeError, "load a LeRobot model"):
                service.inference_step(InferenceRequest(input_mode=InputMode.manual, run_attribution=False))

    def test_dataset_mode_requires_open_lerobot_dataset(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmpdir:
            service = RuntimeService(runs_root=tmpdir)
            service.load_model(ModelSpec(policy_type="pi0", runtime_mode="fake", checkpoint="fake"))
            with self.assertRaisesRegex(RuntimeError, "No LeRobot dataset is open"):
                service.inference_step(InferenceRequest(input_mode=InputMode.dataset, step_index=3, run_attribution=False))

    def test_dataset_replay_does_not_override_lerobot_batch_state(self) -> None:
        service = RuntimeService(runs_root="unused")
        service.status.loaded = True
        service.status.active_model = ModelSpec(policy_type="smolvla", runtime_mode="lerobot")

        class MemoryTraceStore:
            def ensure_session(self, session_id, model):
                return session_id or "session"

            def next_step_index(self, session_id, requested):
                return 0 if requested is None else requested

            def write_step(self, *args, **kwargs):
                return Path("trace.json")

        class DatasetAdapter:
            resolved_checkpoint = "fake"
            lora_metadata = None

            def missing_input_keys(self, observation: Observation) -> list[str]:
                return []

            def infer(self, observation: Observation, seed: int = 0, capture_attention: bool = True) -> PolicyOutput:
                self.observation = observation
                return PolicyOutput(action_chunk=np.zeros((1, 12), dtype=np.float32))

        class DatasetSource:
            def get_step(self, index: int) -> Observation:
                state = np.arange(12, dtype=np.float32)
                return Observation(
                    language_instruction="dataset task",
                    state=state,
                    raw_batch={"task": "dataset task", "observation.state": torch.zeros(12)},
                )

        adapter = DatasetAdapter()
        service.trace_store = MemoryTraceStore()
        service.adapter = adapter
        service.dataset.source = DatasetSource()

        service.inference_step(
            InferenceRequest(
                input_mode=InputMode.dataset,
                language_instruction="manual prompt",
                state=[1, 2, 3, 4, 5, 6],
                run_attribution=False,
            )
        )

        self.assertEqual(adapter.observation.language_instruction, "dataset task")
        self.assertEqual(adapter.observation.state.shape, (12,))

    def test_real_runtime_replaces_pose_placeholder_action_schema(self) -> None:
        service = RuntimeService(runs_root="unused")
        service.status.loaded = True
        service.status.active_model = ModelSpec(
            policy_type="smolvla",
            runtime_mode="lerobot",
            action_schema=["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
        )

        class MemoryTraceStore:
            def ensure_session(self, session_id, model):
                return session_id or "session"

            def next_step_index(self, session_id, requested):
                return 0 if requested is None else requested

            def write_step(self, *args, **kwargs):
                return Path("trace.json")

        class Adapter:
            resolved_checkpoint = "fake"
            lora_metadata = None

            def missing_input_keys(self, observation: Observation) -> list[str]:
                return []

            def infer(self, observation: Observation, seed: int = 0, capture_attention: bool = True) -> PolicyOutput:
                return PolicyOutput(action_chunk=np.zeros((1, 12), dtype=np.float32))

        service.trace_store = MemoryTraceStore()
        service.adapter = Adapter()

        response = service.inference_step(InferenceRequest(input_mode=InputMode.manual, run_attribution=False))

        self.assertEqual(response.action_schema, [f"action_{index}" for index in range(12)])
        self.assertIn("Ignored placeholder pose action schema", response.warnings[0])

    def test_dataset_source_derives_task_from_task_index(self) -> None:
        class FakeMeta:
            tasks = pd.DataFrame({"task_index": [0]}, index=pd.Index(["fold the rag"], name="task"))

        class FakeDataset:
            meta = FakeMeta()

        source = DatasetSource(request=DatasetOpenRequest(repo_id="user/demo"), dataset=FakeDataset())
        observation = source._item_to_observation(
            {
                "task_index": torch.tensor(0),
                "observation.state": torch.zeros(12),
            },
            index=0,
        )

        self.assertEqual(observation.language_instruction, "fold the rag")
        self.assertEqual(observation.raw_batch["task"], "fold the rag")

    def test_fake_policy_only_uses_runtime_mode(self) -> None:
        self.assertIsInstance(
            make_policy_adapter(ModelSpec(policy_type="smolvla", runtime_mode="fake", checkpoint="lerobot/smolvla_base")),
            FakePolicyAdapter,
        )
        self.assertIsInstance(
            make_policy_adapter(ModelSpec(policy_type="smolvla", runtime_mode="lerobot", checkpoint="fake")),
            LeRobotPolicyAdapter,
        )

    def test_dataset_open_uses_lerobot_repo_root_and_episodes(self) -> None:
        calls: list[dict] = []

        class FakeMeta:
            features = {
                "observation.images.front": {"dtype": "video", "shape": [3, 64, 64]},
                "observation.state": {"dtype": "float32", "shape": [6], "names": ["x", "y", "z", "rx", "ry", "rz"]},
                "action": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"]},
            }
            camera_keys = ["observation.images.front"]
            video_keys = ["observation.images.front"]
            fps = 30
            total_episodes = 3
            total_tasks = 1
            tasks = ["pick"]

        class FakeDataset:
            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.meta = FakeMeta()
                self.features = self.meta.features
                self.fps = 30
                self.num_episodes = 1
                self.root = kwargs["root"]

            def __len__(self):
                return 12

        module = types.ModuleType("lerobot.datasets.lerobot_dataset")
        module.LeRobotDataset = FakeDataset

        with patch.dict(sys.modules, {"lerobot.datasets.lerobot_dataset": module}):
            response = DatasetManager().open(
                DatasetOpenRequest(
                    repo_id="user/demo",
                    root="C:/data/demo",
                    episodes=[1, 2],
                    revision="main",
                    video_backend="pyav",
                )
            )

        self.assertEqual(calls[0]["repo_id"], "user/demo")
        self.assertEqual(calls[0]["root"], "C:/data/demo")
        self.assertEqual(calls[0]["episodes"], [1, 2])
        self.assertEqual(calls[0]["video_backend"], "pyav")
        self.assertEqual(response.camera_keys, ["observation.images.front"])
        self.assertEqual(response.state_shape, [6])

    def test_lerobot_adapter_calls_pre_select_post_in_order(self) -> None:
        calls: list[str] = []

        class FakePolicy:
            def select_action(self, batch):
                calls.append(f"select:{batch['marker']}")
                return torch.zeros(1, 2)

        adapter = LeRobotPolicyAdapter(ModelSpec(policy_type="smolvla", runtime_mode="lerobot"))
        adapter.policy = FakePolicy()
        adapter.policy_config = object()
        adapter.preprocessor = lambda batch: calls.append("pre") or {**batch, "marker": "processed"}
        adapter.postprocessor = lambda action: calls.append("post") or (action + 1)

        output = adapter.infer(Observation(language_instruction="task"), capture_attention=False)

        self.assertEqual(calls, ["pre", "select:processed", "post"])
        self.assertEqual(output.action_chunk.tolist(), [[1.0, 1.0]])

    def test_lerobot_adapter_clears_cached_actions_before_select_action(self) -> None:
        calls: list[str] = []

        class FakePolicy:
            def __init__(self) -> None:
                self._action_queue = deque([torch.full((1, 2), 9.0)])
                self._queues = {"action": deque([torch.full((1, 2), 8.0)])}

            def select_action(self, batch):
                if self._action_queue:
                    return self._action_queue.popleft()
                if self._queues["action"]:
                    return self._queues["action"].popleft()
                calls.append("forward")
                return torch.ones(1, 2)

        adapter = LeRobotPolicyAdapter(ModelSpec(policy_type="smolvla", runtime_mode="lerobot"))
        adapter.policy = FakePolicy()
        adapter.policy_config = object()

        output = adapter.infer(Observation(language_instruction="task"), capture_attention=False)

        self.assertEqual(calls, ["forward"])
        self.assertEqual(output.action_chunk.tolist(), [[1.0, 1.0]])

    def test_lerobot_adapter_does_not_fabricate_attention_heatmaps(self) -> None:
        class FakePolicy:
            def select_action(self, batch):
                return torch.zeros(1, 2)

        adapter = LeRobotPolicyAdapter(ModelSpec(policy_type="smolvla", runtime_mode="lerobot"))
        adapter.policy = FakePolicy()
        adapter.policy_config = object()

        output = adapter.infer(
            Observation(
                language_instruction="task",
                frames={"observation.images.front": np.zeros((8, 8, 3), dtype=np.uint8)},
            ),
            capture_attention=True,
        )

        self.assertEqual(output.attention, [])
        self.assertIn("No model attention tensors were captured", output.warnings[0])


class LoraMetadataTests(unittest.TestCase):
    def test_detects_local_adapter_config(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as tmpdir:
            path = Path(tmpdir)
            (path / "adapter_config.json").write_text(
                '{"r": 16, "target_modules": ["q_proj", "v_proj"], "base_model_name_or_path": "lerobot/smolvla_base"}',
                encoding="utf-8",
            )
            metadata = detect_lora_metadata(str(path), merged=True)
            self.assertTrue(metadata.detected)
            self.assertEqual(metadata.rank, 16)
            self.assertEqual(metadata.target_modules, ["q_proj", "v_proj"])
            self.assertTrue(metadata.merged)


if __name__ == "__main__":
    unittest.main()
