# VLA Visualizer

Local research debugger for Vision-Language-Action policies. Version 1 is LeRobot-first: it loads `pi0`, `pi05`, and `smolvla` policy checkpoints, opens LeRobotDataset v3.0 datasets, captures model traces, and visualizes attention, layer changes, camera contribution, and language / vision / proprioception attribution.

The app is split into:

- `backend/`: FastAPI service plus a testable inference runtime.
- `frontend/`: React + TypeScript dashboard.
- `runs/`: generated trace sessions created at runtime.

## Current implementation status

- Real LeRobot runtime adapter is implemented behind a common `PolicyAdapter` interface.
- Real-model action labels are only taken from explicit dataset/model schema. If no trustworthy labels are available, action dimensions are displayed as `action_0`, `action_1`, and so on; pose labels such as `x/y/z/roll/pitch/yaw` are not assumed.
- Model loading defaults to `runtime_mode: "lerobot"`. Fake policy is isolated under `runtime_mode: "fake"` for developer testing only.
- Dataset replay uses `LeRobotDataset(repo_id=..., root=..., episodes=...)` and returns dataset features, camera keys, fps, task list, and state/action shapes to the UI.
- Missing model, dataset load failure, and model/dataset feature mismatch now return visible errors. The app no longer falls back to fake or synthetic data in the LeRobot user flow.
- LeRobot PEFT / LoRA adapter detection is implemented and the runtime applies adapters through `peft.PeftModel.from_pretrained` when `lora_adapter` is supplied.
- A deterministic fake policy is included for API, UI, trace, and attribution tests without loading large VLA checkpoints.
- The backend reports missing or broken dependencies in `/models/status`.
- The isolated `.venv` is expected to use the latest LeRobot release available from pip. During implementation this resolved to `lerobot 0.5.1`.
- LeRobot 0.5.1 has a Python 3.12 import issue in the unused `groot` package; the backend installs a local import guard before loading PI0/PI0.5/SmolVLA policies, without modifying LeRobot files.

## Backend

Install dependencies:

```powershell
python -m pip install -r backend/requirements.txt
```

For CUDA inference on Windows, use the CUDA-specific installer:

```powershell
.\scripts\install_backend_cuda.ps1
```

This installs the LeRobot-compatible CUDA wheel set verified here:

- `torch==2.10.0+cu128`
- `torchvision==0.25.0+cu128`
- `lerobot==0.5.1`
- `num2words` for the SmolVLM/SmolVLA processor
- `pyarrow<24`

Run:

```powershell
python -m uvicorn app.main:app --reload --app-dir backend --host 127.0.0.1 --port 8001
```

With the project `.venv` created:

```powershell
.\scripts\start_backend.ps1
```

Useful endpoints:

- `GET /models/status`
- `POST /models/load`
- `POST /inputs/dataset/open`
- `POST /inputs/live/start`
- `POST /inference/step`
- `GET /traces/{session_id}/step/{t}`
- `GET /traces/{session_id}/attention`
- `GET /traces/{session_id}/attribution`
- `WS /ws`

To load a real LeRobot policy:

```json
{
  "policy_type": "smolvla",
  "runtime_mode": "lerobot",
  "checkpoint": "lerobot/smolvla_base",
  "lora_adapter": null,
  "device": "cuda",
  "dtype": "auto",
  "camera_map": {},
  "state_schema": [],
  "action_schema": [],
  "merge_lora": false
}
```

For a LeRobot PEFT/LoRA model, keep the base policy in `checkpoint` and put the adapter folder or Hub repo id in `lora_adapter`.

To run without a real checkpoint, explicitly load developer fake mode:

```json
{
  "policy_type": "smolvla",
  "runtime_mode": "fake",
  "checkpoint": "fake",
  "camera_map": {
    "front": "observation.images.front",
    "wrist": "observation.images.wrist"
  },
  "state_schema": ["state_0", "state_1", "state_2"],
  "action_schema": ["action_0", "action_1", "action_2", "action_3", "action_4", "action_5", "action_6"]
}
```

Open a LeRobot dataset:

```json
{
  "repo_id": "user/my_dataset",
  "root": "C:\\path\\to\\local\\dataset",
  "episodes": [0],
  "revision": "v3.0",
  "download_videos": true,
  "video_backend": null
}
```

For Hub-only loading, omit `root`. For local loading, keep `repo_id` and provide the local dataset root. If `repo_id` is omitted, the backend only infers it when the local metadata includes a repo id or the path clearly follows an owner/repo layout.

## Frontend

Install dependencies:

```powershell
cd frontend
npm.cmd install
```

Run:

```powershell
npm.cmd run dev
```

Run both services in one development terminal:

```powershell
.\scripts\start_all.ps1
```

This starts the backend and frontend in the same terminal so logs and errors are visible while debugging. Keep the terminal open while developing; press `Ctrl+C` or close the terminal to stop both services.

The UI expects the backend at `http://127.0.0.1:8001` unless `VITE_API_BASE_URL` is set.

## Trace storage

Each inference step creates a session under `runs/<session_id>`:

- `metadata.json`
- `steps.jsonl`
- `step_<n>.json`
- `step_<n>_tensors.npz`
- `step_<n>_attribution.json`

Attribution is written as JSON in-process. Parquet export should be done as an offline conversion step because some Windows CUDA/PyArrow combinations can hard-crash the service process.

## Real model notes

The adapter supports:

- `pi0`: default checkpoint `lerobot/pi0_base`
- `pi05`: default checkpoint `lerobot/pi05_base`
- `smolvla`: default checkpoint `lerobot/smolvla_base`

For a LoRA model, provide the base checkpoint in `checkpoint` and the LeRobot PEFT adapter path or Hub repo id in `lora_adapter`.

The runtime uses LeRobot-native pre/post processor pipelines from the policy checkpoint when available, with a fallback to processors created from `policy.config`. Dataset replay keeps the original LeRobot keys, including:

- `observation.images.<camera>` tensors
- `observation.state`
- `task`

If a specific live/manual input needs different camera names, set `camera_map`. Dataset replay uses the feature keys returned by `LeRobotDataset` directly.
