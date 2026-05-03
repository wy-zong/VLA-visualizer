from __future__ import annotations

import asyncio
from time import perf_counter
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from .logging_utils import configure_logging, tail_log
from .model_runtime import RuntimeService
from .schemas import DatasetOpenRequest, InferenceRequest, LiveStartRequest, ModelSpec, TraceStepResponse, WebSocketEvent

logger = configure_logging()

class WebSocketHub:
    def __init__(self) -> None:
        self.connections: set[WebSocket] = set()
        self.queue: asyncio.Queue[WebSocketEvent] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self.connections.discard(websocket)

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(WebSocketEvent(type=event_type, payload=payload))
        except RuntimeError:
            pass

    async def pump(self) -> None:
        while True:
            event = await self.queue.get()
            dead: list[WebSocket] = []
            for websocket in self.connections:
                try:
                    await websocket.send_json(event.model_dump())
                except Exception:
                    dead.append(websocket)
            for websocket in dead:
                self.disconnect(websocket)


hub = WebSocketHub()
runtime = RuntimeService(event_callback=hub.publish)

app = FastAPI(title="VLA Visualizer API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled request error %s %s", request.method, request.url.path)
        raise
    elapsed_ms = (perf_counter() - started) * 1000.0
    logger.info("%s %s -> %s %.1fms", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.on_event("startup")
async def startup() -> None:
    if hub._task is None:
        hub._task = asyncio.create_task(hub.pump())


@app.get("/health")
def health() -> dict[str, str]:
    return {"ok": "true"}


@app.get("/")
def root():
    return RedirectResponse("http://127.0.0.1:5173/")


@app.get("/logs/backend")
def backend_logs(lines: int = 200) -> dict[str, Any]:
    return {"lines": tail_log(lines)}


@app.get("/models/status")
def model_status():
    return runtime.model_status()


@app.post("/models/load")
def load_model(spec: ModelSpec):
    status = runtime.load_model(spec)
    if status.error:
        return status
    return status


@app.post("/inputs/dataset/open")
def open_dataset(request: DatasetOpenRequest):
    try:
        return runtime.open_dataset(request)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Dataset open failed")
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/inputs/live/start")
def start_live(request: LiveStartRequest):
    return runtime.start_live(request)


@app.post("/inference/step")
def inference_step(request: InferenceRequest):
    try:
        return runtime.inference_step(request)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference step failed")
        runtime.emit("inference_error", {"error": f"{type(exc).__name__}: {exc}"})
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc


@app.get("/traces/{session_id}/step/{step_index}")
def trace_step(session_id: str, step_index: int):
    try:
        return TraceStepResponse(session_id=session_id, step_index=step_index, data=runtime.trace_step(session_id, step_index))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/traces/{session_id}/attention")
def trace_attention(session_id: str, step_index: int = 0):
    try:
        return runtime.trace_attention(session_id, step_index)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/traces/{session_id}/attribution")
def trace_attribution(session_id: str, step_index: int = 0):
    try:
        return runtime.trace_attribution(session_id, step_index)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await hub.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(websocket)
