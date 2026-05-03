import { Database, Gauge, Play, RefreshCw, RotateCcw, Save, Settings2, Video } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { getModelStatus, loadModel, openDataset, runInference, startLive, websocketUrl } from "./api";
import { ActionChart } from "./components/ActionChart";
import { AttentionExplorer } from "./components/AttentionExplorer";
import { ContributionBars } from "./components/ContributionBars";
import { StatusPanel } from "./components/StatusPanel";
import type { DatasetOpenResponse, InferenceResponse, InputMode, ModelSpec, ModelStatus, WebSocketEvent } from "./types";

const DEFAULT_SPEC: ModelSpec = {
  policy_type: "smolvla",
  runtime_mode: "lerobot",
  checkpoint: "lerobot/smolvla_base",
  lora_adapter: "",
  device: "auto",
  dtype: "auto",
  camera_map: {},
  state_schema: [],
  action_schema: [],
  merge_lora: false,
};

function parseNumbers(text: string): number[] {
  return text
    .split(",")
    .map((value) => Number(value.trim()))
    .filter((value) => Number.isFinite(value));
}

function parseEpisodes(text: string): number[] | undefined {
  const episodes = parseNumbers(text).map((value) => Math.trunc(value));
  return episodes.length ? episodes : undefined;
}

function featureSchema(features: Record<string, unknown>, key: string, prefix: string): string[] {
  const feature = features[key];
  if (!feature || typeof feature !== "object") return [];
  const record = feature as { names?: unknown; shape?: unknown };
  if (Array.isArray(record.names)) return record.names.map(String);
  if (record.names && typeof record.names === "object") {
    return Object.values(record.names as Record<string, unknown>)
      .flatMap((value) => (Array.isArray(value) ? value : [value]))
      .map(String);
  }
  if (Array.isArray(record.shape) && typeof record.shape[0] === "number") {
    return Array.from({ length: record.shape[0] }, (_, index) => `${prefix}_${index}`);
  }
  return [];
}

function lastPathSegment(key: string): string {
  const parts = key.split(".");
  return parts[parts.length - 1] || key;
}

export function App() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [spec, setSpec] = useState<ModelSpec>(DEFAULT_SPEC);
  const [inputMode, setInputMode] = useState<InputMode>("dataset");
  const [language, setLanguage] = useState("");
  const [stateText, setStateText] = useState("");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [stepIndex, setStepIndex] = useState(0);
  const [result, setResult] = useState<InferenceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [events, setEvents] = useState<WebSocketEvent[]>([]);
  const [datasetRoot, setDatasetRoot] = useState("");
  const [datasetRepo, setDatasetRepo] = useState("");
  const [datasetEpisodes, setDatasetEpisodes] = useState("");
  const [datasetRevision, setDatasetRevision] = useState("");
  const [videoBackend, setVideoBackend] = useState("");
  const [downloadVideos, setDownloadVideos] = useState(true);
  const [datasetInfo, setDatasetInfo] = useState<DatasetOpenResponse | null>(null);
  const [liveCameras, setLiveCameras] = useState("");
  const [liveReady, setLiveReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void refreshStatus();
    const socket = new WebSocket(websocketUrl());
    socket.onmessage = (event) => {
      const item = JSON.parse(event.data) as WebSocketEvent;
      setEvents((current) => [item, ...current].slice(0, 8));
    };
    return () => socket.close();
  }, []);

  const stateValues = useMemo(() => parseNumbers(stateText), [stateText]);
  const modelReady = Boolean(status?.loaded && !status.error);
  const canRun =
    modelReady &&
    !loading &&
    (inputMode === "dataset" ? Boolean(datasetInfo?.opened) : inputMode === "live" ? liveReady : true);

  async function refreshStatus() {
    try {
      setStatus(await getModelStatus());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  function resetModelForm() {
    setSpec(DEFAULT_SPEC);
    setSessionId(null);
    setStepIndex(0);
    setResult(null);
    setError(null);
  }

  async function handleLoadModel() {
    setLoading(true);
    setError(null);
    try {
      const payload: ModelSpec = {
        ...spec,
        runtime_mode: "lerobot",
        checkpoint: spec.checkpoint || null,
        lora_adapter: spec.lora_adapter || null,
        action_schema: [],
      };
      const next = await loadModel(payload);
      setStatus(next);
      if (next.error) setError(next.error);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleOpenDataset() {
    setLoading(true);
    setError(null);
    try {
      const response = await openDataset({
        repo_id: datasetRepo || undefined,
        root: datasetRoot || undefined,
        episodes: parseEpisodes(datasetEpisodes),
        revision: datasetRevision || undefined,
        video_backend: videoBackend || undefined,
        download_videos: downloadVideos,
        task: language,
      });
      setDatasetInfo(response);
      setInputMode("dataset");
      setSessionId(null);
      setStepIndex(0);
      setResult(null);
      setSpec((current) => {
        const stateSchema = featureSchema(response.features, "observation.state", "state");
        const actionSchema = featureSchema(response.features, "action", "action");
        return {
          ...current,
          camera_map: Object.fromEntries(response.camera_keys.map((key) => [lastPathSegment(key), key])),
          state_schema: stateSchema.length ? stateSchema : current.state_schema,
          action_schema: actionSchema.length ? actionSchema : current.action_schema,
        };
      });
    } catch (err) {
      setDatasetInfo(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleStartLive() {
    setLoading(true);
    setError(null);
    try {
      const camera_indices = Object.fromEntries(
        liveCameras
          .split(",")
          .map((pair) => pair.split(":"))
          .filter(([name, index]) => name && index !== undefined)
          .map(([name, index]) => [name.trim(), Number(index.trim())]),
      );
      await startLive({ camera_indices, default_task: language, state_schema: spec.state_schema });
      setLiveReady(true);
    } catch (err) {
      setLiveReady(false);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleInference() {
    setLoading(true);
    setError(null);
    try {
      const response = await runInference({
        session_id: sessionId,
        input_mode: inputMode,
        step_index: null,
        language_instruction: inputMode === "dataset" ? "" : language,
        state: inputMode === "dataset" ? [] : stateValues,
        frames: {},
        run_attribution: true,
        capture_attention: true,
        seed: 0,
      });
      setResult(response);
      setSessionId(response.session_id);
      setStepIndex(response.step_index + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <h1>VLA Visualizer</h1>
          <p>LeRobot PI0 / PI0.5 / SmolVLA inference debugger</p>
        </div>
        <button className="icon-button" onClick={refreshStatus} title="Refresh backend status">
          <RefreshCw size={18} />
        </button>
      </header>

      {error ? <div className="error-banner">{error}</div> : null}

      <div className="layout">
        <aside className="sidebar">
          <StatusPanel status={status} loading={loading} />

          <section className="panel">
            <div className="panel-title">
              <Settings2 size={18} />
              <span>Model</span>
            </div>
            <label>
              Policy
              <select value={spec.policy_type} onChange={(event) => setSpec({ ...spec, policy_type: event.target.value as ModelSpec["policy_type"] })}>
                <option value="smolvla">smolvla</option>
                <option value="pi0">pi0</option>
                <option value="pi05">pi05</option>
              </select>
            </label>
            <label>
              Base checkpoint
              <input value={spec.checkpoint ?? ""} onChange={(event) => setSpec({ ...spec, checkpoint: event.target.value })} />
            </label>
            <label>
              LeRobot LoRA adapter
              <input value={spec.lora_adapter ?? ""} onChange={(event) => setSpec({ ...spec, lora_adapter: event.target.value })} />
            </label>
            <div className="two-col">
              <label>
                Device
                <select value={spec.device} onChange={(event) => setSpec({ ...spec, device: event.target.value })}>
                  <option value="auto">auto</option>
                  <option value="cuda">cuda</option>
                  <option value="cpu">cpu</option>
                </select>
              </label>
              <label>
                DType
                <select value={spec.dtype} onChange={(event) => setSpec({ ...spec, dtype: event.target.value as ModelSpec["dtype"] })}>
                  <option value="auto">auto</option>
                  <option value="float32">float32</option>
                  <option value="float16">float16</option>
                  <option value="bfloat16">bfloat16</option>
                </select>
              </label>
            </div>
            <div className="toggle-row">
              <label>
                <input type="checkbox" checked={spec.merge_lora} onChange={(event) => setSpec({ ...spec, merge_lora: event.target.checked })} />
                Merge LoRA
              </label>
            </div>
            <div className="button-row">
              <button className="primary" onClick={handleLoadModel} disabled={loading}>
                <Save size={17} />
                Load Model
              </button>
              <button onClick={resetModelForm} disabled={loading}>
                <RotateCcw size={17} />
                Reset Form
              </button>
            </div>
          </section>
        </aside>

        <section className="workspace">
          <section className="panel control-panel">
            <div className="panel-title">
              <Gauge size={18} />
              <span>Inference</span>
            </div>
            <div className="segmented">
              {(["dataset", "live"] as InputMode[]).map((mode) => (
                <button key={mode} className={inputMode === mode ? "active" : ""} onClick={() => setInputMode(mode)}>
                  {mode === "dataset" ? <Database size={16} /> : <Video size={16} />}
                  {mode}
                </button>
              ))}
            </div>

            {inputMode === "dataset" ? (
              <div className="dataset-loader">
                <div className="control-grid">
                  <label>
                    Dataset repo_id
                    <input value={datasetRepo} onChange={(event) => setDatasetRepo(event.target.value)} />
                  </label>
                  <label>
                    Local root
                    <input value={datasetRoot} onChange={(event) => setDatasetRoot(event.target.value)} />
                  </label>
                  <label>
                    Episodes
                    <input value={datasetEpisodes} onChange={(event) => setDatasetEpisodes(event.target.value)} />
                  </label>
                  <label>
                    Revision
                    <input value={datasetRevision} onChange={(event) => setDatasetRevision(event.target.value)} />
                  </label>
                  <label>
                    Video backend
                    <input value={videoBackend} onChange={(event) => setVideoBackend(event.target.value)} />
                  </label>
                  <label className="checkbox-line">
                    <input type="checkbox" checked={downloadVideos} onChange={(event) => setDownloadVideos(event.target.checked)} />
                    Download videos
                  </label>
                </div>
                <button onClick={handleOpenDataset} disabled={loading}>
                  <Database size={17} />
                  Open LeRobot Dataset
                </button>
                {datasetInfo ? (
                  <div className="dataset-summary">
                    <span>Rows</span>
                    <strong>{datasetInfo.rows ?? "n/a"}</strong>
                    <span>Cameras</span>
                    <strong>{datasetInfo.camera_keys.join(", ") || "none"}</strong>
                    <span>State</span>
                    <strong>{datasetInfo.state_shape?.join(" x ") ?? "n/a"}</strong>
                    <span>Action</span>
                    <strong>{datasetInfo.action_shape?.join(" x ") ?? "n/a"}</strong>
                    <span>FPS</span>
                    <strong>{datasetInfo.fps ?? "n/a"}</strong>
                    <span>Tasks</span>
                    <strong>{datasetInfo.tasks.slice(0, 3).join(" | ") || "n/a"}</strong>
                  </div>
                ) : null}
              </div>
            ) : null}

            {inputMode === "live" ? (
              <div className="control-grid">
                <label>
                  Language
                  <input value={language} onChange={(event) => setLanguage(event.target.value)} />
                </label>
                <label>
                  Proprio state
                  <input value={stateText} onChange={(event) => setStateText(event.target.value)} />
                </label>
                <label>
                  Cameras
                  <input value={liveCameras} onChange={(event) => setLiveCameras(event.target.value)} />
                </label>
                <button onClick={handleStartLive} disabled={loading}>
                  <Video size={17} />
                  Start Live
                </button>
              </div>
            ) : null}

            <button className="primary run-button" onClick={handleInference} disabled={!canRun}>
              <Play size={18} />
              Run Step
            </button>
          </section>

          {result?.warnings.length ? (
            <section className="panel warning-panel">
              {result.warnings.map((warning, index) => (
                <span key={`${warning}-${index}`}>{warning}</span>
              ))}
            </section>
          ) : null}

          <div className="analysis-grid">
            <ActionChart actionChunk={result?.action_chunk ?? []} schema={result?.action_schema ?? spec.action_schema} />
            <ContributionBars title="Camera Contribution" items={result?.attribution?.cameras ?? []} />
            <ContributionBars title="Modality Contribution" items={result?.attribution?.modalities ?? []} />
          </div>
          <AttentionExplorer imagePreviews={result?.image_previews ?? []} attention={result?.attention_summary ?? []} />

          <section className="panel timeline-panel">
            <div className="panel-title">
              <span>Trace</span>
              <strong>{result ? `${result.session_id} / step ${result.step_index}` : "no session"}</strong>
            </div>
            <div className="trace-meta">
              <span>{result?.trace_path ?? "No trace written yet"}</span>
              <span>{result ? `total ${result.timings_ms.total?.toFixed(1) ?? "0.0"} ms` : ""}</span>
            </div>
            <div className="event-stream">
              {events.map((event, index) => (
                <code key={`${event.type}-${index}`}>{event.type}</code>
              ))}
            </div>
          </section>
        </section>
      </div>
    </main>
  );
}
