import { AlertTriangle, CheckCircle2, Cpu, LoaderCircle } from "lucide-react";
import type { ModelStatus } from "../types";

interface Props {
  status: ModelStatus | null;
  loading: boolean;
}

export function StatusPanel({ status, loading }: Props) {
  const ready = status?.loaded && !status.error;

  return (
    <section className="panel status-panel">
      <div className="panel-title">
        <Cpu size={18} />
        <span>Runtime</span>
        {loading ? <LoaderCircle className="spin" size={16} /> : null}
      </div>
      <div className={`runtime-state ${ready ? "ok" : "warn"}`}>
        {ready ? <CheckCircle2 size={18} /> : <AlertTriangle size={18} />}
        <div>
          <strong>{ready ? "Model loaded" : "Model not ready"}</strong>
          <span>{status?.resolved_checkpoint ?? status?.error ?? (status ? "No model loaded" : "Backend status pending")}</span>
        </div>
      </div>

      {status?.active_model ? (
        <div className="kv-grid">
          <span>Mode</span>
          <strong>{status.active_model.runtime_mode}</strong>
          <span>Policy</span>
          <strong>{status.active_model.policy_type}</strong>
          <span>Base</span>
          <strong>{status.active_model.checkpoint ?? status.resolved_checkpoint ?? "default"}</strong>
          <span>Device</span>
          <strong>{status.active_model.device}</strong>
          <span>DType</span>
          <strong>{status.active_model.dtype}</strong>
          <span>LoRA</span>
          <strong>{status.lora?.detected ? status.lora.source : "none"}</strong>
          {status.lora?.detected ? (
            <>
              <span>Rank</span>
              <strong>{status.lora.rank ?? "n/a"}</strong>
              <span>Targets</span>
              <strong>{status.lora.target_modules.join(", ") || "n/a"}</strong>
            </>
          ) : null}
        </div>
      ) : null}

      <div className="env-grid">
        {status?.environment.map((check) => (
          <div key={check.name} className={`env-chip ${check.ok ? "ok" : "bad"}`} title={check.detail ?? check.version ?? ""}>
            <span>{check.name}</span>
            <strong>{check.ok ? "ok" : "missing"}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}
