import { Activity } from "lucide-react";

interface Props {
  actionChunk: number[][];
  schema: string[];
}

export function ActionChart({ actionChunk, schema }: Props) {
  const dims = actionChunk[0]?.length ?? 0;
  const values = Array.from({ length: dims }, (_, dim) => actionChunk.map((row) => row[dim] ?? 0));
  const all = values.flat();
  const min = Math.min(...all, -1);
  const max = Math.max(...all, 1);
  const span = Math.max(max - min, 1e-6);

  return (
    <section className="panel action-panel">
      <div className="panel-title">
        <Activity size={18} />
        <span>Action Chunk</span>
      </div>
      {dims === 0 ? (
        <div className="empty">No action yet</div>
      ) : (
        <div className="action-grid">
          {values.map((series, dim) => (
            <div className="action-row" key={dim}>
              <span>{schema[dim] ?? `a${dim}`}</span>
              <div className="spark">
                {series.map((value, index) => (
                  <i
                    key={index}
                    style={{
                      height: `${16 + ((value - min) / span) * 42}px`,
                    }}
                    title={`${value.toFixed(4)}`}
                  />
                ))}
              </div>
              <strong>{series[0]?.toFixed(3)}</strong>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
