import type { Contribution } from "../types";

interface Props {
  title: string;
  items: Contribution[];
}

export function ContributionBars({ title, items }: Props) {
  return (
    <section className="panel">
      <div className="panel-title">
        <span>{title}</span>
      </div>
      <div className="bars">
        {items.length === 0 ? <div className="empty">No attribution yet</div> : null}
        {items.map((item) => (
          <div className={`bar-row ${item.available ? "" : "disabled"}`} key={item.key}>
            <div className="bar-label">
              <span>{item.key}</span>
              <strong>{item.available ? `${item.percent.toFixed(1)}%` : "n/a"}</strong>
            </div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.max(0, Math.min(100, item.percent))}%` }} />
            </div>
            <small>{item.available ? `delta ${item.delta.toFixed(4)}` : item.reason}</small>
          </div>
        ))}
      </div>
    </section>
  );
}
