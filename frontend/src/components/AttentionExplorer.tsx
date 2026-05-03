import { Eye, Image as ImageIcon, Layers } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { AttentionLayer, ImagePreview } from "../types";

interface Props {
  imagePreviews: ImagePreview[];
  attention: AttentionLayer[];
}

function clamp(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

function layerLabel(layer: AttentionLayer, index: number): string {
  const camera = layer.camera ? ` - ${layer.camera}` : " - global";
  return `${index + 1}. ${layer.layer} / ${layer.head}${camera}`;
}

function heatmapCells(heatmap: number[][]) {
  return heatmap.flatMap((row, rowIndex) =>
    row.map((value, columnIndex) => ({
      key: `${rowIndex}-${columnIndex}`,
      value: clamp(value),
    })),
  );
}

export function AttentionExplorer({ imagePreviews, attention }: Props) {
  const [selectedCamera, setSelectedCamera] = useState("");
  const [selectedAttentionIndex, setSelectedAttentionIndex] = useState(0);

  useEffect(() => {
    if (!imagePreviews.length) {
      setSelectedCamera("");
      return;
    }
    if (!imagePreviews.some((preview) => preview.camera === selectedCamera)) {
      setSelectedCamera(imagePreviews[0].camera);
    }
  }, [imagePreviews, selectedCamera]);

  useEffect(() => {
    if (selectedAttentionIndex >= attention.length) {
      setSelectedAttentionIndex(0);
    }
  }, [attention.length, selectedAttentionIndex]);

  const selectedImage = useMemo(
    () => imagePreviews.find((preview) => preview.camera === selectedCamera) ?? imagePreviews[0],
    [imagePreviews, selectedCamera],
  );
  const selectedAttention = attention[selectedAttentionIndex];
  const canOverlay = Boolean(selectedImage && selectedAttention?.camera && selectedAttention.camera === selectedImage.camera);
  const heatmap = selectedAttention?.heatmap ?? [];
  const heatRows = heatmap.length;
  const heatColumns = heatmap[0]?.length ?? 0;
  const cells = heatmapCells(heatmap);

  return (
    <section className="panel attention-panel">
      <div className="panel-title">
        <span>Image & Attention Explorer</span>
        <strong>{attention.length ? `${attention.length} layers` : "no attention"}</strong>
      </div>

      <div className="attention-layout">
        <div className="image-preview-column">
          <div className="subhead">
            <ImageIcon size={16} />
            <span>Model Images</span>
          </div>
          {imagePreviews.length === 0 ? <div className="empty">No model image yet</div> : null}
          <div className="thumbnail-list">
            {imagePreviews.map((preview) => (
              <button
                className={`thumbnail-button ${preview.camera === selectedImage?.camera ? "active" : ""}`}
                key={preview.camera}
                onClick={() => setSelectedCamera(preview.camera)}
                title={preview.camera}
              >
                <img src={preview.data_url} alt={preview.camera} />
                <span>{preview.camera}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="image-stage">
          {selectedImage ? (
            <>
              <div className="stage-frame">
                <div className="stage-image-wrap">
                  <img src={selectedImage.data_url} alt={selectedImage.camera} />
                  {canOverlay && heatRows > 0 && heatColumns > 0 ? (
                    <div
                      className="attention-overlay"
                      style={{
                        gridTemplateColumns: `repeat(${heatColumns}, 1fr)`,
                        gridTemplateRows: `repeat(${heatRows}, 1fr)`,
                      }}
                    >
                      {cells.map((cell) => (
                        <i key={cell.key} style={{ backgroundColor: `rgba(224, 167, 54, ${0.1 + cell.value * 0.72})` }} />
                      ))}
                    </div>
                  ) : null}
                </div>
              </div>
              <div className="image-meta">
                <span>{selectedImage.camera}</span>
                <span>{selectedImage.width} x {selectedImage.height}</span>
                <span>{selectedImage.shape.join(" x ")}</span>
                <span>{selectedImage.source ?? "observation"}</span>
              </div>
            </>
          ) : (
            <div className="empty">No model image yet</div>
          )}
        </div>

        <div className="attention-column">
          <div className="subhead">
            <Layers size={16} />
            <span>Attention Heatmap</span>
          </div>
          {attention.length ? (
            <>
              <select
                value={selectedAttentionIndex}
                onChange={(event) => setSelectedAttentionIndex(Number(event.target.value))}
                aria-label="Attention layer"
              >
                {attention.map((layer, index) => (
                  <option value={index} key={`${layer.layer}-${layer.head}-${layer.camera ?? "global"}-${index}`}>
                    {layerLabel(layer, index)}
                  </option>
                ))}
              </select>
              <div className="attention-layer-list">
                {attention.map((layer, index) => (
                  <button
                    className={index === selectedAttentionIndex ? "active" : ""}
                    key={`${layer.layer}-${layer.head}-${layer.camera ?? "global"}-${index}`}
                    onClick={() => setSelectedAttentionIndex(index)}
                    title={layerLabel(layer, index)}
                  >
                    <Eye size={14} />
                    <span>{layer.layer}</span>
                    <strong>{layer.camera ?? "global"}</strong>
                  </button>
                ))}
              </div>
              {heatRows > 0 && heatColumns > 0 ? (
                <div
                  className="heatmap-grid"
                  style={{
                    gridTemplateColumns: `repeat(${heatColumns}, 1fr)`,
                    gridTemplateRows: `repeat(${heatRows}, 1fr)`,
                  }}
                >
                  {cells.map((cell) => (
                    <i key={cell.key} style={{ backgroundColor: `rgba(17, 106, 123, ${0.08 + cell.value * 0.86})` }} />
                  ))}
                </div>
              ) : (
                <div className="empty">No attention captured</div>
              )}
              <div className="attention-meta">
                <span>{selectedAttention?.camera ? "camera overlay" : "global heatmap"}</span>
                <strong>{selectedAttention?.score.toFixed(4) ?? "0.0000"}</strong>
              </div>
            </>
          ) : (
            <div className="empty">No attention captured</div>
          )}
        </div>
      </div>
    </section>
  );
}
