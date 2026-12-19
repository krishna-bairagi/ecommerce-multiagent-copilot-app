import { Award, Scale, Sparkles, X } from "lucide-react";
import type { ComparisonTable } from "../types";

interface ComparisonModalProps {
  comparison: ComparisonTable | null;
  onClose: () => void;
}

export function ComparisonModal({ comparison, onClose }: ComparisonModalProps) {
  if (!comparison) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Side-by-side product comparison"
      onClick={onClose}
    >
      <div className="modal-sheet" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Scale size={18} color="#8a5634" />
            <h3 style={{ margin: 0, fontSize: 16 }}>
              Side-by-Side Product Comparison ({comparison.products.length} items)
            </h3>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={onClose}
            aria-label="Close comparison"
          >
            <X size={15} />
            Close
          </button>
        </div>

        <div className="modal-body">
          <div className="verdict-box">
            <strong>Copilot Recommendation:</strong> {comparison.recommendation}
          </div>

          <div style={{ overflowX: "auto" }}>
            <table className="compare-table">
              <thead>
                <tr>
                  <th>Specification</th>
                  {comparison.products.map((product) => (
                    <th key={product.sku}>
                      <div
                        style={{
                          height: 6,
                          borderRadius: 99,
                          backgroundColor: product.image_accent,
                          marginBottom: 8,
                        }}
                      />
                      <div>{product.name}</div>
                      <div style={{ fontSize: 11, color: "#655e54", fontWeight: 500 }}>
                        {product.sku}
                      </div>
                      <div className="winner-badges">
                        {comparison.best_value_sku === product.sku && (
                          <span className="status-badge status-pass">
                            <Sparkles size={10} />
                            Best Value
                          </span>
                        )}
                        {comparison.highest_rated_sku === product.sku && (
                          <span className="status-badge status-warn">
                            <Award size={10} />
                            Top Rated
                          </span>
                        )}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {comparison.rows.map((row) => (
                  <tr key={row.attribute}>
                    <th>{row.attribute}</th>
                    {comparison.products.map((product) => (
                      <td key={`${row.attribute}-${product.sku}`}>
                        {row.values[product.sku] ?? "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
