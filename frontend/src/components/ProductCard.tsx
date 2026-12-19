import { Info, Ruler, Star } from "lucide-react";
import type { Product } from "../types";

interface ProductCardProps {
  product: Product;
  selectedForCompare: boolean;
  onToggleCompare: (sku: string) => void;
  onInspectDetails: (product: Product) => void;
  compact?: boolean;
}

export function ProductCard({
  product,
  selectedForCompare,
  onToggleCompare,
  onInspectDetails,
  compact = false,
}: ProductCardProps) {
  const dims = `${product.dimensions.width_cm}×${product.dimensions.depth_cm}×${product.dimensions.height_cm} cm`;

  return (
    <article className={`product-card ${selectedForCompare ? "selected" : ""}`}>
      <div
        className="product-swatch-bar"
        style={{ backgroundColor: product.image_accent }}
      />
      <div className="product-body">
        <div className="product-top-row">
          <h4 className="product-name">{product.name}</h4>
          <span className="product-price">${product.price.toLocaleString()}</span>
        </div>

        <div className="product-tags">
          <span className="tag">{product.style}</span>
          <span className="tag">{product.category}</span>
          <span className="tag tag-rating">
            <Star size={10} style={{ display: "inline", marginRight: 2 }} />
            {product.rating.toFixed(1)} ({product.review_count})
          </span>
          {!product.in_stock && <span className="tag tag-out">Out of Stock</span>}
        </div>

        <div className="product-meta">
          <Ruler size={11} style={{ display: "inline", marginRight: 4 }} />
          {dims} · {product.materials.slice(0, 2).join(", ")}
        </div>

        {!compact && (
          <div className="product-meta" style={{ color: "#4d463e" }}>
            {product.description}
          </div>
        )}

        <div className="product-actions">
          <label className="compare-checkbox">
            <input
              type="checkbox"
              checked={selectedForCompare}
              onChange={() => onToggleCompare(product.sku)}
            />
            Compare
          </label>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onInspectDetails(product)}
            title={`Ask copilot about ${product.sku}`}
          >
            <Info size={12} />
            Details
          </button>
        </div>
      </div>
    </article>
  );
}
