import { Scale, Search, SlidersHorizontal, Trash2 } from "lucide-react";
import type { Product } from "../types";
import { ProductCard } from "./ProductCard";

interface CatalogSidebarProps {
  products: Product[];
  categories: string[];
  styles: string[];
  query: string;
  selectedCategory: string;
  selectedStyle: string;
  selectedSkus: string[];
  loading: boolean;
  onQueryChange: (q: string) => void;
  onCategoryChange: (category: string) => void;
  onStyleChange: (style: string) => void;
  onToggleCompare: (sku: string) => void;
  onClearCompare: () => void;
  onOpenCompare: () => void;
  onInspectDetails: (product: Product) => void;
}

export function CatalogSidebar({
  products,
  categories,
  styles,
  query,
  selectedCategory,
  selectedStyle,
  selectedSkus,
  loading,
  onQueryChange,
  onCategoryChange,
  onStyleChange,
  onToggleCompare,
  onClearCompare,
  onOpenCompare,
  onInspectDetails,
}: CatalogSidebarProps) {
  return (
    <aside className="catalog-sidebar" aria-label="Product catalog">
      <div className="panel-header">
        <h2 className="panel-title">
          <SlidersHorizontal size={14} />
          Catalog ({products.length})
        </h2>
        <span className="tag">Curated Decor</span>
      </div>

      <div className="catalog-filters">
        <div className="search-input-wrap">
          <Search size={14} />
          <input
            type="text"
            className="search-input"
            placeholder="Search sofas, walnut, bouclé..."
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
          />
        </div>

        <select
          className="filter-select"
          value={selectedStyle}
          onChange={(e) => onStyleChange(e.target.value)}
          aria-label="Filter by style"
        >
          <option value="All">All Styles</option>
          {styles.map((style) => (
            <option key={style} value={style}>
              {style}
            </option>
          ))}
        </select>

        <div className="category-pills">
          {["All", ...categories].map((cat) => (
            <button
              key={cat}
              type="button"
              className={`category-pill ${selectedCategory === cat ? "active" : ""}`}
              onClick={() => onCategoryChange(cat)}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      <div className="catalog-list">
        {loading ? (
          <div className="product-meta" style={{ padding: 12 }}>
            Loading curated catalog...
          </div>
        ) : products.length === 0 ? (
          <div className="product-meta" style={{ padding: 12 }}>
            No catalog items match those filters.
          </div>
        ) : (
          products.map((product) => (
            <ProductCard
              key={product.sku}
              product={product}
              selectedForCompare={selectedSkus.includes(product.sku)}
              onToggleCompare={onToggleCompare}
              onInspectDetails={onInspectDetails}
              compact
            />
          ))
        )}
      </div>

      {selectedSkus.length > 0 && (
        <div className="compare-tray">
          <div className="compare-tray-info">
            {selectedSkus.length} selected (max 4)
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={onClearCompare}
              title="Clear selected products"
            >
              <Trash2 size={12} />
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={selectedSkus.length < 2}
              onClick={onOpenCompare}
            >
              <Scale size={12} />
              Compare ({selectedSkus.length})
            </button>
          </div>
        </div>
      )}
    </aside>
  );
}
