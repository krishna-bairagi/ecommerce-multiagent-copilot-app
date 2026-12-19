export interface Dimensions {
  width_cm: number;
  depth_cm: number;
  height_cm: number;
}

export interface Product {
  sku: string;
  name: string;
  category: string;
  style: string;
  price: number;
  rating: number;
  review_count: number;
  in_stock: boolean;
  stock_count: number;
  colors: string[];
  materials: string[];
  dimensions: Dimensions;
  room_tags: string[];
  description: string;
  highlights: string[];
  image_accent: string;
}

export interface SearchMetadata {
  query: string;
  applied_filters: Record<string, unknown>;
  fallback_triggered: boolean;
  fallback_reason: string | null;
  relaxed_filters: string[];
  total_matches: number;
}

export interface GuardrailLayerResult {
  layer: string;
  passed: boolean;
  reason: string | null;
  confidence: number;
}

export interface GuardrailStatus {
  allowed: boolean;
  action: "allow" | "block";
  triggered_layer: string | null;
  reason: string | null;
  layers: GuardrailLayerResult[];
}

export interface AgentTraceStep {
  agent: string;
  status: "completed" | "blocked" | "skipped" | "fallback";
  latency_ms: number;
  summary: string;
  metadata: Record<string, unknown>;
}

export interface ComparisonAttributeRow {
  attribute: string;
  values: Record<string, string>;
}

export interface ComparisonTable {
  skus: string[];
  products: Product[];
  rows: ComparisonAttributeRow[];
  best_value_sku: string | null;
  highest_rated_sku: string | null;
  recommendation: string;
}

export interface RoomRecommendationItem {
  role: string;
  product: Product;
  rationale: string;
}

export interface RoomRecommendation {
  room_type: string;
  style: string;
  budget_target: number | null;
  total_price: number;
  palette: string[];
  items: RoomRecommendationItem[];
  design_notes: string;
}

export interface ChatResponse {
  session_id: string;
  intent: string;
  reply: string;
  products: Product[];
  comparison: ComparisonTable | null;
  room_recommendation: RoomRecommendation | null;
  search_metadata: SearchMetadata | null;
  guardrails: GuardrailStatus;
  agent_trace: AgentTraceStep[];
  conversation_summary: string;
  turn_count: number;
  llm_polished: boolean;
}

export interface ProductsListResponse {
  products: Product[];
  search_metadata: SearchMetadata;
  categories: string[];
  styles: string[];
}

export interface SessionSummaryResponse {
  session_id: string;
  turn_count: number;
  summary: string;
  preferences: {
    styles?: string[];
    categories?: string[];
    rooms?: string[];
    max_budget?: number | null;
  };
  recent_skus: string[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  response?: ChatResponse;
}
