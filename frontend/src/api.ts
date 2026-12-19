import type {
  ChatResponse,
  ComparisonTable,
  ProductsListResponse,
  SessionSummaryResponse,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchProducts(params: {
  q?: string;
  category?: string;
  style?: string;
}): Promise<ProductsListResponse> {
  const sp = new URLSearchParams();
  if (params.q) sp.set("q", params.q);
  if (params.category && params.category !== "All") sp.set("category", params.category);
  if (params.style && params.style !== "All") sp.set("style", params.style);
  const qs = sp.toString();
  return requestJson<ProductsListResponse>(`/api/products${qs ? `?${qs}` : ""}`);
}

export async function sendChatMessage(payload: {
  session_id: string;
  message: string;
  selected_skus: string[];
}): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/api/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function compareProductsApi(skus: string[]): Promise<ComparisonTable> {
  return requestJson<ComparisonTable>("/api/compare", {
    method: "POST",
    body: JSON.stringify({ skus }),
  });
}

export async function fetchSessionSummary(sessionId: string): Promise<SessionSummaryResponse> {
  return requestJson<SessionSummaryResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/summary`);
}
