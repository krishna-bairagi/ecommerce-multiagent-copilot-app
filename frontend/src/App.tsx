import { useCallback, useEffect, useState } from "react";
import { RotateCcw, Scale, Sparkles } from "lucide-react";
import {
  compareProductsApi,
  fetchProducts,
  fetchSessionSummary,
  sendChatMessage,
} from "./api";
import { AgentTracePanel } from "./components/AgentTracePanel";
import { CatalogSidebar } from "./components/CatalogSidebar";
import { ChatPane } from "./components/ChatPane";
import { ComparisonModal } from "./components/ComparisonModal";
import type {
  AgentTraceStep,
  ChatMessage,
  ComparisonTable,
  GuardrailStatus,
  Product,
  SessionSummaryResponse,
} from "./types";

function makeSessionId(): string {
  return `sess-${Math.random().toString(36).slice(2, 10)}`;
}

function nowTime(): string {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

const WELCOME_MESSAGE: ChatMessage = {
  id: "welcome",
  role: "assistant",
  timestamp: nowTime(),
  content:
    "Welcome to Atelier AI — your multi-agent home-decor shopping copilot. " +
    "Ask me to search sofas, lighting, rugs, coffee tables, wall art, or accent chairs; " +
    "compare products side by side; or style an entire room. Watch the live multi-agent trace and guardrail inspector on the right!",
};

export default function App() {
  const [sessionId, setSessionId] = useState<string>(() => makeSessionId());
  const [catalogProducts, setCatalogProducts] = useState<Product[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [styles, setStyles] = useState<string[]>([]);
  const [catalogQuery, setCatalogQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("All");
  const [selectedStyle, setSelectedStyle] = useState("All");
  const [catalogLoading, setCatalogLoading] = useState(true);

  const [selectedSkus, setSelectedSkus] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([WELCOME_MESSAGE]);
  const [sending, setSending] = useState(false);

  const [activeGuardrails, setActiveGuardrails] = useState<GuardrailStatus | null>(null);
  const [activeTrace, setActiveTrace] = useState<AgentTraceStep[]>([]);
  const [lastIntent, setLastIntent] = useState<string | null>(null);
  const [sessionSummary, setSessionSummary] = useState<SessionSummaryResponse | null>(null);

  const [activeComparison, setActiveComparison] = useState<ComparisonTable | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Load & filter catalog sidebar
  useEffect(() => {
    let cancelled = false;
    setCatalogLoading(true);
    fetchProducts({
      q: catalogQuery.trim() || undefined,
      category: selectedCategory,
      style: selectedStyle,
    })
      .then((data) => {
        if (cancelled) return;
        setCatalogProducts(data.products);
        setCategories(data.categories);
        setStyles(data.styles);
        setErrorBanner(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setErrorBanner(err instanceof Error ? err.message : "Failed to load catalog");
      })
      .finally(() => {
        if (!cancelled) setCatalogLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [catalogQuery, selectedCategory, selectedStyle]);

  const handleToggleCompare = useCallback((sku: string) => {
    setSelectedSkus((prev) => {
      if (prev.includes(sku)) {
        return prev.filter((item) => item !== sku);
      }
      if (prev.length >= 4) {
        return [...prev.slice(1), sku];
      }
      return [...prev, sku];
    });
  }, []);

  const handleSendMessage = useCallback(
    async (text: string) => {
      const userMsg: ChatMessage = {
        id: `u-${Date.now()}`,
        role: "user",
        content: text,
        timestamp: nowTime(),
      };
      setMessages((prev) => [...prev, userMsg]);
      setSending(true);
      setErrorBanner(null);

      try {
        const resp = await sendChatMessage({
          session_id: sessionId,
          message: text,
          selected_skus: selectedSkus,
        });

        const assistantMsg: ChatMessage = {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: resp.reply,
          timestamp: nowTime(),
          response: resp,
        };
        setMessages((prev) => [...prev, assistantMsg]);
        setActiveGuardrails(resp.guardrails);
        setActiveTrace(resp.agent_trace);
        setLastIntent(resp.intent);

        const summaryData = await fetchSessionSummary(sessionId);
        setSessionSummary(summaryData);
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : "Failed to reach backend API";
        setErrorBanner(message);
        setMessages((prev) => [
          ...prev,
          {
            id: `err-${Date.now()}`,
            role: "assistant",
            content: `Could not complete request: ${message}. Make sure the FastAPI backend is running on port 8000.`,
            timestamp: nowTime(),
          },
        ]);
      } finally {
        setSending(false);
      }
    },
    [sessionId, selectedSkus],
  );

  const handleOpenCompareFromSelection = useCallback(async () => {
    if (selectedSkus.length < 2) return;
    try {
      const table = await compareProductsApi(selectedSkus);
      setActiveComparison(table);
    } catch (err: unknown) {
      setErrorBanner(err instanceof Error ? err.message : "Comparison failed");
    }
  }, [selectedSkus]);

  const handleInspectDetails = useCallback(
    (product: Product) => {
      void handleSendMessage(`Tell me the details, dimensions, and materials for ${product.sku}`);
    },
    [handleSendMessage],
  );

  const handleResetSession = useCallback(() => {
    setSessionId(makeSessionId());
    setMessages([WELCOME_MESSAGE]);
    setActiveGuardrails(null);
    setActiveTrace([]);
    setLastIntent(null);
    setSessionSummary(null);
    setSelectedSkus([]);
    setActiveComparison(null);
    setErrorBanner(null);
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Sparkles size={18} />
          </div>
          <div>
            <div className="brand-title">Atelier AI</div>
            <div className="brand-subtitle">
              Multi-Agent Home-Decor E-Commerce Copilot
            </div>
          </div>
        </div>

        <div className="topbar-actions">
          <span className="pill-badge">Session: {sessionId}</span>
          {selectedSkus.length >= 2 && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={handleOpenCompareFromSelection}
            >
              <Scale size={13} />
              Compare ({selectedSkus.length})
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={handleResetSession}>
            <RotateCcw size={13} />
            New Session
          </button>
        </div>
      </header>

      {errorBanner && (
        <div
          style={{
            background: "#fbeae9",
            color: "#b6322b",
            padding: "8px 20px",
            fontSize: 12.5,
            borderBottom: "1px solid #ecc2bf",
          }}
        >
          <strong>Connection Notice:</strong> {errorBanner}
        </div>
      )}

      <main className="studio-grid">
        <CatalogSidebar
          products={catalogProducts}
          categories={categories}
          styles={styles}
          query={catalogQuery}
          selectedCategory={selectedCategory}
          selectedStyle={selectedStyle}
          selectedSkus={selectedSkus}
          loading={catalogLoading}
          onQueryChange={setCatalogQuery}
          onCategoryChange={setSelectedCategory}
          onStyleChange={setSelectedStyle}
          onToggleCompare={handleToggleCompare}
          onClearCompare={() => setSelectedSkus([])}
          onOpenCompare={handleOpenCompareFromSelection}
          onInspectDetails={handleInspectDetails}
        />

        <ChatPane
          messages={messages}
          sending={sending}
          selectedSkus={selectedSkus}
          onSendMessage={handleSendMessage}
          onToggleCompare={handleToggleCompare}
          onInspectDetails={handleInspectDetails}
          onOpenComparisonTable={setActiveComparison}
        />

        <AgentTracePanel
          guardrails={activeGuardrails}
          trace={activeTrace}
          summary={sessionSummary}
          lastIntent={lastIntent}
        />
      </main>

      <ComparisonModal
        comparison={activeComparison}
        onClose={() => setActiveComparison(null)}
      />
    </div>
  );
}
