import {
  Activity,
  Brain,
  CheckCircle2,
  Clock,
  ShieldCheck,
  ShieldX,
  XCircle,
} from "lucide-react";
import type {
  AgentTraceStep,
  GuardrailStatus,
  SessionSummaryResponse,
} from "../types";

interface AgentTracePanelProps {
  guardrails: GuardrailStatus | null;
  trace: AgentTraceStep[];
  summary: SessionSummaryResponse | null;
  lastIntent: string | null;
}

export function AgentTracePanel({
  guardrails,
  trace,
  summary,
  lastIntent,
}: AgentTracePanelProps) {
  const totalLatency = trace.reduce((acc, step) => acc + step.latency_ms, 0);

  return (
    <aside className="trace-panel" aria-label="Agent trace and guardrail inspector">
      <div className="panel-header">
        <h2 className="panel-title">
          <Activity size={14} />
          Live Agent Inspector
        </h2>
        {lastIntent && <span className="tag">{lastIntent}</span>}
      </div>

      <div className="trace-scroll">
        {/* Guardrail Inspector */}
        <div className="inspector-card">
          <div className="inspector-card-head">
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              {guardrails && !guardrails.allowed ? (
                <ShieldX size={15} color="#b6322b" />
              ) : (
                <ShieldCheck size={15} color="#236c49" />
              )}
              Guardrail Pipeline
            </span>
            {guardrails ? (
              <span
                className={`status-badge ${
                  guardrails.allowed ? "status-pass" : "status-block"
                }`}
              >
                {guardrails.allowed ? "ALLOW" : "BLOCKED"}
              </span>
            ) : (
              <span className="tag">Ready</span>
            )}
          </div>

          {guardrails ? (
            <div className="layer-list">
              {guardrails.layers.map((layer) => (
                <div key={layer.layer} className="layer-row">
                  <span style={{ fontWeight: 600 }}>
                    {layer.layer.replace("_", " ")}
                  </span>
                  <span
                    className={`status-badge ${
                      layer.passed ? "status-pass" : "status-block"
                    }`}
                  >
                    {layer.passed ? (
                      <>
                        <CheckCircle2 size={11} />
                        Pass
                      </>
                    ) : (
                      <>
                        <XCircle size={11} />
                        Block
                      </>
                    )}
                  </span>
                </div>
              ))}
              {guardrails.reason && (
                <div className="trace-step-summary" style={{ color: "#b6322b" }}>
                  {guardrails.reason}
                </div>
              )}
            </div>
          ) : (
            <div className="trace-step-summary">
              Send a message or click the Guardrail Demo chip to inspect prompt-injection,
              blocked-content, and topic-boundary checks in real time.
            </div>
          )}
        </div>

        {/* Multi-Agent Execution Trace */}
        <div className="inspector-card">
          <div className="inspector-card-head">
            <span>Execution Trace</span>
            <span className="latency-pill">
              <Clock size={10} style={{ display: "inline", marginRight: 3 }} />
              {totalLatency.toFixed(2)} ms
            </span>
          </div>

          {trace.length === 0 ? (
            <div className="trace-step-summary">
              Waiting for first turn. Agents logged here: Guardrails → RouterAgent →
              HybridSearch / Comparison / ProductDetails / RoomStyleAdvisor →
              SummaryMemoryAgent.
            </div>
          ) : (
            <div className="trace-timeline">
              {trace.map((step, idx) => (
                <div
                  key={`${step.agent}-${idx}`}
                  className={`trace-step ${step.status}`}
                >
                  <div className="trace-step-top">
                    <span>
                      {idx + 1}. {step.agent}
                    </span>
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <span
                        className={`status-badge ${
                          step.status === "blocked"
                            ? "status-block"
                            : step.status === "fallback"
                              ? "status-warn"
                              : "status-pass"
                        }`}
                      >
                        {step.status}
                      </span>
                      <span className="latency-pill">{step.latency_ms.toFixed(2)} ms</span>
                    </div>
                  </div>
                  <div className="trace-step-summary">{step.summary}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Running Conversation Summary */}
        <div className="inspector-card">
          <div className="inspector-card-head">
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <Brain size={15} color="#8a5634" />
              Running Memory Summary
            </span>
            <span className="tag">Turns: {summary?.turn_count ?? 0}</span>
          </div>

          <div className="summary-box">
            {summary?.summary ??
              "New shopping session — style, category, budget, and SKU context will accumulate here across turns."}
          </div>

          {summary && (
            <div className="pref-tags">
              {summary.preferences.styles?.map((s) => (
                <span key={`sty-${s}`} className="tag">
                  Style: {s}
                </span>
              ))}
              {summary.preferences.categories?.map((c) => (
                <span key={`cat-${c}`} className="tag">
                  {c}
                </span>
              ))}
              {summary.preferences.rooms?.map((r) => (
                <span key={`rm-${r}`} className="tag">
                  Room: {r}
                </span>
              ))}
              {summary.preferences.max_budget != null && (
                <span className="tag tag-rating">
                  Budget ≤ ${summary.preferences.max_budget.toLocaleString()}
                </span>
              )}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
