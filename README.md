# Atelier AI — Multi-Agent Home-Decor E-Commerce Copilot

[![Live Demo](https://img.shields.io/badge/Live%20Demo-ecommerce--multiagent--copilot--app.vercel.app-111827?style=flat&logo=vercel&logoColor=white)](https://ecommerce-multiagent-copilot-app.vercel.app)

A full-stack AI-powered multi-agent conversational shopping assistant built with **FastAPI**, **React**, **TypeScript**, and **Vite**. Designed for production observability and zero-key local execution, it combines a curated 26-item home-decor catalog, hybrid BM25 + dense feature-vector search with progressive filter fallback, side-by-side product comparison, cohesive room-style curation, multi-turn conversation summarization, and a 3-layer safety & scope guardrail pipeline — all surfaced in a live **Multi-Agent Execution Trace & Guardrail Inspector** UI.

## Architecture

```mermaid
flowchart LR
    subgraph Frontend["Frontend SPA (React + TypeScript + Vite)"]
        UI["Conversational Copilot & Quick Chips"]
        CAT["Browseable Catalog & Compare Tray"]
        CMP["Side-by-Side Comparison Modal"]
        INS["Live Agent Trace & Guardrail Inspector"]
    end

    subgraph API["FastAPI REST Layer (backend/app/main.py)"]
        CHAT["POST /api/chat"]
        PROD["GET /api/products & /api/products/{sku}"]
        COMP["POST /api/compare"]
        SUM["GET /api/sessions/{id}/summary"]
    end

    subgraph Agents["Stateful Multi-Agent Orchestrator (backend/app/agents.py)"]
        GRD["GuardrailPipeline<br/>(Injection · Safety · Topic)"]
        RTR["RouterAgent<br/>(Intent + Filter Extraction)"]
        SRCH["HybridSearchAgent<br/>(BM25 + Cosine + Fallback)"]
        CMPA["ComparisonAgent"]
        DETA["ProductDetailsAgent"]
        ROOM["RoomStyleAdvisorAgent"]
        MEM["SummaryMemoryAgent<br/>(Rolling Session State)"]
    end

    UI --> CHAT
    CAT --> PROD
    CMP --> COMP
    INS --> SUM

    CHAT --> GRD
    GRD -- "Blocked" --> MEM
    GRD -- "Allowed" --> RTR
    RTR --> SRCH
    RTR --> CMPA
    RTR --> DETA
    RTR --> ROOM
    SRCH --> MEM
    CMPA --> MEM
    DETA --> MEM
    ROOM --> MEM
    MEM --> INS
```

## Key Features

- **6 Specialized Agents with Live Trace Telemetry**:
  - `RouterAgent`: Classifies intent (`search`, `compare`, `details`, `room_design`, `help`) and extracts structured filters (category, style, min/max price, room type, SKUs).
  - `HybridSearchAgent`: Ranks 26 curated home-decor items across 6 categories (**Sofas, Lighting, Rugs, Coffee Tables, Wall Art, Accent Chairs**) using combined **BM25 lexical scoring + dense concept/n-gram cosine similarity**, with **progressive fallback** that relaxes strict price/style filters when `< 2` exact matches exist and transparently explains what was relaxed.
  - `ComparisonAgent`: Generates structured side-by-side comparison tables across 2–4 SKUs (price, style, rating, dimensions, materials, colors, stock) with **Best Value** and **Top Rated** badges.
  - `ProductDetailsAgent`: Surfaces full product specifications, stock availability, highlights, and style-matched complementary pairings.
  - `RoomStyleAdvisorAgent`: Curates multi-piece room bundles (anchor seating, table, rug, lighting, wall art) tailored to room type, style, color palette, and optional budget target.
  - `SummaryMemoryAgent`: Maintains rolling per-session conversation summaries, extracted user preferences, and shortlisted SKUs across turns.
- **Multi-Layer Guardrail Pipeline**:
  - **Prompt Injection Detection**: Blocks instruction overrides, system-prompt exfiltration, jailbreaks, and script/SQL payloads.
  - **Blocked Content Filter**: Rejects dangerous, illegal, or abusive requests.
  - **Topic Boundary Check**: Keeps the assistant focused on home decor, furniture shopping, and interior design.
- **Zero-Key Out of the Box + Optional LLM Polish**: Deterministic offline synthesis runs immediately with zero API keys; set `ENABLE_LLM_POLISH=true` with `OPENAI_API_KEY` or `GEMINI_API_KEY` to enable optional natural-language response polishing.
- **Crisp Full-Stack Studio UI**: 3-column workspace with browseable catalog sidebar, inline product & room-bundle cards, side-by-side comparison modal, quick-prompt chips (including progressive fallback and guardrail demos), and live trace + latency inspector.

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
cp .env.example .env
docker compose up --build
```

- **Frontend UI**: http://localhost:8080
- **Backend API & Swagger Docs**: http://localhost:8000/docs

### Option 2: Local Development

#### 1. Backend (FastAPI + Python 3.12)

```bash
uv venv --python 3.12 backend/.venv
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt

cd backend
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Run backend tests and linter:

```bash
cd backend
.venv/bin/pytest -v
.venv/bin/ruff check app tests
```

#### 2. Frontend (React + TypeScript + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 (Vite proxies `/api/*` to `http://localhost:8000`).

Type-check and build for production:

```bash
cd frontend
npx tsc --noEmit
npm run build
```

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check, catalog count, categories, styles, and LLM polish mode |
| `GET` | `/api/products` | Browse or hybrid-search products (`?q=&category=&style=&max_price=&in_stock=`) |
| `GET` | `/api/products/{sku}` | Fetch full specifications for a single product SKU |
| `POST` | `/api/compare` | Compare 2–4 product SKUs side by side (`{"skus": ["LGT-SCA-001", "LGT-SCA-002"]}`) |
| `POST` | `/api/chat` | Execute the multi-agent pipeline (`session_id`, `message`, `selected_skus`) |
| `GET` | `/api/sessions/{session_id}/summary` | Retrieve rolling conversation summary, preferences, and shortlisted SKUs |

### Example `POST /api/chat` Request

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-1",
    "message": "Mid-century sofa under $1200",
    "selected_skus": []
  }'
```

## Project Structure

```text
ecommerce-multiagent-copilot-app/
├── backend/
│   ├── app/
│   │   ├── models.py        # Pydantic v2 domain & telemetry schemas
│   │   ├── catalog.py       # 26-item home-decor catalog + BM25/cosine hybrid search + fallback
│   │   ├── guardrails.py    # 3-layer safety & scope guardrail pipeline
│   │   ├── agents.py        # 6 specialized agents + stateful orchestrator
│   │   └── main.py          # FastAPI REST endpoints & CORS
│   ├── tests/               # 22 pytest tests (guardrails, catalog, agents, REST API)
│   ├── Dockerfile
│   ├── pyproject.toml
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/      # ChatPane, CatalogSidebar, ProductCard, ComparisonModal, AgentTracePanel
│   │   ├── api.ts           # Typed REST API client
│   │   ├── types.ts         # TypeScript interfaces matching Pydantic schemas
│   │   ├── styles.css       # Responsive editorial studio design system
│   │   └── App.tsx
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
├── .github/workflows/ci.yml # CI: pytest + ruff (backend) & tsc + Vite build (frontend)
├── docker-compose.yml
├── .env.example
└── LICENSE
```

## License

MIT License — Copyright (c) 2026 Krishna Bairagi. See [LICENSE](LICENSE).
