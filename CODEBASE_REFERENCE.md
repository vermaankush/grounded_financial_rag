# CODEBASE_REFERENCE.md

> **Purpose:** Living reference for this project. Keep it current whenever code changes. Use it to
> look up where logic lives before editing. Last synced: **2026-12-02**.

---

## 1. What this project is

A **citation-grounded financial Q&A agent**. The product is the agent: it answers questions about a
company using only citation-backed passages from its official NSE India filings, minimizing
hallucination. The RAG pipeline (ingestion + retrieval) is the supporting layer.

- **Agent** — LangGraph ReAct loop, **Google Gemini** via `langchain-google-genai`, strict-grounding
  system prompt.
- **Retrieval** — hybrid BM25 + dense embeddings fused via RRF, with citation metadata per chunk.
- **Ingestion** — fetch NSE annual reports (PDF) + quarterly results (XBRL) → clean → chunk.

Package: `financial_rag` (src layout). Installed via `pip install -e .`; entry points
`finrag-chat`, `finrag-ingest`, `finrag-mcp`.

---

## 2. Directory layout

```
financial-rag/                    (repo root)
├── streamlit_app.py              # Streamlit web UI (streamlit run streamlit_app.py)
├── pyproject.toml                # packaging, deps, console scripts, [ui]/[dev] extras
├── requirements.txt              # runtime deps (unpinned)
├── .env.example                  # GEMINI_API_KEY + tuning
├── .gitignore                    # ignores .env, venvs, data/raw/, caches
├── LICENSE                       # MIT (set your name)
├── README.md
├── CODEBASE_REFERENCE.md         # <-- this file
├── data/
│   ├── chunks.jsonl              # prebuilt corpus (RELIANCE + TCS) — committed
│   ├── facts.jsonl               # structured numeric facts from XBRL — committed, re-derivable
│   ├── eval/questions.jsonl      # labelled evaluation dataset — committed
│   └── raw/                      # NSE download cache — gitignored (re-fetchable)
├── tests/
│   ├── test_smoke.py             # offline retrieval/agent-build tests
│   └── test_metrics.py           # ranking-metric + dataset unit tests
└── src/
    └── financial_rag/
        ├── __init__.py           # __version__
        ├── models.py             # Passage, Chunk, FinancialFact dataclasses
        ├── knowledge_base.py     # FinancialKnowledgeBase facade ⭐ (two-stage retrieve + fact store)
        ├── agent/                # THE PRODUCT (LangGraph + Gemini)
        │   ├── __init__.py       # exports AgentConfig, build_agent, build_knowledge_base
        │   ├── config.py         # AgentConfig — env-driven settings
        │   ├── prompts.py        # SYSTEM_PROMPT (strict grounding, stakeholder formatting, no inline cites)
        │   ├── tools.py          # build_tools(): retrieve (multi-symbol) + lookup_financial_metric + ingest
        │   ├── graph.py          # build_agent() / build_knowledge_base() / build_llm()
        │   ├── session.py        # message_text() + answer_and_sources() (shared by CLI/UI/eval)
        │   └── guardrail.py      # faithfulness guardrail: check_faithfulness(), is_abstention()
        ├── retrieval/            # two-stage: hybrid recall -> cross-encoder rerank (+ numeric facts)
        │   ├── __init__.py       # exports BM25Index, FinancialRetriever, Reranker, PgVectorStore, facts/query
        │   ├── index.py          # tokenizer, BM25Index, FinancialRetriever (numpy or pgvector dense + RRF);
        │   │                     #   query expansion on BM25 + numeric_density() table boost
        │   ├── query.py          # query understanding: expand_query, detect_symbols, is_comparison,
        │   │                     #   numeric_intent, ConversationContext (follow-up rewrite)
        │   ├── facts.py          # FinancialFactStore + canonical_metric + extract_facts_from_chunks
        │   ├── embeddings.py     # load_embed_fn() + embedding cache
        │   ├── reranker.py       # Reranker (CrossEncoder) + load_reranker()
        │   └── pgvector_store.py # PgVectorStore — optional Postgres/pgvector dense backend
        ├── evaluation/           # offline eval harness (finrag-eval)
        │   ├── metrics.py        # Hit@k, Recall@k, MRR, nDCG@k (pure functions)
        │   ├── dataset.py        # EvalQuery + weak keyword relevance labels
        │   ├── retrieval.py      # BM25 vs hybrid vs hybrid+rerank comparison
        │   ├── agent.py          # answer grading: citation/keyword/abstention/LLM-judge
        │   └── run.py            # finrag-eval CLI (--mode retrieval|agent|all)
        ├── ingestion/
        │   ├── __init__.py
        │   ├── client.py         # NSEClient — HTTP session, warm-up, download cache
        │   ├── pipeline.py       # DEFAULT_DATA_DIR, build_corpus, ingest_company_symbol, load_chunks
        │   ├── chunking.py       # sentence packing + citation builder
        │   └── parsers/
        │       ├── pdf.py        # PDF extraction, cleaning, finance filtering
        │       └── xbrl.py       # XBRL/XML quarterly results parser
        ├── cli/
        │   ├── chat.py           # finrag-chat — interactive agent REPL
        │   ├── ingest.py         # finrag-ingest — corpus fetch / retrieval test
        │   └── pg_index.py       # finrag-index-pg — create + load the pgvector store
        └── mcp/
            └── server.py         # finrag-mcp — FastMCP stdio server
```

---

## 3. Data flow

```
NSE API ──► NSEClient.download ──► parsers (pdf/xbrl) ──► list[Passage]
          (ingestion/client)       (ingestion/parsers)     (models.py)
                                                               │
                                             chunk_passages (ingestion/chunking)
                                                               │
                                                        list[Chunk] ──► data/chunks.jsonl
                                                               │
                                     FinancialKnowledgeBase (knowledge_base.py)
                                      │  two-stage retrieval:
                                      ├─ (1) FinancialRetriever — hybrid recall
                                      │       BM25 + numpy dense, fused via RRF  (candidate_k)
                                      └─ (2) Reranker — cross-encoder reorders   (-> top_k)
                                                               │
                 ┌─────────────────────────────┼─────────────────────────────┐
            finrag-chat                     finrag-ingest                 finrag-mcp
       LangGraph + Gemini                 fetch / test retrieval        FastMCP tools
       (agent/*)                                                  finrag-eval (evaluation/*)
```

**Agent turn:** question → Gemini (`agent` node) calls `retrieve_financial_context` → `tools` node
runs KB two-stage retrieval (hybrid recall of `candidate_k`, then cross-encoder rerank to `top_k`)
→ cited passages returned → Gemini composes a grounded answer (no inline citations - the UI/CLI list
the sources separately), or says "not found in the filings".

---

## 4. Module reference

### The agent (`financial_rag.agent`) — the product

- **`config.py` — `AgentConfig`** — env-driven dataclass: `model` (`AGENT_MODEL`, default
  `gemini-2.5-flash`), `max_tokens`, `temperature` (`AGENT_TEMPERATURE`, default 0), `api_key`
  (reads `GEMINI_API_KEY` or `GOOGLE_API_KEY`), `data_dir` (`RAG_DATA_DIR`, default `data`),
  `top_k` (`RAG_TOP_K`), `use_embeddings` (`RAG_USE_EMBEDDINGS`), `use_reranker`
  (`RAG_USE_RERANKER`, default on), `rerank_model` (`RERANK_MODEL`), `candidate_k`
  (`RAG_CANDIDATE_K`, default 20), `use_guardrail` (`RAG_USE_GUARDRAIL`), `vector_backend`
  (`RAG_VECTOR_BACKEND`, `memory`|`pgvector`), `database_url` (`DATABASE_URL`), `thread_id`.
- **`prompts.py` — `SYSTEM_PROMPT`** — strict grounding (retrieve first, quote numbers/units/period/
  basis faithfully, abstain when not found, never use outside knowledge) **plus stakeholder
  formatting** (lead with the bolded headline figure, then 1–3 lines/bullets, concise but explained).
  Explicitly tells the agent **not** to write citations inline — the UI/CLI list sources separately.
- **`tools.py` — `build_tools(kb, top_k, convo=None)`** — three LangChain `@tool`s closing over one KB:
  - `retrieve_financial_context(query, symbol?, symbols?, period?, section?)` — hybrid text search.
    Accepts **multiple `symbols`** (list or comma string via `_as_symbol_list`): with >1 it retrieves
    per ticker and returns `=== SYM ===`-labelled blocks for comparison. When a `convo`
    (`ConversationContext`) is passed and the query names no company, it rewrites terse follow-ups
    via `convo.resolve(...)`; it also records this turn's symbol(s)+canonical metric into `convo`.
  - `lookup_financial_metric(metric, symbols?, symbol?, period?)` — **exact numbers** from the fact
    store (`kb.facts`). ≥2 symbols → `kb.compare_metric` (consistent basis, latest period); else
    `kb.lookup_metric` (latest unless `period`). Returns a compact `SYM — metric: value (period
    basis)` list, or a helpful "available metrics/companies" message; tells the model to fall back to
    text search if not found.
  - `add_company_to_knowledge_base(...)` — **short-circuits when already loaded** (`sym in
    kb.companies()`), avoiding a redundant re-fetch/re-parse (a small model often calls it defensively).
  Each retrieved passage is labelled with a short source via `_short_source(meta, passage_no)` —
  `file name, p.<page>, passage <n>` — as context for the model (it does not cite inline).
- **`session.py`** — `message_text(message)` (flattens LangChain content blocks to text) and
  `answer_and_sources(agent, question, thread_id) -> (answer, source_blocks)`. Single home for the
  invoke+extract logic used by the CLI, the Streamlit UI, and the eval harness.
- **`guardrail.py`** — the anti-hallucination check. `check_faithfulness(config, question, answer,
  context) -> FaithfulnessVerdict(faithful, score 1-5, reason)`: abstentions/empty context
  short-circuit to faithful; otherwise an LLM judge (via `build_llm`) scores whether the answer is
  supported by the retrieved context. `is_abstention(text)` and `_parse_verdict` are reused by the
  eval. Wired into the CLI/UI (verified badge) and gated by `config.use_guardrail`.
- **`graph.py`** also exposes **`build_llm(config)`** (public) — the Gemini `ChatGoogleGenerativeAI`,
  shared by the agent and the guardrail/judge.
- **`graph.py`** — `build_knowledge_base(config)` (wires embed_fn, reranker, and a `PgVectorStore`
  when `vector_backend == "pgvector"` — which also forces embed_fn on for query embedding),
  `build_llm(config)` (constructs `ChatGoogleGenerativeAI`; passes `google_api_key` when
  `GEMINI_API_KEY` is set; sends `temperature` only when set), and `build_agent(config, kb?) -> (agent, kb)` via
  LangChain's `create_agent` + `MemorySaver`. A module-level `warnings.filterwarnings` silences the benign
  "fixed sampling defaults" `temperature` warning from models like `gemini-3.5-flash-lite`.

### Facade (`financial_rag.knowledge_base`)

**`FinancialKnowledgeBase`** ⭐ — the seam every consumer uses.
`__init__(data_dir=DEFAULT_DATA_DIR, embed_fn=None, reranker=None, candidate_k=20, vector_store=None,
chunks_from_store=False)`, `reload()`, `size`, `is_empty`, `companies()`,
`add_company(symbol, max_reports, max_filings) -> int`,
`retrieve(query, top_k, filters, boost_sections=DEFAULT_BOOST_SECTIONS)`. `_load_chunks()` reads from
the vector store when `chunks_from_store` (Postgres as source of truth), else `chunks.jsonl` (fallback).
`retrieve` is **two-stage** when a reranker is set: hybrid fetches `candidate_k`, the reranker
reorders and keeps `top_k`; without a reranker it's plain hybrid sliced to `top_k`. Each `retrieve`
accumulates `retrieval_seconds` and the deduped `last_sources` ({filename, url, page}); call
`begin_turn()` before a turn to reset both, so a caller can report retrieval time and list the turn's
sources separately from the answer. Embeddings are cached to `data/.embeddings.npz` (gitignored); pass
`embed_cache=False` to disable. The cache is keyed by model + chunk ids, so a new ingest rebuilds it
automatically. `reload()` also builds `self.facts` (a `FinancialFactStore`) via `_load_facts()` —
`facts.jsonl` if present, else derived from the loaded chunks. `lookup_metric(metric?, symbols?,
period?, latest_only?)` and `compare_metric(metric, symbols, period?)` wrap the store and record
fact sources into `last_sources` (so the UI/CLI list them like retrieved passages).

### Retrieval (`financial_rag.retrieval`) — two-stage

- **`index.py`** — `tokenize_financial` (preserves `7.6%`/`$100`/`fy25`/`2025-26`), `BM25Index`
  (field-weighted header vs body, `header_boost=1.5`, `k1=1.4`, `b=0.65`, hard metadata filters),
  `FinancialRetriever` (BM25 + dense fused via RRF `rrf_k=60`, ×1.25 section boost, pure-BM25
  fallback). **Dense search is vectorized with numpy**: embeddings are stored as one L2-normalised
  matrix and scored in a single matmul (`_normalize_rows`, `_dense_search`), so cosine holds for
  any embedder. `retrieve` now also (a) runs the BM25 query through `expand_query` (query.py) for
  recall, and (b) when `numeric_intent(query)`, multiplies the RRF score of **table-dense chunks**
  (precomputed `numeric_density` ≥ `NUMERIC_DENSITY_THRESHOLD`=0.3) by `NUMERIC_BOOST`=1.3 so
  financial-statement rows outrank surrounding prose for figure questions. `numeric_density(text)` is
  module-level and computed per chunk at index-build time (works on the existing corpus, no re-ingest).
- **`embeddings.py`** — `load_embed_fn(model_name="BAAI/bge-small-en-v1.5")` → `embed_fn(texts)`
  (L2-normalized). Heavy import is local so BM25-only callers pay nothing. Also the **embedding
  cache**: `embeddings_signature(model_id, chunk_ids)` (SHA1 over model + ordered chunk ids),
  `load_cached_embeddings`/`save_cached_embeddings` (an `.npz` of `signature` + `embeddings`).
  `FinancialRetriever(embed_cache_path=..., embed_model_id=...)` loads the matrix from cache when the
  signature matches, else computes and saves it — so the corpus is embedded once, not every startup.
- **`pgvector_store.py`** — optional **Postgres/pgvector** dense backend. `PgVectorStore(dsn)` with
  `setup(dim)` (CREATE EXTENSION + `financial_chunks` table + cosine HNSW index), `upsert`, `search`
  (`embedding <=> query` ANN), `load_chunks` (reconstruct Chunks — Postgres as source of truth),
  `recreate`, `count`; `make_vector_store(dsn)` returns one or None. When
  passed to `FinancialRetriever(vector_store=...)`, dense search queries Postgres instead of the numpy
  matrix (BM25 + reranker stay in-process). Gated by `RAG_VECTOR_BACKEND=pgvector` + `DATABASE_URL`;
  loaded once via `finrag-index-pg`.
- **`reranker.py`** — **stage 2.** `Reranker` wraps a SentenceTransformers `CrossEncoder`
  (default `cross-encoder/ms-marco-MiniLM-L-6-v2`); `rerank(query, candidates, top_k)` scores
  (query, chunk-body) pairs and reorders, keeping the best `top_k`. `load_reranker()` factory
  mirrors `load_embed_fn` (lazy heavy import).
- **`query.py`** — **query understanding** (pure, deterministic, no LLM/network). `expand_query`
  appends the canonical term behind a financial abbreviation (`FINANCIAL_SYNONYMS`: PBT→profit
  before tax, EPS, capex, YoY, topline→revenue from operations, …) — applied to the **BM25** side in
  `FinancialRetriever.retrieve` (dense keeps the natural query). `detect_symbols(query, known)` finds
  tickers/company-name heads in order; `is_comparison` (≥2 symbols or a compare keyword);
  `numeric_intent(query)` (does the query want a figure → table boost). `ConversationContext`
  (`last_symbols`, `last_metric`; `note`, `resolve`, `reset`) rewrites a follow-up that drops the
  company/metric using the previous turn — the "multi-hop" resolver. One per conversation; CLI passes
  one, eval/MCP don't (avoids cross-thread races).
- **`facts.py`** — **numeric/table-aware layer.** `canonical_metric(label)` normalises a filing label
  or user phrase to a canonical metric (ordered `_CANON_RULES`, specific-first; `_USER_ABBREV` for
  PBT/EPS/etc.). `extract_facts_from_chunks(chunks)` mines `financial_results` chunk bodies (the
  fixed `Label: ₹value crore|per share|number` layout) into `FinancialFact`s, dedup by
  (symbol, canonical_metric, period, basis); basis read from the title; `period_end` = latest ISO
  date in the period. `save_facts`/`load_facts` ↔ `facts.jsonl`. `FinancialFactStore(facts)`:
  `from_jsonl` / `from_chunks` (offline fallback), `symbols()`, `metrics()`, `lookup(metric?, symbols?,
  period?, latest_only?)` (canonicalises metric, exact-then-substring match), `compare(metric,
  symbols, period?)` (one row per company, **prefers a consistent basis** — Consolidated > Standalone
  — then newest period).

### Ingestion (`financial_rag.ingestion`)

- **`client.py` — `NSEClient`** — browser-spoof headers, cookie `_warm_up`, retrying `get_json`,
  cached `download` with HTTPS-`nseindia.com`-only security gate, `annual_reports` /
  `financial_results` wrappers.
- **`pipeline.py`** — `DEFAULT_DATA_DIR = Path("data")` (single source of truth),
  `annual_report_passages`, `financial_results_passages`, `build_corpus` (overwrites),
  `load_chunks`, `ingest_company_symbol` (incremental append, deduped).
- **`chunking.py`** — `_units`/`_pack` (sentence packing w/ overlap), `_citation`,
  `chunk_passages(max_words=250, overlap_words=40)` — builds `[header]`, `MIN_CHUNK_WORDS=15`,
  SHA1 dedupe, `chunk_id = "{symbol}-{sha1[:12]}"`.
- **`parsers/pdf.py`** — `_pdf_bytes` (zip unwrap), `extract_pdf_pages`, `_normalise` (₹-glyph fix),
  `find_repeated_lines`, `detect_section`, `clean_page`, `extract_relevant_pages` (section/density
  filter; `MIN_FIN_DENSITY=0.025`, `CORE_SECTIONS`, `EXCLUDED_SECTIONS`).
- **`parsers/xbrl.py`** — `parse_xbrl_facts` (groups by NSE context prefix `One*`/`Four*`, skips
  segment/scenario), `_fmt_value` (INR→crore), `_period_label`, `_humanize`. Uses `defusedxml`.

### Entry points

- **`streamlit_app.py` → `streamlit run streamlit_app.py`** — web chat UI. Builds the agent once via
  `@st.cache_resource` (`load_agent`), keeps per-session history + `thread_id` in `st.session_state`,
  renders answers with a per-turn timing caption and a **Sources** expander listing clean
  `file, p.N` links from `kb.last_sources`, and a sidebar with live config + corpus stats. The sidebar
  also has **Evaluation** buttons — `_run_retrieval_eval(kb)` / `_run_agent_eval(agent, config)` reuse
  the app's loaded models/agent and render results (stored in `st.session_state`) on the left without
  interrupting the chat. Guards a missing `GEMINI_API_KEY` with a friendly message instead of crashing.
  Needs the `ui` extra (`pip install -e ".[ui]"`).
- **`cli/chat.py` → `finrag-chat`** — loads `.env`, checks `GEMINI_API_KEY`, builds the agent,
  REPL with `/help`, `/companies`, `/reset`, `/exit`. Robust content-block text extraction; reports
  retrieval-call count per turn.
- **`cli/pg_index.py` → `finrag-index-pg`** — create + load the pgvector store from the corpus
  (`--recreate` to rebuild). Reuses the embedding cache; needs `DATABASE_URL` + pgvector installed.
- **`cli/ingest.py` → `finrag-ingest`** — `--symbols`, `--out` (default `DEFAULT_DATA_DIR`),
  `--max-reports`, `--max-filings`, `--skip-fetch`, `--query`, `--no-embeddings`. Embeddings load
  lazily (only for `--query`).
- **`mcp/server.py` → `finrag-mcp`** — FastMCP `"Financial-RAG"`, shared `KB` (BM25-only by default;
  `MCP_USE_EMBEDDINGS=1` for hybrid). Tools `add_company_to_knowledge_base`,
  `retrieve_financial_chunks`. `main()` runs stdio transport.

### Evaluation (`financial_rag.evaluation`) → `finrag-eval`

- **`metrics.py`** — pure ranking metrics: `hit_at_k`, `recall_at_k`, `reciprocal_rank`,
  `ndcg_at_k`. No deps beyond stdlib → unit-tested in `tests/test_metrics.py`.
- **`dataset.py`** — `EvalQuery` (question, `answerable`, `expected_keywords`, `symbol`) +
  `load_eval_queries()`. `relevant_chunk_ids(chunks)` gives **weak relevance** (chunk relevant if it
  contains every expected keyword) so labels survive re-ingestion. `answerable=False` queries ask for
  something the filings can't answer (forecast, live price) → correct behaviour is to decline. (They
  must NOT just name an unloaded company — the agent would fetch it with its ingestion tool.)
- **`retrieval.py`** — `evaluate_retrieval()` scores BM25 / hybrid / hybrid+reranker over the
  answerable queries and `format_table()` renders the comparison. No API key.
- **`agent.py`** — `run_agent_eval(..., agent=None, max_workers=4)` runs each question through the
  agent and grades: grounding (did it retrieve sources), expected-keyword hit, abstention (regex).
  Aggregates retrieval_rate, keyword_accuracy, abstention_accuracy, hallucination_rate. Optional
  `judge` adds LLM-as-judge faithfulness (1–5). **Questions run concurrently** (ThreadPoolExecutor,
  order preserved) since each is an independent LLM round-trip — the main eval speedup. Needs
  `GEMINI_API_KEY`.
- **`run.py`** — `finrag-eval` CLI: `--mode retrieval|agent|all`, `--k`, `--candidate-k`,
  `--no-embeddings`, `--no-rerank`, `--judge`, `--limit`, `--workers` (`RAG_EVAL_WORKERS`).

---

## 5. Data formats

**`data/chunks.jsonl`** — one JSON object per line (`asdict(Chunk)`):
```json
{"chunk_id": "RELIANCE-ab12cd34ef56", "text": "[Reliance... | Annual Report FY 2025-26 | ...]\n<body>", "citation": "Reliance..., page 44 - https://...#page=44", "metadata": {"symbol": "RELIANCE", "company": "...", "doc_type": "annual_report|financial_results", "title": "...", "period": "...", "section": "...|null", "page": 44, "source_url": "...", "filing_date": "..."}}
```
Metadata keys usable as retrieval filters: `symbol`, `period`, `section` (also `doc_type`, `page`,
`company`, `source_url`, `filing_date`).

**`data/facts.jsonl`** — one JSON object per line (`asdict(FinancialFact)`), derived from the
`financial_results` chunks (regenerated whenever the corpus is built/ingested, re-derivable offline):
```json
{"symbol":"RELIANCE","company":"...","metric":"Revenue From Operations","canonical_metric":"revenue from operations","value":243865.0,"display":"₹243,865.00 crore","unit":"crore","period":"quarter 2024-10-01 to 2024-12-31","period_end":"2024-12-31","basis":"Consolidated","doc_type":"financial_results","source_url":"...","filing_date":"..."}
```

---

## 6. How to run

```bash
pip install -e .            # or: pip install -e ".[dev]" for pytest
cp .env.example .env        # set GEMINI_API_KEY

finrag-chat                                   # interactive agent (the main experience)
finrag-ingest --symbols RELIANCE --max-reports 1 --max-filings 4   # build corpus
finrag-ingest --skip-fetch --query "operating revenue"             # retrieval only
finrag-mcp                                    # MCP stdio server

finrag-eval                                   # retrieval metrics (no API key)
finrag-eval --mode agent --judge              # agent grading + LLM judge (needs key)

pytest                      # offline tests (no API key needed)
```

**Installed versions (last sync):** langchain-google-genai 4.4.2, langgraph 1.2.19,
sentence-transformers 6.2.0, fastmcp 4.1.4.

---

## 7. Status / known notes

**Done in the latest build (numeric-aware retrieval + query understanding):**
- ✅ **Structured fact store** (`retrieval/facts.py`, `models.FinancialFact`): exact numbers mined
  from the `financial_results` chunks (we control their `Label: value unit` layout) into
  `data/facts.jsonl` (written by `pipeline._write_facts` on build/ingest; offline fallback derives
  from chunks). New agent tool **`lookup_financial_metric`** returns exact figures and, for ≥2
  tickers, a like-for-like comparison (consistent basis). Wired through
  `FinancialKnowledgeBase.facts` / `lookup_metric` / `compare_metric`.
- ✅ **Table-aware text retrieval**: `FinancialRetriever` precomputes `numeric_density` per chunk and
  boosts table-dense chunks ×1.3 when `numeric_intent(query)`. No corpus change (computed at index
  build), so it works on the committed `chunks.jsonl`.
- ✅ **Query understanding** (`retrieval/query.py`): `expand_query` (abbreviation→canonical, applied
  to BM25), multi-company fan-out in `retrieve_financial_context(symbols=...)`, and
  `ConversationContext` follow-up rewriting wired into the **CLI** (one per conversation; `/reset`
  clears it). Streamlit intentionally does NOT pass a convo (cached agent is shared across sessions).
- ✅ Prompt updated (comparison + follow-up guidance, lookup tool). Eval dataset +2 comparison
  questions (`symbol:null`, q16/q17). Tests: **45 pass** (new `test_facts.py`, `test_query.py`, +3
  smoke tests). No new env vars (features are always-on).
- ✅ Evals re-run & README refreshed for the 17-Q set. Retrieval (offline): Hybrid+Reranker Hit@4
  1.000 / MRR 0.900 / nDCG@4 0.797 over 15 answerable queries. Agent (live, `gemini-3.5-flash-lite`,
  `--workers 1`): overall/retrieval/keyword/abstention 1.000, hallucination 0.000 — all 17 pass incl.
  q16/q17. **Free-tier gotcha**: 15 req/min cap → agent eval MUST run `--workers 1` (default 4 trips
  it); `--judge` ~doubles calls, so faithfulness (prev 4.82/5) is run separately on a paid key.

**Done in a prior build (readability pass):**
- ✅ Beginner-friendly docstrings added to every module, class, and function across the codebase
  (domain terms get a short plain-English gloss on first use). `SYSTEM_PROMPT` text left unchanged.
- ✅ Removed the unused `precision_at_k` metric (dead code). No other logic changed; 17 tests still pass.

**Done in a prior build (faster evals):**
- ✅ **Ingest tool short-circuits for already-loaded companies** (`agent/tools.py`) — the real
  bottleneck: a small model defensively called `add_company_to_knowledge_base` for a present company,
  which re-fetched + re-parsed its 187-page annual report. Measured: a 4-question agent eval dropped
  **447s → 151s**, and accuracy improved (the agent no longer detours into ingestion). Fixes chat
  latency too.
- ✅ Agent eval runs questions **concurrently** (`run_agent_eval(max_workers=4)`, `--workers` /
  `RAG_EVAL_WORKERS`) — overlaps the independent LLM round-trips. The Streamlit agent-eval button has
  a faithfulness (LLM judge) toggle, **off by default** so a quick run makes ~half the calls.

**Done in a prior build (Postgres source of truth + eval-in-UI):**
- ✅ When `RAG_VECTOR_BACKEND=pgvector`, Postgres is the **chunk source of truth**: `PgVectorStore.load_chunks()`
  reconstructs Chunks and `FinancialKnowledgeBase(chunks_from_store=True)` loads from it (file fallback).
- ✅ **Eval in the Streamlit sidebar**: 📊 Retrieval eval (no key) and 🤖 Agent eval (live) buttons render
  results on the left on demand. `evaluate_retrieval(reranker=...)` and `run_agent_eval(agent=...)` now
  accept pre-built models so the UI reuses the loaded agent/reranker.

**Done in a prior build (pgvector backend):**
- ✅ Added an optional **pgvector** dense-retrieval backend: `retrieval/pgvector_store.py`
  (`PgVectorStore`), wired through `FinancialRetriever`/`FinancialKnowledgeBase`/`build_knowledge_base`
  and gated by `RAG_VECTOR_BACKEND=pgvector` + `DATABASE_URL`. In-memory numpy stays the default
  (tests/demo unaffected). New CLI `finrag-index-pg` creates the extension/table and loads the corpus
  (reusing the embedding cache). Deps `psycopg[binary]` + `pgvector` added. BM25 + reranker stay
  in-process; only dense recall moves to Postgres. (Server-side pgvector install is a user step.)

**Done in a prior build (eval refresh on RELIANCE+TCS):**
- ✅ Eval dataset updated to the 2-company corpus: 13 answerable (10 RELIANCE + 3 TCS) + 2
  out-of-filing abstention tests (a forecast, a live price). Old company-based "traps" were invalid
  because the agent fetches unknown companies with its ingestion tool.
- ✅ Broadened `guardrail.ABSTENTION_RE` to catch decline phrasings (forecast/live-data refusals).
- ✅ Retrieval eval re-run (table in README, 13 answerable queries). Agent eval re-run with `--judge`:
  overall 1.000, retrieval_rate 1.000, keyword 1.000, abstention_accuracy 1.000, hallucination_rate
  0.000, mean_faithfulness 4.82/5 (measured, model gemini-3.5-flash-lite). README numbers are now real.
- ✅ `evaluate_retrieval` now reuses the on-disk embedding cache (`embed_cache_path`).

**Done in a prior build (API migration):**
- ✅ Migrated off the deprecated `langgraph.prebuilt.create_react_agent` to LangChain's
  `langchain.agents.create_agent` (`prompt` → `system_prompt`, checkpointer preserved). Added
  `langchain` as a direct dependency. No behavioural change; the agent's ReAct loop and memory are
  unchanged (the graph node is now named `model` instead of `agent`, which no code depends on).

**Prior build (portfolio polish):**
- ✅ Resolved the `gemini-3.5-flash-lite` "fixed sampling defaults" `temperature` warning: `build_llm`
  sends `temperature` only when set, and a module-level warning filter silences the benign message.
  Default temperature stays 0 (deterministic).
- ✅ README expanded to be fully self-describing: **How it works** (incl. ingestion detail),
  **Tech stack**, **Limitations & future work**, and **What this project demonstrates**.

**Prior build (faithfulness guardrail):**
- ✅ Added `agent/guardrail.py` — an LLM-judge faithfulness check run after each answerable turn,
  surfacing a verified/unverified verdict (score 1–5) in the CLI and Streamlit UI. Gated by
  `RAG_USE_GUARDRAIL` (default on). Unit tests in `tests/test_guardrail.py`.
- ✅ The eval's faithfulness metric now reuses `check_faithfulness` (and `is_abstention`), so the
  offline metric is the same check that guards users at runtime. Promoted `_build_llm` → `build_llm`.
- ✅ README expanded with an **anti-hallucination** section and a full **Evaluation framework**
  section (dataset format, metric definitions, results, how to run/extend).

**Prior build (citations-at-end + answer formatting):**
- ✅ **No inline citations** in answers; the prompt now produces a stakeholder-formatted answer
  (bolded headline figure, concise explained detail). Sources are listed separately.
- ✅ `FinancialKnowledgeBase` records deduped `last_sources` ({filename, url, page}) per turn
  (`begin_turn()` resets timing + sources). The Streamlit "Sources" expander and the CLI list clean
  `file, p.N` links/lines — no raw chunk text.
- ✅ Agent eval switched from inline-citation detection to **grounding** (`retrieval_rate`), since
  answers no longer embed citations.

**Prior build (embedding cache):**
- ✅ **Persistent embedding cache**: `FinancialRetriever`/`FinancialKnowledgeBase` load the embedding
  matrix from `data/.embeddings.npz` (keyed by model + chunk ids) instead of re-embedding the corpus
  on every startup/ingest. Round-trip unit tests in `tests/test_embedding_cache.py`. Resolves the
  earlier "embeddings recomputed on every ingest" note.

**Prior build (citations + timing + DRY):**
- ✅ **Compact citations**: the retrieval tool now labels passages with `file, p.N, passage N`
  (metadata only) via `_short_source`; the prompt instructs the agent to cite in that short form.
- ✅ **Timing**: `FinancialKnowledgeBase` tracks `retrieval_seconds`; the UI and CLI show a per-turn
  "total time / retrieval ms / retrieval calls" line.
- ✅ **Less code**: consolidated three copies of the message-extractor and the invoke+extract logic
  into `agent/session.py` (`message_text`, `answer_and_sources`), reused by CLI, UI, and eval.

**Prior build (web UI):**
- ✅ Added a **Streamlit chat UI** (`streamlit_app.py`): cached agent load, per-session memory,
  citation/"retrieved context" display, config sidebar, graceful no-API-key guard. Optional `ui`
  extra in `pyproject.toml`. Run with `streamlit run streamlit_app.py`.

**Earlier build (two-stage retrieval + eval):**
- ✅ Added a **cross-encoder reranker** (`retrieval/reranker.py`) as stage 2; `FinancialKnowledgeBase`
  now does two-stage retrieval (hybrid `candidate_k` → rerank → `top_k`), wired through the agent
  (`RAG_USE_RERANKER`, `RERANK_MODEL`, `RAG_CANDIDATE_K`).
- ✅ **Vectorized dense search** with numpy (single normalised matmul).
- ✅ Added an **offline evaluation harness** (`evaluation/`, `finrag-eval`): retrieval metrics
  comparing BM25 / hybrid / hybrid+reranker, and agent grading (citation/keyword/abstention +
  optional LLM-as-judge faithfulness), with a labelled dataset at `data/eval/questions.jsonl`.
- ✅ Metric unit tests (`tests/test_metrics.py`).

**Earlier build (structure + Gemini):**
- ✅ Restructured to a standard `src/` layout with the agent as the headline; RAG moved into
  `retrieval/` and `ingestion/` subpackages. Packaged via `pyproject.toml` with console scripts.
- ✅ LLM backend switched from Anthropic/Claude to **Google Gemini** (`langchain-google-genai`),
  default `gemini-2.5-flash`, key via `GEMINI_API_KEY` in `.env`.
- ✅ Corpus moved to `data/`; `DEFAULT_DATA_DIR = data`. `data/raw/` gitignored, `chunks.jsonl` kept.
- ✅ Trimmed dependencies to what the code actually imports (dropped unused pandas/pymupdf/
  pdfplumber/nsepython/openpyxl/fonttools/ipykernel).
- ✅ Added `tests/test_smoke.py` (4 passing, offline), LICENSE, .gitignore.
- ✅ Earlier `ingest_company_symbol` NameError and the data-dir mismatch remain fixed.

**Open notes:**
1. **Live LLM call unverified** — agent graph builds and tools run offline; an end-to-end answer
   needs a real `GEMINI_API_KEY`. If `gemini-2.5-flash` is rejected, set `AGENT_MODEL` in `.env`.
2. **Deps unpinned** — run `pip freeze > requirements.lock.txt` to capture an exact set.
3. **LICENSE** copyright line has a `<YOUR NAME>` placeholder — fill it in.
4. **Not a git repo yet** — `git init` before pushing to GitHub.
5. **BM25 index rebuilt on every `reload()`** — cheap at this scale; embeddings are now cached
   (`data/.embeddings.npz`), so only the lexical index is recomputed.

---

## 8. Maintenance note

When you change code, update the relevant section above (module reference, data formats, status) so
this file stays an accurate map. Keep the "Last synced" date current.
