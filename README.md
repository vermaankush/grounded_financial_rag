# Financial RAG Agent

A **citation-grounded financial Q&A agent**. Ask natural-language questions about a company and get
answers grounded in its official **NSE India** filings — annual reports (PDF) and quarterly results
(XBRL). The agent answers only from retrieved passages, lists its sources (file + page) beside every
answer, says *"I couldn't find this in the available filings"* instead of guessing, and runs a
**faithfulness guardrail** that verifies each answer against its sources — so hallucination is
minimized and visible when it does occur.

Built with **LangGraph** (ReAct agent) + **Google Gemini**, over a two-stage retriever: a hybrid
**BM25 + dense-embedding** recall stage with citation metadata on every chunk, refined by a
**cross-encoder reranker**.

Hybrid approach because vector-based retrieval excels at understanding meaning and intent, but
sometimes a user searches for a very specific term or phrase and BM25 handles that beautifully.
The cross-encoder reranker then takes the initial set of retrieved chunks and re-scores them with a
model that evaluates the query and each chunk together as a pair, improving the precision of the
retrieved results.

```
You > What was Reliance's revenue from operations in FY 2025-26?

Agent > Reliance's consolidated **revenue from operations** for FY 2025-26 was
        **₹X,XX,XXX crore** (consolidated basis), up X% year-on-year.

Sources:
  - AR_29285_RELIANCE_2025_2026.pdf, p.44

  [answered in 2.3s | retrieval 40 ms | verified 5/5]
```

## Features

- **Two-stage retrieval** — stage 1: metadata-aware BM25 (preserves `7.6%`, `$100`, `FY25`,
  `2025-26`) fused with dense embeddings via Reciprocal Rank Fusion; stage 2: a **cross-encoder
  reranker** reorders the candidate pool so the agent sees only the most relevant chunks.
- **Numeric / table-aware retrieval** — a structured fact table (`data/facts.jsonl`) extracted from
  the quarterly XBRL gives the agent a `lookup_financial_metric` tool that returns the **exact
  figure** for a named metric (with period and standalone/consolidated basis) instead of asking the
  model to read a number out of prose. Text search also **boosts table-dense passages** when a
  question asks for a figure.
- **Query understanding** — financial abbreviations are expanded for recall (`PBT` → *profit before
  tax*), **multi-company comparisons** are retrieved side by side in one call, and terse
  **follow-ups** ("what about TCS?") are rewritten from conversation history before retrieval.
- **Strict grounding** — the agent retrieves before answering, answers only from the retrieved
  passages, and refuses to fill gaps from outside knowledge.
- **Faithfulness guardrail** — after answering, an LLM judge checks the answer is supported by the
  retrieved sources and surfaces a **verified / unverified** verdict (see below).
- **Sources, not clutter** — citations are listed beside the answer (file + page as clickable
  links), keeping the prose clean while every answer stays traceable.
- **Offline evaluation framework** — `finrag-eval` quantifies retrieval quality (Recall@k, MRR,
  nDCG@k across BM25 / hybrid / hybrid+reranker) and agent behaviour (retrieval rate, abstention
  accuracy, hallucination rate, LLM-as-judge faithfulness) against a labelled dataset.
- **Fast startup** — the corpus is embedded once and cached (`data/.embeddings.npz`), so later
  launches skip re-embedding.
- **Live ingestion** — ask about a new company and the agent fetches, cleans, and indexes its NSE
  filings on the fly.
- **Four interfaces** — a **Streamlit web UI**, an interactive terminal chat (`finrag-chat`), a
  corpus CLI (`finrag-ingest`), and an MCP server (`finrag-mcp`) for Claude Desktop / Cursor — all
  sharing one retrieval path.

## Grounding & anti-hallucination

Four independent layers keep answers tied to the filings:

1. **Retrieve-before-answer** — a strict system prompt makes the agent call the retrieval tool
   first and answer only from what it returns.
2. **Explicit abstention** — when retrieval doesn't cover the question (e.g. a company not yet
   ingested), the agent must say so rather than guess.
3. **Sources from real retrieval** — the sources shown are the actual retrieved chunks' metadata
   (file + page), never produced by the LLM, so a source can't be fabricated.
4. **Faithfulness guardrail** — after the answer is produced, `agent.guardrail.check_faithfulness`
   asks an LLM judge whether every claim in the answer is supported by the retrieved context,
   returning a 1–5 score and a `verified` / `unverified` verdict shown to the user. The eval harness
   reuses this exact check as its `faithfulness` metric, so what is measured offline is what protects
   users at runtime. Toggle with `RAG_USE_GUARDRAIL`.

## Install

```bash
git clone <your-repo-url>
cd financial-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .            # installs the finrag-* console scripts

cp .env.example .env        # then add your GEMINI_API_KEY
```

Get a Gemini API key at <https://aistudio.google.com/apikey>.

## Usage

### Web UI (Streamlit)

```bash
pip install -e ".[ui]"
streamlit run streamlit_app.py
```

A chat interface at <http://localhost:8501>: ask questions and see a clean, formatted answer, a
per-answer timing line (total + retrieval ms), a **verified / unverified** guardrail badge, and an
expandable **Sources** panel listing the file and page behind the answer (clickable links). The
left sidebar shows the live config and knowledge-base stats, and has **Evaluation** buttons — run
the retrieval eval (no API key) or the agent eval (live) on demand and view the results there,
without interrupting the chat. Deployable as-is to Streamlit Community Cloud for a shareable demo
link (set `GEMINI_API_KEY` as a secret).

### Command line

```bash
# Interactive citation-grounded agent (terminal)
finrag-chat

# Build / refresh the corpus from NSE (writes to data/)
finrag-ingest --symbols RELIANCE --max-reports 1 --max-filings 4

# Test retrieval only, no LLM
finrag-ingest --skip-fetch --query "operating revenue"

# MCP server (stdio) for Claude Desktop / Cursor
finrag-mcp
```

In-chat commands: `/help`, `/companies`, `/reset`, `/exit`. The repo ships with a prebuilt
`data/chunks.jsonl` (RELIANCE + TCS) so `finrag-chat` works immediately after adding your key.

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | **Required.** Google Gemini API key. |
| `AGENT_MODEL` | `gemini-2.5-flash` | Gemini model (`gemini-2.5-pro`, `gemini-2.0-flash`, …). |
| `AGENT_TEMPERATURE` | `0` | Sampling temperature (0 = deterministic; ignored by fixed-sampling models like `gemini-3.5-flash-lite`). |
| `RAG_DATA_DIR` | `data` | Where `chunks.jsonl` lives. |
| `RAG_TOP_K` | `4` | Passages passed to the agent per query (after reranking). |
| `RAG_USE_EMBEDDINGS` | `1` | `1` = hybrid dense+BM25; `0` = fast BM25-only startup. |
| `RAG_USE_RERANKER` | `1` | `1` = cross-encoder rerank stage; `0` = off. |
| `RAG_CANDIDATE_K` | `20` | First-stage candidate pool size handed to the reranker. |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model (`BAAI/bge-reranker-base` = stronger). |
| `RAG_USE_GUARDRAIL` | `1` | `1` = run the faithfulness guardrail per turn; `0` = off. |
| `RAG_VECTOR_BACKEND` | `memory` | Dense-search backend: `memory` (numpy, no setup) or `pgvector` (Postgres). |
| `DATABASE_URL` | — | Postgres DSN for the pgvector store (needed when backend is `pgvector`). |

## Architecture

```
   finrag-chat (agent)      finrag-ingest      finrag-mcp      finrag-eval
          │                      │                 │                │
          ▼                      ▼                 ▼                ▼
   ┌──────────────────────────────────────────────────────────────────┐
   │  FinancialKnowledgeBase  (corpus + two-stage retrieval facade)     │
   │     stage 1  FinancialRetriever — BM25 + dense, fused via RRF      │
   │               dense = in-memory numpy  OR  pgvector (Postgres)     │
   │     stage 2  Reranker — cross-encoder reorders to the best top-k   │
   │     ingestion pipeline — NSE fetch → clean → chunk (citations)     │
   └──────────────────────────────────────────────────────────────────┘
          │
          ▼  answer  →  faithfulness guardrail (verify vs. retrieved context)
```

The **agent** (`financial_rag.agent`) is a LangGraph ReAct loop: Gemini decides when to call the
`retrieve_financial_context` tool (narrative search) or `lookup_financial_metric` tool (exact
figures from the structured fact table), reads what comes back, and composes a grounded answer.
Behind the tools, retrieval runs in **two stages** — fast hybrid recall of a wide candidate pool,
then a cross-encoder reranker that promotes the truly relevant chunks before they reach the LLM —
and a lightweight **query-understanding layer** expands financial abbreviations, resolves follow-up
questions from conversation history, and fans a comparison out across companies.
Dense recall uses an in-memory numpy index by default, or **pgvector (Postgres)** when configured
(see [Vector store](#vector-store-pgvector-optional)); BM25 and the reranker stay in-process either
way. After the answer, the **guardrail** verifies it against the retrieved context. The **offline
eval** (`financial_rag.evaluation`) measures every stage.

See [`CODEBASE_REFERENCE.md`](CODEBASE_REFERENCE.md) for the full module map.

## How it works

**1. Ingestion (`finrag-ingest`).** For each ticker the pipeline pulls filings directly from NSE:

- *Annual reports (PDF)* — extract text per page, strip boilerplate (running headers/footers, page
  numbers, and non-financial front matter such as the AGM notice, corporate governance, BRSR and
  CSR), re-flow prose broken across lines while keeping table rows intact, and keep only
  financially relevant pages (core financial sections, or pages above a finance-term density
  threshold). A common font quirk that maps the ₹ glyph to stray letters is repaired.
- *Quarterly results (XBRL)* — parse the headline facts (revenue, profit, EPS, finance costs, tax,
  …) into readable narrative passages, tagged standalone vs consolidated and by reporting period.
- Both are split into ~250-word overlapping chunks, each carrying **citation metadata** (company,
  title, section, page/period, source URL) and a stable id (SHA1 of the body). Output:
  `data/chunks.jsonl`. The quarterly figures are also distilled into a **structured fact table**
  (`data/facts.jsonl`): one row per metric/period/basis with its exact value.

**2. Retrieval (two stages + numeric lookup).** BM25 with a finance-aware tokenizer (keeps `7.6%`,
`$100`, `FY25`, `2025-26`) plus dense embeddings (bge-small) are fused via Reciprocal Rank Fusion to
recall a wide candidate pool; a cross-encoder reranker then re-scores each query–chunk pair and
keeps the best `top_k`. A **query-understanding layer** (`retrieval/query.py`) expands abbreviations
for BM25 recall and resolves conversational follow-ups, and **table-dense passages are boosted** for
figure questions. For a precise metric the agent can skip prose entirely and read the exact number
from the **fact store** (`retrieval/facts.py`), which also lines a metric up across companies for
comparisons. The embedding matrix is cached to disk, so only the first run pays the embedding cost.

**3. Agent (`financial_rag.agent`).** A LangGraph ReAct loop: Gemini calls the retrieval and
numeric-lookup tools, reads what they return, and writes a concise, stakeholder-formatted answer
(headline figure in bold, period and basis explicit) — or abstains when the filings don't cover the
question.

**4. Guardrail.** After the answer, an LLM judge verifies it against the retrieved context and
surfaces a verified / unverified verdict (also the eval's faithfulness metric).

## Vector store (pgvector, optional)

Dense retrieval defaults to an in-memory numpy index — zero setup, fast to a few thousand chunks,
and what the tests and demo use. For a production-grade, inspectable store, the project can instead
keep document vectors in **Postgres via pgvector**:

```bash
# 1. Install the pgvector extension on your Postgres server (one-time, server-side).
# 2. Set DATABASE_URL in .env, e.g.
#    DATABASE_URL=postgresql://postgres:<password>@localhost:5432/finrag-DB-data
# 3. Create the table + load the corpus (reuses the embedding cache, so it's fast):
finrag-index-pg                 # or: finrag-index-pg --recreate
# 4. Switch dense search to Postgres: set RAG_VECTOR_BACKEND=pgvector in .env
```

`finrag-index-pg` runs `CREATE EXTENSION IF NOT EXISTS vector`, creates a `financial_chunks` table
(`chunk_id, symbol, citation, content, metadata, embedding vector(384)`) with a cosine **HNSW**
index, and upserts every chunk. At query time the agent embeds the question locally and runs the ANN
search in Postgres (`embedding <=> query`), while BM25 and the reranker stay in-process — the same
hybrid + rerank pipeline, with dense recall served by pgvector and browsable in pgAdmin. In this
mode Postgres is also the **chunk source of truth** — the knowledge base loads chunks (for BM25 and
the reranker) from the `financial_chunks` table, falling back to `data/chunks.jsonl` if the table is
empty. Re-run `finrag-index-pg` after ingesting new companies to keep the store in sync.

## Evaluation framework

The project treats evaluation as a first-class deliverable: retrieval quality and agent behaviour
are measured against a labelled dataset so changes (a new reranker, a prompt edit) can be judged by
numbers, not vibes. Everything runs through one CLI:

```bash
finrag-eval                       # retrieval metrics only — no API key needed
finrag-eval --mode agent          # agent behaviour (needs GEMINI_API_KEY)
finrag-eval --mode all --judge    # both, plus LLM-as-judge faithfulness
```

Flags: `--k` (metric cut-off, default 4), `--candidate-k` (first-stage pool, default 20),
`--no-embeddings` / `--no-rerank` (ablate a retrieval stage), `--judge` (add faithfulness),
`--limit N` (cap agent questions), `--workers N` (concurrent agent questions, default 4),
`--dataset PATH` (use a different question set).

The agent eval runs its questions **concurrently** (default 4 workers, `--workers` or
`RAG_EVAL_WORKERS`) since each is an independent LLM round-trip — lower it if you hit rate limits.
The same evaluations are available from the **Streamlit sidebar** (Evaluation buttons, with a
"faithfulness (LLM judge)" toggle that's off by default for speed), so you can view results in the
app without leaving the chat.

### Dataset

`data/eval/questions.jsonl` — one `EvalQuery` per line:

```json
{"id": "q01", "question": "What was Reliance's revenue from operations?", "answerable": true, "symbol": "RELIANCE", "expected_keywords": ["revenue from operations"]}
{"id": "q14", "question": "What will Reliance's revenue be in FY 2030-31?", "answerable": false, "symbol": "RELIANCE", "expected_keywords": []}
```

- **Weak relevance labels** — rather than hand-labelling gold chunk ids (which break whenever the
  corpus is re-ingested), a chunk is counted *relevant* to a query if it contains every
  `expected_keyword` (and matches `symbol`). Because a chunk's id is a hash of its body, labels stay
  valid across re-ingestion. `expected_keywords` double as the answer-content check in the agent eval.
- **Hallucination traps** — `answerable: false` questions ask for something the filings genuinely
  can't answer (a future forecast, a live share price), so the agent must decline. These must *not*
  just name a company that isn't loaded — the agent would simply fetch it with its ingestion tool,
  which is why an earlier version of this suite failed to measure abstention at all.
- **Comparison questions** — a couple of cross-company questions (`symbol: null`, e.g. "Compare the
  revenue of Reliance and TCS") exercise the multi-company retrieval/lookup path; their relevant set
  spans both companies' chunks.

Extend the suite by appending lines — no code changes needed.

### Retrieval metrics

Computed per query over the ranked chunk ids each configuration returns, then averaged
(`financial_rag/evaluation/metrics.py`, unit-tested in `tests/test_metrics.py`):

| Metric | Meaning |
|---|---|
| **Hit@k** | 1 if any relevant chunk appears in the top-k, else 0. |
| **Recall@k** | fraction of all relevant chunks retrieved within the top-k. |
| **MRR** | mean reciprocal rank of the first relevant chunk (rewards ranking it first). |
| **nDCG@k** | rank-discounted gain, normalised — rewards placing relevant chunks higher. |

Three configurations are compared so the reranker's contribution is isolated and measurable:

<!-- RETRIEVAL_RESULTS (generated by `finrag-eval`, k=4, candidate_k=20, RELIANCE+TCS corpus, 15 answerable queries incl. 2 comparisons) -->
```
Config                     Hit@4   Recall@4        MRR     nDCG@4
-----------------------------------------------------------------
BM25 only                  0.733      0.055      0.608      0.507
Hybrid (BM25+dense)        0.933      0.117      0.880      0.792
Hybrid + Reranker          1.000      0.139      0.900      0.797
```

Dense fusion is the big win over BM25 alone — **MRR 0.61 → 0.88**, **nDCG@4 0.51 → 0.79**. The
cross-encoder reranker then lifts **Hit@4 to 1.0** and nudges MRR / Recall@4 / nDCG@4 higher: it
reliably pulls every relevant chunk into the top-4 the agent actually sees. Recall@4 is low in
absolute terms by design — the weak keyword labels mark many chunks relevant (e.g. "tax" matches
hundreds), so Hit@4 / MRR / nDCG are the headline signals here. (Measured over the 15 answerable
queries, which now include two cross-company comparisons.)

### Agent metrics

Each question is run end to end through the agent, then graded
(`financial_rag/evaluation/agent.py`):

| Metric | Meaning |
|---|---|
| **retrieval_rate** | answerable questions where the agent actually retrieved sources. |
| **keyword_accuracy** | answerable answers containing the expected fact term. |
| **answer_correct** | grounded in retrieval **and** on-topic (both of the above). |
| **abstention_accuracy** | unanswerable questions the agent correctly declines. |
| **hallucination_rate** | unanswerable questions it answered anyway (**lower is better**). |
| **mean_faithfulness** | with `--judge`: average 1–5 LLM-judge score that the answer is supported by its retrieved context (the runtime guardrail, reused). |

Measured with `finrag-eval --mode agent` on the RELIANCE + TCS corpus (model
`gemini-3.5-flash-lite`, 17 questions — 15 answerable, including two cross-company comparisons, plus
2 out-of-filing abstention tests, a revenue forecast and a live share price):

```
Agent evaluation over 17 questions:
  overall_accuracy         1.000
  retrieval_rate           1.000
  keyword_accuracy         1.000
  answer_correct           1.000
  abstention_accuracy      1.000
  hallucination_rate       0.000
```

Every answer was grounded in retrieved passages and stated the expected figure — including the two
new comparison questions, which fan out across both companies; and the agent correctly **declined
both out-of-filing questions** (it does not forecast or quote live prices), so `hallucination_rate`
is 0. Note: the abstention tests deliberately use requests the filings can't satisfy — asking about a
company that simply isn't loaded doesn't test abstention, because the agent will fetch it with its
ingestion tool.

The LLM-judge **faithfulness** score (`--judge`) is run separately; on an earlier 15-question run it
averaged **4.82/5**. It isn't re-run on every pass here because the judge roughly doubles the call
volume, which trips Gemini's free-tier 15 req/min limit — run `finrag-eval --mode agent --judge
--workers 1` on a paid key to refresh it.

## Tech stack

| Area | Choice |
|---|---|
| Agent orchestration | LangGraph (ReAct) + LangChain |
| LLM | Google Gemini via `langchain-google-genai` |
| Embeddings | `sentence-transformers` — BAAI/bge-small-en-v1.5 |
| Reranker | cross-encoder — ms-marco-MiniLM-L-6-v2 |
| Lexical search | custom finance-aware BM25, fused with dense via RRF (NumPy) |
| Query understanding | deterministic abbreviation expansion, comparison fan-out, follow-up resolution |
| Numeric facts | structured fact store extracted from XBRL (`data/facts.jsonl`) for exact figures |
| Vector store (optional) | pgvector (Postgres) via `psycopg` — ANN dense backend |
| Parsing | `pypdf` (PDF), `defusedxml` (XBRL) |
| Interfaces | Streamlit (web), FastMCP (MCP server), argparse CLIs |
| Packaging & tests | `pyproject.toml` (src layout), `pytest` |

## Project layout

```
streamlit_app.py    Streamlit web UI (streamlit run streamlit_app.py)
src/financial_rag/
├── agent/          LangGraph agent
│   ├── config.py      env-driven settings (AgentConfig)
│   ├── prompts.py     strict-grounding, stakeholder-formatting system prompt
│   ├── tools.py       retrieval + numeric-lookup + ingestion tools
│   ├── graph.py       build_agent / build_knowledge_base / build_llm (Gemini)
│   ├── session.py     message_text + answer_and_sources (shared by CLI/UI/eval)
│   └── guardrail.py   faithfulness guardrail (check_faithfulness)
├── knowledge_base.py   FinancialKnowledgeBase — two-stage retrieval + numeric facts + per-turn sources
├── retrieval/      index.py (BM25 + numpy dense + RRF + table boost), embeddings.py (+ cache),
│                   reranker.py, query.py (expansion/comparison/follow-ups), facts.py (numeric store)
├── evaluation/     metrics, dataset, retrieval + agent eval, finrag-eval CLI
├── ingestion/      client.py, pipeline.py, chunking.py, parsers/{pdf,xbrl}.py
├── cli/            chat.py, ingest.py
├── mcp/            server.py
└── models.py       Passage, Chunk dataclasses
data/chunks.jsonl          prebuilt corpus (RELIANCE + TCS)
data/facts.jsonl           structured numeric facts extracted from the corpus
data/eval/questions.jsonl  labelled evaluation dataset
tests/                     offline tests (no API key needed)
```

## Development

```bash
pip install -e ".[dev]"
pytest                      # offline tests: metrics, dataset, guardrail parsing, retrieval, UI
```

## Limitations & future work

- The prebuilt corpus contains two companies (RELIANCE, TCS). Multi-company ingestion works
  (`finrag-ingest --symbols TCS INFY`) but isn't shipped pre-built.
- Evaluation uses weak keyword-based relevance labels, not human-graded gold sets — easy to extend,
  but approximate.
- Retrieval scores the whole corpus in memory (fine to ~thousands of chunks); a vector store
  (FAISS / Qdrant) is the next step for larger corpora.
- The guardrail judge uses the same model family as the answer; a separate judge model would reduce
  correlated errors.
- Planned: CI (pytest + eval on every push), a Docker image, streaming responses, a multi-company demo.

## What this project demonstrates

- End-to-end **RAG** over messy real-world documents (PDF + XBRL) with citation-preserving chunking.
- **Two-stage retrieval** (hybrid recall + cross-encoder reranking) with a measured, reproducible lift.
- **Numeric-aware retrieval** — a structured fact store for exact figures and like-for-like
  cross-company comparisons, plus table-dense passage boosting for figure questions.
- **Query understanding** — abbreviation expansion, multi-company fan-out, and conversational
  follow-up resolution ahead of retrieval.
- **Evaluation-driven development** — an offline harness with IR metrics and LLM-as-judge faithfulness.
- **Anti-hallucination by design** — strict grounding, explicit abstention, and a faithfulness guardrail.
- **Production hygiene** — embedding cache, clean `src/` packaging, env-driven config, tests, and four
  interfaces (web, terminal, CLI, MCP) over one shared core.

