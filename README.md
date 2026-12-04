# arXiv Research Assistant

Ask technical questions about a set of arXiv papers and get answers that cite
the exact passage, table or figure they came from. Every citation is checked
against the retrieved passages. There is also an evaluation runner that scores
retrieval, citations and refusals.

## What this is (and isn't)

This is a **query-routed hybrid RAG pipeline**. It is not an autonomous agent.
For each question, one LLM call classifies the query. The category then picks a
**fixed** retrieval strategy, and the rest runs as a straight pipeline:

- There is no tool-calling loop, no planner and no repeated "search again"
  step. The model never decides what to retrieve next.
- The only feedback step is in generation. If the answer cites a source that
  wasn't retrieved, or cites nothing, the model is asked once more. If it still
  has no valid citation, the user gets a refusal.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Offline ingestion (src/ingestion)"]
        PDF[arXiv PDFs] --> Docling[Docling parse<br/>sections, tables, figures, LaTeX]
        PDF -.optional.-> GROBID[GROBID references]
        Docling --> Chunk[Typed chunks<br/>paragraph / table / figure / equation]
        Chunk --> Enrich[Gemini enrichment<br/>element descriptions,<br/>hypothetical questions, keywords]
        Enrich --> Embed[BGE-M3<br/>dense content + dense question<br/>+ sparse keywords]
        Embed --> Qdrant[(Qdrant)]
        Docling --> Figs[data/figures/*.png]
    end

    subgraph Query["Per question (src/retrieval, src/generation)"]
        Q[Question] --> Classify[Classify intent + category<br/>Gemini, 1 call]
        Classify -->|conversational / out of scope| Canned[Canned reply]
        Classify -->|retrieval| Strategy[Pick preset strategy]
        Strategy --> Expand[Optional: RAG-Fusion variants,<br/>sub-question decomposition,<br/>metadata filters]
        Expand --> Search[3 lanes per query:<br/>sparse keywords, dense content,<br/>dense question]
        Search --> RRF[RRF merge]
        RRF --> Rerank[BGE-reranker-v2-m3<br/>+ relevance floor]
        Rerank --> MMR[Optional MMR diversity]
        MMR --> Context[Context grouped by paper,<br/>tagged arxiv:ID + section / Table N / Figure N]
        Context --> Generate[Gemini answer<br/>with inline tags]
        Generate --> Validate{Tags match<br/>retrieved chunks?}
        Validate -->|no: retry once| Generate
        Validate --> Answer[Answer + citations<br/>+ sources + figure images]
    end

    Qdrant --> Search
    Figs --> Answer
```

The routing table lives in `src/retrieval/strategies.py`:

| Category | Query expansion | Rerank pool | Kept | MMR λ |
|---|---|---|---|---|
| specific_factual | none | 30 | 8 | off |
| conceptual | RAG-Fusion (4 variants) | 40 | 8 | 0.6 |
| exploratory | RAG-Fusion (4 variants) | 50 | 10 | 0.7 |
| comparative | decompose into sub-questions | 30 | 8 | off |
| metadata_driven | LLM-extracted Qdrant filters | 40 | 8 | off |
| low confidence / routing off | none | 40 | 8 | off |

`docs/assets/architecture.png` is the **target** design. Some parts of it are
not built yet: Postgres as the source of truth, Airflow orchestration, neighbour
chunk expansion and the stress-test suite. `roadmap.md` tracks progress.

### Citations, tables and figures

- Each passage in the prompt gets a tag such as `[arxiv:1706.03762, 3 Model
  Architecture > 3.2 Attention]`. Tables and figures are tagged by their
  caption label, e.g. `[arxiv:1706.03762, Table 2]`.
- Figure and table chunks include the description written at ingest time, so
  the model can answer about the content of a plot, not just its caption.
- The answer's tags are parsed and matched to the retrieved chunks. The API
  returns `citations` (each tag and the chunks behind it) and
  `invalid_citations` (tags that match nothing).
- Figure images are served at `/figures/<arxiv_id>/fig_N.png`. The web UI
  shows them under Sources.

## Setup

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/), Docker (for
Qdrant), and a free [Gemini API key](https://aistudio.google.com/apikey).
The built-in rate limiter keeps calls within the free-tier limits.

```bash
uv sync --locked                 # exact versions from uv.lock (CPU-only torch)
cp .env.example .env             # then set GEMINI_API_KEY
docker compose up -d research-assistant-qdrant
```

To extract references as well, run `docker compose up -d grobid` and set
`GROBID_ENABLED=true`.

When you run the app on your machine instead of in Docker, set
`QDRANT_URL=http://localhost:6333` in `.env`. On first use, the BGE-M3
embedder, the reranker and Docling's layout models download from Hugging Face
(a few GB).

## Usage

Ingest PDFs. Name files by arXiv id (e.g. `1706.03762.pdf`) so authors,
year and category are fetched from arXiv. Other names get minimal metadata.
`src/scripts/download_papers_given_id.py` downloads papers by id.

```bash
uv run python -m src.ingestion.cli -b data/                 # whole folder
uv run python -m src.ingestion.cli -i data/1706.03762.pdf   # selected files
uv run python -m src.ingestion.cli -b data/ --no-enrich     # no LLM calls
```

Run the API and web UI at http://localhost:8000:

```bash
uv run fastapi dev
```

- `POST /retrieve/` returns the final response as JSON.
- `POST /retrieve/stream` streams one NDJSON trace event per pipeline stage,
  then the final response.

## Evaluation

```bash
uv run python -m src.evaluation.run --cases evals/seed.jsonl -k 5
```

Each case runs through the same engine the API uses. Results are written to
`evals/results/`. The runner reports:

- recall@k, MRR and nDCG@k against gold evidence. Gold evidence is given as a
  paper id plus a caption label or section, so it still matches after a
  re-index.
- citation validity: the share of answer tags that point at a retrieved chunk.
- whether the answer cites a gold chunk.
- expected-substring checks on the answer.
- refusal accuracy on out-of-scope and not-in-corpus questions.
- p50 and p95 latency.

The seed set covers the sample papers in `data/`. It checks whether answers
cite real retrieved evidence. It does **not** run an LLM judge for
faithfulness, so a wrong claim attached to a valid tag is not caught.

## Development

```bash
uv run --locked pytest           # offline: LLM, embedder, reranker and Qdrant are faked
uv run --locked ruff check && uv run --locked ruff format --check
uv run --locked mypy
```

CI (`.github/workflows/ci.yml`) runs the same checks on every pull request.
The pre-commit hooks (`uv run --locked pre-commit install`) run the same lint
and type checks locally.

On Windows, if ingestion fails with a `torch` / `c10.dll` load error, install
the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

## Project layout

```
src/ingestion/    parse -> chunk -> enrich -> embed -> Qdrant
src/retrieval/    query router, strategies, hybrid search, rerank, MMR, API routes
src/generation/   context assembly, answer generation, citation validation
src/llm/          provider interface, Gemini client, prompts, rate limiter
src/evaluation/   eval set loader, metrics, runner
frontend/         static chat UI with a live reasoning trace
evals/            eval cases
notebooks/        parser and reranker experiments
```
