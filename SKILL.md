---
name: gemini-pdf-analyzer
description: "Analyze PDFs with Gemini — native inline analysis, LlamaParse structured extraction, or File Search RAG. Use when: user wants to analyze, extract, summarize, or query PDF/image documents. Three modes: gemini (fast, inline), llamaparse (structured tables + text), rag (persistent multi-doc retrieval with grounding). NOT for: image-only PDFs without text layers (gemini/llamaparse modes). Prefer over built-in pdf tool for large PDFs (>5MB) or when quality matters."
---

# gemini-pdf-analyzer — PDF Analysis with Gemini

Analyze any PDF using Gemini. Accepts URL or local file path. Three analysis modes.

## Auth

`GOOGLE_API_KEY` environment variable required.

## Usage

```bash
# Default mode — Gemini native (fast, inline PDF analysis)
uv run analyze-pdf "https://example.com/report.pdf" "Summarize the key findings"

# LlamaParse mode — structured extraction (tables + text, then Gemini summary)
uv run analyze-pdf --mode llamaparse "report.pdf" "Extract all financial tables and summarize trends"
```

## Modes

| Mode | Best for | Requires |
|---|---|---|
| `gemini` (default) | Fast analysis, summaries, Q&A, most PDFs | `GOOGLE_API_KEY` only |
| `llamaparse` | Dense tables, financial PDFs, complex layouts | `GOOGLE_API_KEY` + `LLAMA_CLOUD_API_KEY` |
| `rag` | Multi-doc retrieval, grounded answers, persistent stores | `GOOGLE_API_KEY` only |

## Flags (gemini / llamaparse modes)

| Flag | Default | Notes |
|---|---|---|
| `--mode` | `gemini` | `gemini` or `llamaparse` |
| `pdf_source` | — | URL or local file path (required) |
| `prompt` | — | Analysis instruction (required) |

## RAG Mode

```bash
# Create a multimodal store (embedding model is fixed at creation time)
uv run analyze-pdf rag store create mystore --display-name "Research"

# Index documents (PDFs, images)
uv run analyze-pdf rag index mystore report.pdf --meta year=2024
uv run analyze-pdf rag index mystore chart.png

# Query with grounded answer
uv run analyze-pdf rag query mystore "What are the key risks?" --save

# Manage stores and documents
uv run analyze-pdf rag store list
uv run analyze-pdf rag doc list mystore
uv run analyze-pdf rag store delete mystore --force
```

## Output

Reports saved to `./reports/` with timestamp. LlamaParse mode generates 3 files: `_parsed.md`, `_tables.md`, `_analysis.txt`. RAG query with `--save` generates `_grounding.json`.

## Env vars

| Var | Mode | Default |
|---|---|---|
| `GOOGLE_API_KEY` | all | required |
| `GEMINI_MODEL` | gemini, rag query | `gemini-3.1-pro-preview` (gemini), `gemini-3-flash-preview` (rag) |
| `RAG_EMBEDDING_MODEL` | rag store create | `models/gemini-embedding-2` |
| `LLAMA_CLOUD_API_KEY` | llamaparse | required |
| `LLAMAPARSE_MODEL` | llamaparse | `gemini-3.1-pro` |
| `SUMMARY_MODEL` | llamaparse | `gemini-3-flash-preview` |

## Gotchas

- **Prefer over built-in `pdf` tool for large PDFs (>5MB).** Inline byte limits can cause failures on larger documents.
- **LlamaParse mode requires extra install:** `uv sync --extra llamaparse`
- **llama-cloud-services is deprecated** (EOL May 1, 2026). Migration to `llama-cloud>=1.0` is still needed.
- **RAG embedding model is immutable.** Set at store creation time; cannot be changed later.
- **RAG stores require `google-genai>=1.75.0`** for multimodal store creation with `gemini-embedding-2`.
- **Reports output to `./reports/`** relative to the working directory.
- **Latency:** gemini mode ~15-30s. LlamaParse mode ~60-120s. RAG indexing ~30-60s per doc.
