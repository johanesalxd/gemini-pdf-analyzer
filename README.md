# gemini-pdf-analyzer

A generic CLI tool to analyze any PDF using Gemini via API key auth.
Pass any PDF URL or local file path and a natural language prompt — get a full analysis saved to `./reports/`.

## How it works

1. Loads the PDF from the given URL or local file path
2. Passes the PDF bytes inline to Gemini via the API
3. Runs your analysis prompt against the full document
4. Prints the result and saves a timestamped report to `./reports/`

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- `GOOGLE_API_KEY` set in your environment

## Setup

```bash
# Install dependencies
uv sync

# Copy and fill in environment config
cp .env.example .env
# Edit .env with your Google API key and preferred model
```

## Usage

```bash
uv run analyze_pdf_gemini.py <pdf_url_or_path> "<analysis_prompt>"
```

The default mode is `--mode gemini`. Use `--mode llamaparse` for complex financial PDFs (see below).

### Example

```bash
uv run analyze_pdf_gemini.py \
  "https://example.com/report.pdf" \
  "Summarize the key findings and their business implications"

uv run analyze_pdf_gemini.py \
  "./statement.pdf" \
  "Summarize the key findings and their business implications"
```

## Configuration (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | ✅ | — | Google AI API key |
| `GEMINI_MODEL` | ❌ | `gemini-3.1-pro-preview` | Gemini model string |

## LlamaParse Mode (Complex Financial PDFs)

For brokerage statements, dense tables, and complex financial layouts,
use `--mode llamaparse` for structured extraction via LlamaParse + Gemini:

### Setup

```bash
# Install LlamaParse dependencies
uv sync --extra llamaparse

# Add your LlamaCloud API key to .env
echo "LLAMA_CLOUD_API_KEY=your-key-here" >> .env
```

### Usage

```bash
uv run analyze_pdf_gemini.py --mode llamaparse statement.pdf "Explain my portfolio performance"
uv run analyze_pdf_gemini.py --mode llamaparse https://example.com/report.pdf "Summarize key risks"
```

### Outputs (LlamaParse mode)

Three files are saved to `./reports/`:
- `*_parsed.md` — Full structured text extracted by LlamaParse
- `*_tables.md` — All tables as Markdown
- `*_analysis.txt` — Final Gemini analysis

### Environment Variables (LlamaParse mode)

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLAMA_CLOUD_API_KEY` | ✅ | — | LlamaCloud API key |
| `LLAMAPARSE_MODEL` | ❌ | `gemini-3.1-pro` | LlamaParse backend model |
| `SUMMARY_MODEL` | ❌ | `gemini-3-flash-preview` | Gemini model for summarization |
| `LLAMAPARSE_PROMPT_TEMPLATE` | ❌ | built-in | Override the Jinja2 prompt template |

### Deprecation notice

This mode uses `llama-cloud-services`, which is deprecated and will be maintained until **May 1, 2026**.
The successor package (`llama-cloud>=1.0`) has a different API and migration requires rewriting the pipeline.
Migration will be addressed before the deadline. See: https://github.com/run-llama/llama-cloud-py

## Gemini File Search RAG Mode

For persistent, multi-document retrieval-augmented generation (RAG), use the
`rag` command group. Stores are backed by Gemini File Search and support
multimodal documents (PDFs, images).

### Setup

`GOOGLE_API_KEY` is the only additional requirement. No new dependencies.

### Quickstart

```bash
# Create a store (alias is local; embedding model is fixed at creation time)
analyze-pdf rag store create mystore --display-name "Research Reports"

# Index a local PDF or URL
analyze-pdf rag index mystore report.pdf --meta year=2024 --meta tag=finance
analyze-pdf rag index mystore https://example.com/report.pdf

# Query with grounded answer (optionally save to reports/)
analyze-pdf rag query mystore "What are the key risks?" --save

# List stores and documents
analyze-pdf rag store list
analyze-pdf rag doc list mystore

# Delete a document or store
analyze-pdf rag doc delete mystore fileSearchStores/.../documents/...
analyze-pdf rag store delete mystore --force
```

### Command reference

```
analyze-pdf rag store create  <alias> [--display-name NAME] [--embedding-model MODEL]
analyze-pdf rag store list
analyze-pdf rag store get     <alias>
analyze-pdf rag store delete  <alias> --force
analyze-pdf rag index         <alias> <file_or_url> [--display-name NAME]
                              [--meta KEY=VALUE ...] [--max-tokens N] [--overlap-tokens N]
analyze-pdf rag doc list      <alias>
analyze-pdf rag doc get       <alias> <doc_name>
analyze-pdf rag doc delete    <alias> <doc_name>
analyze-pdf rag query         <alias> "<question>" [--filter EXPR] [--model MODEL] [--save]
```

### Local registry

Store aliases are tracked in `.rag_registry.json` (gitignored). This file is
a convenience cache only — the remote File Search store is always authoritative.

### Environment variables (RAG mode)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | ✅ | — | Google AI API key |
| `GEMINI_MODEL` | ❌ | `gemini-3-flash-preview` | Generation model for `rag query` |
| `RAG_EMBEDDING_MODEL` | ❌ | `models/gemini-embedding-2` | Embedding model for new stores (set at creation, immutable) |

## Running tests

```bash
# Install dev (and optionally llamaparse) extras first
uv sync --extra dev --extra llamaparse

# Run all tests
uv run pytest tests/ -v
```

## Agent Skill

This repo includes a `SKILL.md` for use with AI coding agents (Claude Code, Cursor, Windsurf, OpenCode, and others).

### Install via skills CLI

```bash
npx skills add johanesalxd/gemini-pdf-analyzer
```

### Manual install

```bash
cp SKILL.md ~/.claude/skills/gemini-pdf-analyzer/SKILL.md       # Claude Code
cp SKILL.md .cursor/skills/gemini-pdf-analyzer/SKILL.md         # Cursor
cp SKILL.md .opencode/skills/gemini-pdf-analyzer/SKILL.md       # OpenCode
```

## Provenance

This repository was generated from [`prompt.txt`](./prompt.txt) using an AI coding agent.
