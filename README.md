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

## Running tests

```bash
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
