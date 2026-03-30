---
name: gemini-pdf-analyzer
description: "Analyze PDFs with Gemini — native inline analysis or LlamaParse structured extraction. Use when: user wants to analyze, extract, or summarize PDF documents. Two modes: gemini (fast, inline) and llamaparse (structured tables + text). NOT for: image-only PDFs without text layers."
---

# gemini-pdf-analyzer — PDF Analysis with Gemini

Analyze any PDF using Gemini. Download from URL or use local file. Two analysis modes.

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
| `gemini` (default) | Fast analysis, summaries, Q&A | `GOOGLE_API_KEY` only |
| `llamaparse` | Dense tables, financial PDFs | `GOOGLE_API_KEY` + `LLAMA_CLOUD_API_KEY` |

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--mode` | `gemini` | `gemini` or `llamaparse` |
| `pdf_source` | — | URL or local file path (required) |
| `prompt` | — | Analysis instruction (required) |

## Output

Reports saved to `./reports/` with timestamp. LlamaParse mode generates 3 files: `_parsed.md`, `_tables.md`, `_analysis.txt`.

## Gotchas

- **LlamaParse mode requires extra install:** `uv sync --extra llamaparse`
- **llama-cloud-services is deprecated** (EOL May 1, 2026). Migration to llama-cloud >= 1.0 needed.
- **Large PDFs** may fail with inline mode — Gemini has context limits for inline bytes.
