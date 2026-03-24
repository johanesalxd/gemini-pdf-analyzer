# gemini-pdf-analyzer

A generic CLI tool to analyze any PDF using Gemini via Google Vertex AI and ADC.
Pass any PDF URL and a natural language prompt — get a full analysis saved to `./reports/`.

## How it works

1. Downloads the PDF from the given URL
2. Passes the PDF bytes inline to Gemini via the Vertex AI API
3. Runs your analysis prompt against the full document
4. Prints the result and saves a timestamped report to `./reports/`

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- Google Cloud ADC configured:
  ```bash
  gcloud auth application-default login
  ```
- A GCP project with Vertex AI API enabled

## Setup

```bash
# Install dependencies
uv sync

# Copy and fill in environment config
cp .env.example .env
# Edit .env with your GCP project ID and preferred model
```

## Usage

```bash
uv run analyze_pdf_gemini.py <pdf_url> "<analysis_prompt>"
```

The default mode is `--mode gemini`. Use `--mode llamaparse` for complex financial PDFs (see below).

### Example

```bash
uv run analyze_pdf_gemini.py \
  "https://example.com/report.pdf" \
  "Summarize the key findings and their business implications"
```

## Configuration (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | ✅ | — | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | ❌ | `global` | Vertex AI location |
| `GEMINI_MODEL` | ❌ | `publishers/google/models/gemini-3.1-pro-preview` | Vertex model string |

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

## Provenance

This repository was generated from [`prompt.txt`](./prompt.txt) using an AI coding agent.
