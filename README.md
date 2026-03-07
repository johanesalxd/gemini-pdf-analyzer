# gemini-pdf-analyzer

A generic CLI tool to analyze any PDF using Gemini via Google Vertex AI and ADC.
Pass any PDF URL and a natural language prompt — get a full analysis saved to `./reports/`.

## How it works

1. Downloads the PDF from the given URL
2. Passes the PDF bytes inline to Gemini via the Vertex AI API
3. Runs your analysis prompt against the full document
4. Prints the result and saves a timestamped report to `./reports/`

## Prerequisites

- Python 3.11+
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

## Running tests

```bash
uv run pytest tests/ -v
```

## Provenance

This repository was generated from [`prompt.txt`](./prompt.txt) using an AI coding agent.
