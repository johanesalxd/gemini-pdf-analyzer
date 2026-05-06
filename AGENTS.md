# AGENTS.md

Project-level directives for AI coding agents operating in this repository.
These rules take precedence over any global agent configuration when they conflict.

## Project Overview

`gemini-pdf-analyzer` is a multi-file CLI tool (analyze_pdf_gemini.py dispatcher + pipeline modules) that
downloads a PDF from a URL, passes it inline to Google Gemini via API key auth,
and saves the analysis to `./reports/`. There is no application framework or
server — keep the design simple and file-based.

## Environment

- **Python:** 3.13+ (target). Currently running 3.13 in the dev venv.
- **Package manager:** `uv` exclusively. Never use `pip`, `pip-tools`, or `poetry`.
- **Config:** `pyproject.toml` only. Do not create `requirements.txt`.
- **Lock file:** `uv.lock` is committed. Run `uv sync` after changing deps.
- **Dev environment:** activate with `source .venv/bin/activate` or prefix all
  commands with `uv run`.

## Build / Dependency Commands

```bash
# Install / sync all dependencies (including dev extras)
uv sync --extra dev

# Install all extras (needed to run full test suite including llamaparse tests)
uv sync --extra dev --extra llamaparse

# Add a runtime dependency
uv add <package>

# Add a dev-only dependency
uv add --dev <package>

# Remove a dependency
uv remove <package>
```

## Lint and Format Commands

```bash
# Check for lint errors
uv run ruff check .

# Auto-fix lint errors where possible
uv run ruff check --fix .

# Check formatting (dry-run)
uv run ruff format --check .

# Apply formatting
uv run ruff format .
```

Always run `ruff format` then `ruff check` before committing. Both must pass
with zero errors or warnings.

## Test Commands

```bash
# Run all tests
uv run pytest tests/ -v

# Run a single test by name
uv run pytest tests/test_pipeline_gemini.py::test_happy_path -v

# Run tests matching a keyword
uv run pytest tests/ -v -k "download"
```

All tests must pass before committing. Never make real Gemini API calls from
tests — mock all external calls.

## Repository Layout

```
analyze_pdf_gemini.py     CLI entry point — argparse dispatcher
pipeline_gemini.py        Gemini-native pipeline (inline bytes, API key auth)
pipeline_llamaparse.py    LlamaParse + Gemini pipeline (structured extraction)
pipeline_rag.py           Gemini File Search RAG pipeline (store/index/query)
tests/
  conftest.py             sys.path bootstrap
  test_pipeline_gemini.py Tests for Gemini-native pipeline
  test_pipeline_llamaparse.py Tests for LlamaParse pipeline
  test_pipeline_rag.py    Tests for File Search RAG pipeline
reports/                  Output directory (gitignored except .gitkeep)
pyproject.toml            Dependencies (use `uv sync --extra llamaparse` for LlamaParse)
.env.example              Environment variable template
.rag_registry.json        Local store alias cache (gitignored, auto-generated)
prompt.txt                Original AI generation prompt — do not delete
```

## Code Style

This project follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
enforced by `ruff`. Key rules:

### Imports

Three groups separated by blank lines: stdlib, third-party, local. Alphabetically
sorted within each group.

```python
import datetime
import os
import re
import sys

import google.genai as genai
from google.genai import types
import requests
```

### Formatting

- 4 spaces for indentation (no tabs).
- Maximum line length: 100 characters.
- `ruff format` is the canonical formatter; do not manually wrap lines that ruff
  would not wrap.

### Type Hints

Use modern Python 3.10+ syntax. Do not import from `typing` except for `Any`.

```python
# Correct
def save_report(text: str, path: str | None = None) -> str: ...

# Wrong
from typing import Optional
def save_report(text: str, path: Optional[str] = None) -> str: ...
```

### Naming

| Construct | Convention |
|---|---|
| Functions, variables | `snake_case` |
| Constants (module-level) | `UPPER_SNAKE_CASE` |
| Classes | `PascalCase` |
| Private helpers | `_leading_underscore` |

### Docstrings

Google-style with `Args:`, `Returns:`, `Raises:` sections. Required for all
public functions. Optional for short private helpers (< 5 statements, obvious
intent).

```python
def analyze(pdf_bytes: bytes, prompt: str) -> str:
    """Sends PDF bytes to Gemini and returns the analysis text.

    Args:
        pdf_bytes: Raw PDF content.
        prompt: Natural language analysis instruction.

    Returns:
        The model's response text.

    Raises:
        Exception: If the Gemini API call fails.
    """
```

### Logging

Use `%s` lazy formatting in log calls. Do not use f-strings in log statements.

```python
# Correct
logger.info("Downloaded %s bytes from %s", len(data), url)

# Wrong
logger.info(f"Downloaded {len(data)} bytes from {url}")
```

### Error Handling

- Catch specific exceptions before the broad `Exception` fallback.
- Print a clear human-readable message to stdout before calling `sys.exit(1)`.
- Do not swallow exceptions silently.

```python
except requests.exceptions.RequestException as e:
    print(f"Error downloading PDF: {e}")
    sys.exit(1)
except Exception as e:
    print(f"An error occurred: {e}")
    sys.exit(1)
```

## Testing Guidelines

- Framework: `pytest` (standalone functions, no `unittest.TestCase` classes).
- Naming: `test_<function>_<scenario>` e.g. `test_happy_path`, `test_download_failure`.
- Mock **all** external I/O: `requests.get`, `google.genai.Client` and all its
  methods. Use `unittest.mock.patch` and `MagicMock`.
- Use bare `assert` statements.
- Use `pytest.raises(SystemExit)` to assert `sys.exit(1)` behaviour.
- Use `tmp_path` fixture for any filesystem writes.
- Do not add test dependencies beyond `pytest`.

## Environment Variables

### Gemini mode (all runs)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | yes | — | Google AI API key |
| `GEMINI_MODEL` | no | `gemini-3.1-pro-preview` | Gemini model string |

### LlamaParse mode (`--mode llamaparse` only)

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLAMA_CLOUD_API_KEY` | yes | — | LlamaCloud API key |
| `LLAMAPARSE_MODEL` | no | `gemini-3.1-pro` | LlamaParse backend model |
| `SUMMARY_MODEL` | no | `gemini-3-flash-preview` | Gemini model for summarization |
| `LLAMAPARSE_PROMPT_TEMPLATE` | no | built-in | Override the Jinja2 prompt template |

### RAG mode (`rag` command group)

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | yes | — | Google AI API key |
| `GEMINI_MODEL` | no | `gemini-3-flash-preview` | Generation model for `rag query` |
| `RAG_EMBEDDING_MODEL` | no | `models/gemini-embedding-2` | Embedding model for new stores (set at creation, immutable) |

Copy `.env.example` to `.env` and fill in values. Never commit `.env`.

## Security

- Never hardcode credentials or project IDs in source files.
- Never log or print environment variable values.
- `.env` is gitignored — keep it that way.
- Generated reports in `reports/` are gitignored — do not force-add them.

## Git Commits

Format: `<type>: <subject>` (imperative mood, ≤ 50 chars, no trailing period).

Types: `feat`, `fix`, `refactor`, `test`, `chore`, `docs`.

Do not push to remote — that is a user-only operation.
