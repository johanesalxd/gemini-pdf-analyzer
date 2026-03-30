# Plan 001 — LlamaParse Integration
## Task slug: llamaparse-integration
## Estimated complexity: medium (4-phase refactor + new async pipeline)

---

## Context

This repo is a CLI tool that analyzes PDFs using Gemini via Vertex AI.
Current architecture: single file (`analyze_pdf_gemini.py`), 79 lines,
downloads PDF bytes inline and sends to Gemini 3.1 Pro.

We are adding a `--mode llamaparse` path that uses LlamaParse (LlamaCloud)
for structured extraction of complex PDFs (brokerage statements, dense tables),
then Gemini Flash for final summarization. The existing Gemini-native path
must remain fully unchanged and all existing tests must continue to pass.

Reference implementation studied:
- https://github.com/run-llama/llamaparse-gemini-demo
- https://developers.googleblog.com/build-a-smart-financial-assistant-with-llamaparse-and-gemini-31/

Key decision: use `asyncio.gather()` for parallel extraction instead of
the `llama-index-workflows` event bus (unstable dependency, avoid it).

---

## Phase 1 — Refactor: Extract Gemini Pipeline

### Goal
Extract the Gemini-native pipeline out of `analyze_pdf_gemini.py` into
`pipeline_gemini.py` without changing any behavior. CLI entry point becomes
a thin dispatcher.

### Write the following files to the current working directory:

**`pipeline_gemini.py`** — extracted Gemini-native pipeline

```python
"""Gemini-native PDF analysis pipeline using Vertex AI inline bytes."""
from __future__ import annotations

import os
import re
import datetime

import requests
import google.genai as genai
from google.genai import types


def run(pdf_url: str, prompt: str) -> None:
    """Download a PDF from pdf_url and analyze it with Gemini.

    Args:
        pdf_url: HTTP/HTTPS URL of the PDF to analyze.
        prompt: Natural language analysis instruction.

    Raises:
        SystemExit: On any error (download failure, API error, missing env var).
    """
    google_cloud_project = os.environ["GOOGLE_CLOUD_PROJECT"]
    google_cloud_location = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
    gemini_model = os.getenv(
        "GEMINI_MODEL", "publishers/google/models/gemini-3.1-pro-preview"
    )

    client = genai.Client(
        vertexai=True,
        project=google_cloud_project,
        location=google_cloud_location,
    )

    try:
        print(f"Downloading {pdf_url}...")
        response = requests.get(pdf_url, timeout=60)
        response.raise_for_status()
        pdf_bytes = response.content
        print(f"Downloaded {len(pdf_bytes):,} bytes. Sending to {gemini_model}...")

        result = client.models.generate_content(
            model=gemini_model,
            contents=[
                types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                prompt,
            ],
        )
        output_text = result.text

        print("\n--- Analysis Result ---\n")
        print(output_text)
        print("\n-----------------------\n")

        _save_report(pdf_url, output_text)

    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}")
        raise SystemExit(1) from e
    except KeyError as e:
        print(f"Missing required environment variable: {e}")
        raise SystemExit(1) from e
    except Exception as e:  # noqa: BLE001
        print(f"An error occurred: {e}")
        raise SystemExit(1) from e


def _save_report(pdf_url: str, text: str) -> str:
    """Save analysis text to ./reports/ and return the file path.

    Args:
        pdf_url: Original PDF URL (used to derive the filename).
        text: Analysis text to persist.

    Returns:
        Path of the saved report file.
    """
    os.makedirs("./reports", exist_ok=True)
    filename = pdf_url.split("/")[-1].split("?")[0]
    if not filename.endswith(".pdf"):
        filename = "document.pdf"
    safe_filename = re.sub(r"[^A-Za-z0-9_\-.]", "_", filename)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"./reports/{safe_filename}_{timestamp}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Report saved to {report_path}")
    return report_path
```

**`pipeline_llamaparse.py`** — new LlamaParse async pipeline

```python
"""LlamaParse + Gemini pipeline for structured extraction of complex PDFs."""
from __future__ import annotations

import asyncio
import os
import re
import datetime
import tempfile
from pathlib import Path

import requests
import google.genai as genai
from jinja2 import Template


_DEFAULT_TEMPLATE = """\
# Document Text

{{ extracted_text }}

# Tables

{{ extracted_tables }}

## Task

{{ user_prompt }}
"""


def run(pdf_source: str, prompt: str) -> None:
    """Analyze a PDF using LlamaParse for structured extraction + Gemini for summarization.

    Args:
        pdf_source: HTTP/HTTPS URL or local file path of the PDF.
        prompt: Natural language analysis instruction.

    Raises:
        SystemExit: On any error.
    """
    try:
        asyncio.run(_run_async(pdf_source, prompt))
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"An error occurred: {e}")
        raise SystemExit(1) from e


async def _run_async(pdf_source: str, prompt: str) -> None:
    """Async entry point for the LlamaParse pipeline."""
    # Resolve to a local file path (download if URL)
    if pdf_source.startswith("http://") or pdf_source.startswith("https://"):
        local_path = await _download_to_tmp(pdf_source)
        cleanup = True
    else:
        local_path = pdf_source
        cleanup = False

    try:
        await _run_pipeline(local_path, prompt, pdf_source)
    finally:
        if cleanup:
            try:
                Path(local_path).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass


async def _download_to_tmp(url: str) -> str:
    """Download a PDF from url to a temp file and return the local path."""
    print(f"Downloading {url}...")
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}")
        raise SystemExit(1) from e

    suffix = ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(response.content)
        print(f"Downloaded {len(response.content):,} bytes to {tmp.name}")
        return tmp.name


async def _run_pipeline(local_path: str, user_prompt: str, original_source: str) -> None:
    """Run the full LlamaParse -> extract -> summarize pipeline."""
    from llama_cloud_services import LlamaParse
    from llama_cloud_services.parse.types import ResultType

    llama_api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not llama_api_key:
        print("Missing required environment variable: LLAMA_CLOUD_API_KEY")
        raise SystemExit(1)

    llamaparse_model = os.getenv("LLAMAPARSE_MODEL", "gemini-3.1-pro")
    summary_model = os.getenv("SUMMARY_MODEL", "gemini-3-flash-preview")
    google_cloud_project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    google_cloud_location = os.getenv("GOOGLE_CLOUD_LOCATION", "global")

    if not google_cloud_project:
        print("Missing required environment variable: GOOGLE_CLOUD_PROJECT")
        raise SystemExit(1)

    print(f"Parsing PDF with LlamaParse (model: {llamaparse_model})...")
    parser = LlamaParse(
        api_key=llama_api_key,
        parse_mode="parse_page_with_agent",
        model=llamaparse_model,
        result_type=ResultType.MD,
    )

    try:
        parsing_result = await parser.aparse(file_path=local_path)
    except Exception as e:  # noqa: BLE001
        print(f"LlamaParse parsing failed: {e}")
        raise SystemExit(1) from e

    print("Extracting text and tables in parallel...")
    text_task = asyncio.create_task(_extract_text(parsing_result))
    tables_task = asyncio.create_task(_extract_tables(parsing_result, parser))
    extracted_text, extracted_tables = await asyncio.gather(text_task, tables_task)

    print(f"Summarizing with Gemini ({summary_model})...")
    template_str = os.getenv("LLAMAPARSE_PROMPT_TEMPLATE", _DEFAULT_TEMPLATE)
    template = Template(template_str)
    final_prompt = template.render(
        extracted_text=extracted_text,
        extracted_tables=extracted_tables,
        user_prompt=user_prompt,
    )

    client = genai.Client(
        vertexai=True,
        project=google_cloud_project,
        location=google_cloud_location,
    )

    try:
        result = client.models.generate_content(
            model=f"publishers/google/models/{summary_model}",
            contents=[final_prompt],
        )
        output_text = result.text
    except Exception as e:  # noqa: BLE001
        print(f"Gemini summarization failed: {e}")
        raise SystemExit(1) from e

    print("\n--- Analysis Result ---\n")
    print(output_text)
    print("\n-----------------------\n")

    _save_reports(original_source, extracted_text, extracted_tables, output_text)


async def _extract_text(parsing_result) -> str:  # type: ignore[type-arg]
    """Extract full Markdown text from a LlamaParse result."""
    try:
        pages = await parsing_result.aget_markdown()
        if isinstance(pages, list):
            return "\n\n".join(str(p) for p in pages)
        return str(pages)
    except Exception as e:  # noqa: BLE001
        print(f"Warning: text extraction failed ({e}), using empty string")
        return ""


async def _extract_tables(parsing_result, parser) -> str:  # type: ignore[type-arg]
    """Extract tables from a LlamaParse result and return as Markdown."""
    import pandas as pd
    import io

    try:
        table_data = await parsing_result.aget_json()
        if not table_data:
            return "(no tables found)"

        tables_md_parts: list[str] = []
        for i, item in enumerate(table_data):
            csv_content = item.get("csv", "")
            if not csv_content:
                continue
            try:
                df = pd.read_csv(io.StringIO(csv_content))
                tables_md_parts.append(f"### Table {i + 1}\n\n{df.to_markdown(index=False)}")
            except Exception:  # noqa: BLE001
                tables_md_parts.append(f"### Table {i + 1}\n\n```\n{csv_content}\n```")

        return "\n\n".join(tables_md_parts) if tables_md_parts else "(no tables found)"
    except Exception as e:  # noqa: BLE001
        print(f"Warning: table extraction failed ({e}), using empty string")
        return "(table extraction failed)"


def _save_reports(
    source: str,
    extracted_text: str,
    extracted_tables: str,
    analysis: str,
) -> None:
    """Save LlamaParse pipeline outputs to ./reports/.

    Args:
        source: Original PDF URL or path (used to derive filename prefix).
        extracted_text: Parsed Markdown text from LlamaParse.
        extracted_tables: Extracted tables as Markdown.
        analysis: Final LLM analysis/summary text.
    """
    os.makedirs("./reports", exist_ok=True)
    filename = source.split("/")[-1].split("?")[0]
    if not filename.endswith(".pdf"):
        filename = "document.pdf"
    safe_filename = re.sub(r"[^A-Za-z0-9_\-.]", "_", filename)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"./reports/{safe_filename}_{timestamp}"

    parsed_path = f"{prefix}_parsed.md"
    tables_path = f"{prefix}_tables.md"
    analysis_path = f"{prefix}_analysis.txt"

    with open(parsed_path, "w", encoding="utf-8") as f:
        f.write(extracted_text)
    with open(tables_path, "w", encoding="utf-8") as f:
        f.write(extracted_tables)
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write(analysis)

    print(f"Reports saved:")
    print(f"  Parsed text : {parsed_path}")
    print(f"  Tables      : {tables_path}")
    print(f"  Analysis    : {analysis_path}")
```

**`analyze_pdf_gemini.py`** — updated CLI entry point (replaces existing file entirely)

```python
"""CLI entry point for gemini-pdf-analyzer.

Usage:
    uv run analyze_pdf_gemini.py <pdf_url> "<prompt>"
    uv run analyze_pdf_gemini.py --mode gemini <pdf_url> "<prompt>"
    uv run analyze_pdf_gemini.py --mode llamaparse <pdf_path_or_url> "<prompt>"
"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate pipeline."""
    parser = argparse.ArgumentParser(
        description="Analyze a PDF using Gemini (optionally via LlamaParse).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Gemini-native (default)
  uv run analyze_pdf_gemini.py https://example.com/report.pdf "Summarize key findings"

  # LlamaParse mode (complex financial PDFs)
  uv run analyze_pdf_gemini.py --mode llamaparse statement.pdf "Explain my portfolio"
""",
    )
    parser.add_argument(
        "--mode",
        choices=["gemini", "llamaparse"],
        default="gemini",
        help="Pipeline to use (default: gemini)",
    )
    parser.add_argument("pdf_source", help="PDF URL or local file path")
    parser.add_argument("prompt", help="Natural language analysis instruction")

    # Support legacy positional-only usage (no --mode flag)
    # If first arg is not a flag, treat as positional (backward compat)
    args = parser.parse_args()

    if args.mode == "llamaparse":
        try:
            import pipeline_llamaparse
        except ImportError:
            print(
                "LlamaParse dependencies not installed. Run:\n"
                "  uv sync --extra llamaparse"
            )
            sys.exit(1)
        pipeline_llamaparse.run(args.pdf_source, args.prompt)
    else:
        import pipeline_gemini
        pipeline_gemini.run(args.pdf_source, args.prompt)


if __name__ == "__main__":
    main()
```

**`pyproject.toml`** — updated with optional deps and Python 3.13 floor

```toml
[project]
name = "gemini-pdf-analyzer"
version = "0.2.0"
description = "Analyze PDFs with Gemini (native) or LlamaParse + Gemini (structured)"
requires-python = ">=3.13"
dependencies = [
    "google-genai>=1.66.0",
    "python-dotenv>=1.2.2",
    "requests>=2.32.5",
]

[project.optional-dependencies]
llamaparse = [
    "llama-cloud-services>=0.6.89",
    "pandas>=2.3.3",
    "tabulate>=0.9.0",
    "jinja2>=3.0",
]
dev = [
    "pytest>=9.0.2",
    "ruff>=0.15.5",
]

[project.scripts]
analyze-pdf = "analyze_pdf_gemini:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "BLE"]
```

**`.env.example`** — updated with new LlamaParse vars

```
# Required for all modes
GOOGLE_CLOUD_PROJECT=your-gcp-project-id

# Optional for all modes
GOOGLE_CLOUD_LOCATION=global
GEMINI_MODEL=publishers/google/models/gemini-3.1-pro-preview

# Required for --mode llamaparse
LLAMA_CLOUD_API_KEY=your-llamacloud-api-key

# Optional for --mode llamaparse
LLAMAPARSE_MODEL=gemini-3.1-pro
SUMMARY_MODEL=gemini-3-flash-preview
LLAMAPARSE_PROMPT_TEMPLATE=
```

**`tests/test_pipeline_gemini.py`** — existing tests, updated imports

Rename `tests/test_analyze.py` to `tests/test_pipeline_gemini.py` and update the import:
- Change `import analyze_pdf_gemini as mod` to `import pipeline_gemini as mod`
- Change all `mod.main()` calls to `mod.run(pdf_url, prompt)` with explicit args
- Remove the `reload_main()` helper (no longer needed — pipeline_gemini has no module-level env reads)
- The `os.chdir(tmp_path)` pattern stays for report path isolation

Rewrite the file as follows:

```python
"""Tests for the Gemini-native pipeline."""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline_gemini as mod


TEST_URL = "https://example.com/test.pdf"
TEST_PROMPT = "Summarize this document"
FAKE_PDF_BYTES = b"%PDF-1.4 fake content"
FAKE_RESULT_TEXT = "This is a test summary."


@pytest.fixture
def mock_client_cls():
    with patch("pipeline_gemini.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_result = MagicMock()
        mock_result.text = FAKE_RESULT_TEXT
        mock_client.models.generate_content.return_value = mock_result
        yield mock_cls


@pytest.fixture
def mock_get():
    with patch("pipeline_gemini.requests.get") as mock:
        mock_response = MagicMock()
        mock_response.content = FAKE_PDF_BYTES
        mock_response.raise_for_status = MagicMock()
        mock.return_value = mock_response
        yield mock


def test_happy_path(mock_get, mock_client_cls, tmp_path):
    os.chdir(tmp_path)
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")
    mod.run(TEST_URL, TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == FAKE_RESULT_TEXT


def test_download_failure(mock_get, mock_client_cls):
    import requests as req
    mock_get.side_effect = req.exceptions.ConnectionError("no network")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_api_failure(mock_get, mock_client_cls):
    mock_client_cls.return_value.models.generate_content.side_effect = Exception("API down")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_http_error(mock_get, mock_client_cls):
    import requests as req
    mock_get.return_value.raise_for_status.side_effect = req.exceptions.HTTPError("404")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_missing_env_var(mock_get, mock_client_cls):
    env_backup = os.environ.pop("GOOGLE_CLOUD_PROJECT", None)
    try:
        with pytest.raises(SystemExit) as exc_info:
            mod.run(TEST_URL, TEST_PROMPT)
        assert exc_info.value.code == 1
    finally:
        if env_backup is not None:
            os.environ["GOOGLE_CLOUD_PROJECT"] = env_backup
```

**`tests/test_pipeline_llamaparse.py`** — new tests for LlamaParse pipeline

```python
"""Tests for the LlamaParse pipeline (mocked externals)."""
from __future__ import annotations

import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline_llamaparse as mod


TEST_URL = "https://example.com/statement.pdf"
TEST_LOCAL = "/tmp/test_statement.pdf"
TEST_PROMPT = "Explain my portfolio"
FAKE_PDF_BYTES = b"%PDF-1.4 fake"
FAKE_PARSED_MD = "# Statement\n\nPortfolio value: $100,000"
FAKE_TABLES_JSON = [{"csv": "Asset,Value\nStocks,60000\nBonds,40000"}]
FAKE_SUMMARY = "Your portfolio is 60% stocks and 40% bonds."


@pytest.fixture(autouse=True)
def set_env(monkeypatch):
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "test-llama-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")


@pytest.fixture
def mock_llamaparse():
    with patch("pipeline_llamaparse.LlamaParse") as mock_cls:
        mock_parser = MagicMock()
        mock_cls.return_value = mock_parser
        mock_result = MagicMock()
        mock_result.aget_markdown = AsyncMock(return_value=[FAKE_PARSED_MD])
        mock_result.aget_json = AsyncMock(return_value=FAKE_TABLES_JSON)
        mock_parser.aparse = AsyncMock(return_value=mock_result)
        yield mock_cls, mock_parser


@pytest.fixture
def mock_gemini():
    with patch("pipeline_llamaparse.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_result = MagicMock()
        mock_result.text = FAKE_SUMMARY
        mock_client.models.generate_content.return_value = mock_result
        yield mock_cls


@pytest.fixture
def mock_download():
    with patch("pipeline_llamaparse.requests.get") as mock:
        mock_resp = MagicMock()
        mock_resp.content = FAKE_PDF_BYTES
        mock_resp.raise_for_status = MagicMock()
        mock.return_value = mock_resp
        yield mock


def test_llamaparse_happy_path_url(mock_download, mock_llamaparse, mock_gemini, tmp_path):
    os.chdir(tmp_path)
    with patch("pipeline_llamaparse.ResultType"):
        mod.run(TEST_URL, TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == FAKE_SUMMARY


def test_llamaparse_missing_api_key(monkeypatch, mock_download, mock_gemini):
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_parse_failure(mock_download, mock_llamaparse, mock_gemini):
    _, mock_parser = mock_llamaparse
    mock_parser.aparse = AsyncMock(side_effect=Exception("parse error"))
    with patch("pipeline_llamaparse.ResultType"):
        with pytest.raises(SystemExit) as exc_info:
            mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_download_failure(mock_download, mock_llamaparse, mock_gemini):
    import requests as req
    mock_download.side_effect = req.exceptions.ConnectionError("no network")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_gemini_failure(mock_download, mock_llamaparse, mock_gemini):
    mock_gemini.return_value.models.generate_content.side_effect = Exception("API down")
    with patch("pipeline_llamaparse.ResultType"):
        with pytest.raises(SystemExit) as exc_info:
            mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_mode_dispatch_gemini():
    with patch("pipeline_gemini.run") as mock_run:
        with patch("sys.argv", ["analyze_pdf_gemini.py", "--mode", "gemini", TEST_URL, TEST_PROMPT]):
            import analyze_pdf_gemini
            import importlib
            importlib.reload(analyze_pdf_gemini)
            analyze_pdf_gemini.main()
    mock_run.assert_called_once_with(TEST_URL, TEST_PROMPT)
```

**`README.md`** — update usage section

Add a new section after the existing Usage section:

```markdown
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
```

**`AGENTS.md`** — update the repository layout section

Find the existing layout description and replace it with:

```
## Repository Layout

analyze_pdf_gemini.py     CLI entry point — argparse dispatcher
pipeline_gemini.py        Gemini-native pipeline (inline bytes, Vertex AI)
pipeline_llamaparse.py    LlamaParse + Gemini pipeline (structured extraction)
tests/
  conftest.py             sys.path bootstrap
  test_pipeline_gemini.py Tests for Gemini-native pipeline
  test_pipeline_llamaparse.py Tests for LlamaParse pipeline
reports/                  Output directory (gitignored except .gitkeep)
pyproject.toml            Dependencies (use `uv sync --extra llamaparse` for LlamaParse)
.env.example              Environment variable template
prompt.txt                Original AI generation prompt — do not delete
```

---

## After writing all files:

1. Delete `tests/test_analyze.py` (replaced by `tests/test_pipeline_gemini.py`)
2. Run `uv sync` to refresh the lockfile
3. Run `uv run ruff check . && uv run ruff format --check .`
4. Run `uv run pytest tests/ -v`
5. All tests must pass before replying DONE

## Completion

After all files are written and all tests pass, reply exactly:
LLAMAPARSE-INTEGRATION-BUILD-DONE
