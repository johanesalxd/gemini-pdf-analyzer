# Plan 002 — Audit Fix Build
## Task slug: audit-fixes
## Based on: verify-llamaparse-integration-20260324.txt audit findings

---

## Changes required (in priority order)

### FIX 1 — BUG-1: Null guard on result.text in pipeline_gemini.py

In `pipeline_gemini.py`, line ~48, `result.text` is `str | None`.
Guard it before passing to `_save_report`:

Change:
```python
output_text = result.text
```
To:
```python
output_text = result.text or ""
```

### FIX 2 — BUG-2: Null guard on result.text in pipeline_llamaparse.py

In `pipeline_llamaparse.py`, line ~144, same issue.

Change:
```python
output_text = result.text
```
To:
```python
output_text = result.text or ""
```

### FIX 3 — AGENTS.md: update Python version to 3.13+

In `AGENTS.md`, find any reference to "Python 3.11+" and update to "Python 3.13+".
The dev venv runs 3.13 and pyproject.toml enforces `>=3.13`.

### FIX 4 — AGENTS.md: update ruff line-length to 100

In `AGENTS.md`, find any reference to "88 characters" or "ruff default" line length
and update to "100 characters" to match the enforced pyproject.toml config.

### FIX 5 — README.md: update Python prerequisite to 3.13+

In `README.md`, update "Python 3.11+" to "Python 3.13+" in the Prerequisites section.

### FIX 6 — README.md: add --mode flag to primary Usage section

In `README.md`, after the existing Usage section, add a note that the default
mode is `--mode gemini`. Update the basic usage example to:

```bash
uv run analyze_pdf_gemini.py [--mode gemini|llamaparse] <pdf_url> "<prompt>"
```

Or add a line below the existing example:
> The default mode is `--mode gemini`. Use `--mode llamaparse` for complex financial PDFs.

### FIX 7 — tests/test_pipeline_gemini.py: cleanup

- Remove duplicate `sys.path.insert()` at line 11 (conftest.py already handles this)
- Add `test_save_report_no_pdf_extension()` to test the filename fallback branch:
  Call `mod.run()` with a URL that ends in `/download` (no .pdf), assert report
  is saved with filename containing `document.pdf_`.

### FIX 8 — tests/test_pipeline_llamaparse.py: new tests + cleanup

1. Remove duplicate `sys.path.insert()` at line 11
2. Use `TEST_LOCAL` constant or remove it — add `test_llamaparse_happy_path_local_file()`
3. Add `test_mode_dispatch_llamaparse()` — verify `--mode llamaparse` routes to pipeline_llamaparse.run
4. Add `test_llamaparse_missing_gcp_project()` — deletes `GOOGLE_CLOUD_PROJECT` env var, asserts SystemExit(1)

### FIX 9 — pyproject.toml: suppress known DeprecationWarning in pytest config

Add to `[tool.pytest.ini_options]` in pyproject.toml:
```toml
filterwarnings = [
    "ignore::DeprecationWarning:llama_cloud_services",
]
```

---

## Write the following files to the current working directory:

### `pipeline_gemini.py`
Keep all existing logic. Apply ONLY the null guard fix (FIX 1):
- Line `output_text = result.text` → `output_text = result.text or ""`
Everything else stays identical.

### `pipeline_llamaparse.py`
Keep all existing logic. Apply ONLY the null guard fix (FIX 2):
- Line `output_text = result.text` → `output_text = result.text or ""`
Everything else stays identical.

### `AGENTS.md`
Make targeted edits only — do NOT rewrite the file:
- Replace "Python 3.11+" with "Python 3.13+" (or ">=3.13")
- Replace "88 characters" / "ruff default" line-length reference with "100 characters"

### `README.md`
Make targeted edits only — do NOT rewrite the file:
- Replace "Python 3.11+" with "Python 3.13+" in Prerequisites
- Add one line below the existing Usage example:
  `The default mode is \`--mode gemini\`. Use \`--mode llamaparse\` for complex financial PDFs (see below).`

### `tests/test_pipeline_gemini.py`
Full rewrite to incorporate test gaps and cleanup:

```python
"""Tests for the Gemini-native pipeline."""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

import pipeline_gemini as mod


TEST_URL = "https://example.com/test.pdf"
TEST_URL_NO_EXT = "https://example.com/download"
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


def test_save_report_no_pdf_extension(mock_get, mock_client_cls, tmp_path):
    """URL with no .pdf extension should save report as document.pdf_<timestamp>.txt."""
    os.chdir(tmp_path)
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")
    mod.run(TEST_URL_NO_EXT, TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert "document.pdf" in reports[0].name


def test_null_result_text(mock_get, mock_client_cls, tmp_path):
    """result.text returning None should save empty string rather than crash."""
    os.chdir(tmp_path)
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")
    mock_client_cls.return_value.models.generate_content.return_value.text = None
    mod.run(TEST_URL, TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == ""
```

### `tests/test_pipeline_llamaparse.py`
Full rewrite to incorporate test gaps and cleanup:

```python
"""Tests for the LlamaParse pipeline (mocked externals)."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import pipeline_llamaparse as mod


TEST_URL = "https://example.com/statement.pdf"
TEST_URL_NO_EXT = "https://example.com/download"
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
    reports = list((tmp_path / "reports").glob("*_analysis.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == FAKE_SUMMARY


def test_llamaparse_happy_path_local_file(mock_llamaparse, mock_gemini, tmp_path):
    """Local file path (no download) should bypass _download_to_tmp."""
    os.chdir(tmp_path)
    # Create a real temp file to pass as local path
    local_pdf = tmp_path / "statement.pdf"
    local_pdf.write_bytes(FAKE_PDF_BYTES)
    with patch("pipeline_llamaparse.ResultType"):
        mod.run(str(local_pdf), TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*_analysis.txt"))
    assert len(reports) == 1


def test_llamaparse_missing_api_key(monkeypatch, mock_download, mock_gemini):
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_missing_gcp_project(monkeypatch, mock_download, mock_llamaparse):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT")
    with patch("pipeline_llamaparse.ResultType"):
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


def test_llamaparse_null_result_text(mock_download, mock_llamaparse, mock_gemini, tmp_path):
    """result.text returning None should save empty string rather than crash."""
    os.chdir(tmp_path)
    mock_gemini.return_value.models.generate_content.return_value.text = None
    with patch("pipeline_llamaparse.ResultType"):
        mod.run(TEST_URL, TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*_analysis.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == ""


def test_mode_dispatch_gemini():
    with patch("pipeline_gemini.run") as mock_run:
        with patch("sys.argv", ["analyze_pdf_gemini.py", "--mode", "gemini", TEST_URL, TEST_PROMPT]):
            import analyze_pdf_gemini
            import importlib
            importlib.reload(analyze_pdf_gemini)
            analyze_pdf_gemini.main()
    mock_run.assert_called_once_with(TEST_URL, TEST_PROMPT)


def test_mode_dispatch_llamaparse():
    with patch("pipeline_llamaparse.run") as mock_run:
        with patch("sys.argv", ["analyze_pdf_gemini.py", "--mode", "llamaparse", TEST_URL, TEST_PROMPT]):
            import analyze_pdf_gemini
            import importlib
            importlib.reload(analyze_pdf_gemini)
            analyze_pdf_gemini.main()
    mock_run.assert_called_once_with(TEST_URL, TEST_PROMPT)


def test_save_reports_no_pdf_extension(mock_download, mock_llamaparse, mock_gemini, tmp_path):
    """URL with no .pdf extension should save reports as document.pdf_<timestamp>_*."""
    os.chdir(tmp_path)
    with patch("pipeline_llamaparse.ResultType"):
        mod.run(TEST_URL_NO_EXT, TEST_PROMPT)
    reports = list((tmp_path / "reports").iterdir())
    assert len(reports) == 3  # parsed.md, tables.md, analysis.txt
    assert all("document.pdf" in r.name for r in reports)
```

### `pyproject.toml`
Add `filterwarnings` to suppress the known deprecation warning in test output.
Keep all other config identical. Add under `[tool.pytest.ini_options]` (create
this section if it does not exist, or add to it):

```toml
[tool.pytest.ini_options]
filterwarnings = [
    "ignore::DeprecationWarning:llama_cloud_services",
]
```

---

## After writing all files:

1. Run `uv run ruff check . && uv run ruff format --check .`
2. Run `uv run pytest tests/ -v`
3. All tests must pass, zero ruff violations, no DeprecationWarning in output

## Completion

After all files are written and all checks pass, reply exactly:
AUDIT-FIXES-BUILD-DONE
