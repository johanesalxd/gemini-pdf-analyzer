"""Tests for the LlamaParse pipeline (mocked externals)."""

from __future__ import annotations

import os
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
        with patch(
            "sys.argv", ["analyze_pdf_gemini.py", "--mode", "gemini", TEST_URL, TEST_PROMPT]
        ):
            import importlib

            import analyze_pdf_gemini

            importlib.reload(analyze_pdf_gemini)
            analyze_pdf_gemini.main()
    mock_run.assert_called_once_with(TEST_URL, TEST_PROMPT)


def test_mode_dispatch_llamaparse():
    with patch("pipeline_llamaparse.run") as mock_run:
        with patch(
            "sys.argv", ["analyze_pdf_gemini.py", "--mode", "llamaparse", TEST_URL, TEST_PROMPT]
        ):
            import importlib

            import analyze_pdf_gemini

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
