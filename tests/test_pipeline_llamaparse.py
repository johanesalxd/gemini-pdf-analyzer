"""Tests for the LlamaParse pipeline (mocked externals)."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import pipeline_llamaparse as mod

TEST_URL = "https://example.com/statement.pdf"
TEST_LOCAL = "/tmp/test_statement.pdf"
TEST_PROMPT = "Explain my portfolio"
FAKE_PDF_BYTES = b"%PDF-1.4 fake"
FAKE_PARSED_MD = "# Statement\n\nPortfolio value: $100,000"
FAKE_SUMMARY = "Your portfolio is 60% stocks and 40% bonds."


@pytest.fixture(autouse=True)
def set_env(monkeypatch):
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "test-llama-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")


@pytest.fixture
def mock_llamaparse():
    with patch("pipeline_llamaparse.LlamaParse") as mock_cls:
        mock_parser = MagicMock()
        mock_cls.return_value = mock_parser
        mock_result = MagicMock()
        mock_result.aget_markdown = AsyncMock(return_value=[FAKE_PARSED_MD])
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
    mock_gemini.assert_called_once_with(api_key="test-api-key")
    reports = list((tmp_path / "reports").glob("*_analysis.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == FAKE_SUMMARY
    parser_cls, _ = mock_llamaparse
    assert parser_cls.call_args.kwargs["model"] == "gemini-3.8-flash"
    summary_call = mock_gemini.return_value.models.generate_content.call_args
    assert summary_call.kwargs["model"] == "gemini-3.8-flash"


def test_llamaparse_happy_path_local_file(mock_llamaparse, mock_gemini, tmp_path):
    """Local file path (no download) should bypass _download_to_tmp."""
    os.chdir(tmp_path)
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


def test_llamaparse_missing_google_api_key(monkeypatch, mock_download, mock_llamaparse):
    monkeypatch.delenv("GOOGLE_API_KEY")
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


def test_llamaparse_gemini_failure(mock_download, mock_llamaparse, mock_gemini):
    mock_gemini.return_value.models.generate_content.side_effect = Exception("API down")
    with patch("pipeline_llamaparse.ResultType"):
        with pytest.raises(SystemExit) as exc_info:
            mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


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
