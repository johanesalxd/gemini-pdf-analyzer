"""Tests for the LlamaParse v2 pipeline (mocked externals)."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import pipeline_llamaparse as mod

TEST_URL = "https://example.com/statement.pdf"
TEST_PROMPT = "Explain my portfolio"
FAKE_PDF_BYTES = b"%PDF-1.4 fake"
FAKE_PARSED_MD = "# Statement\n\nPortfolio value: $100,000"
FAKE_SUMMARY = "Your portfolio is 60% stocks and 40% bonds."


def _make_parse_result(
    pages: list[tuple[bool, str | None]] | None = None,
    status: str = "COMPLETED",
    error_message: str | None = None,
    markdown_full: str | None = None,
) -> MagicMock:
    result = MagicMock()
    result.job = MagicMock(status=status, error_message=error_message)
    if pages is None:
        pages = [(True, FAKE_PARSED_MD)]
    result.markdown = MagicMock(
        pages=[MagicMock(success=ok, markdown=md) for ok, md in pages]
    )
    result.markdown_full = markdown_full
    return result


@pytest.fixture(autouse=True)
def set_env(monkeypatch):
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "test-llama-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")


@pytest.fixture
def mock_llamacloud():
    with patch("pipeline_llamaparse.LlamaCloud") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.parsing.parse.return_value = _make_parse_result()
        yield mock_cls, mock_client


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


def test_llamaparse_happy_path_url(mock_download, mock_llamacloud, mock_gemini, tmp_path):
    os.chdir(tmp_path)
    mod.run(TEST_URL, TEST_PROMPT)
    mock_gemini.assert_called_once_with(api_key="test-api-key")
    reports = list((tmp_path / "reports").glob("*_analysis.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == FAKE_SUMMARY
    client_cls, mock_client = mock_llamacloud
    client_cls.assert_called_once_with(api_key="test-llama-key")
    parse_call = mock_client.parsing.parse.call_args
    assert isinstance(parse_call.kwargs["upload_file"], Path)
    assert parse_call.kwargs["tier"] == "agentic"
    assert parse_call.kwargs["version"] == "latest"
    assert parse_call.kwargs["expand"] == ["markdown"]
    summary_call = mock_gemini.return_value.models.generate_content.call_args
    assert summary_call.kwargs["model"] == "gemini-3.8-flash"


def test_llamaparse_happy_path_local_file(mock_llamacloud, mock_gemini, tmp_path):
    """Local file path (no download) should bypass _download_to_tmp."""
    os.chdir(tmp_path)
    local_pdf = tmp_path / "statement.pdf"
    local_pdf.write_bytes(FAKE_PDF_BYTES)
    mod.run(str(local_pdf), TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*_analysis.txt"))
    assert len(reports) == 1
    _, mock_client = mock_llamacloud
    assert mock_client.parsing.parse.call_args.kwargs["upload_file"] == local_pdf


def test_llamaparse_custom_tier(mock_llamacloud, mock_gemini, tmp_path, monkeypatch):
    os.chdir(tmp_path)
    monkeypatch.setenv("LLAMAPARSE_TIER", "fast")
    local_pdf = tmp_path / "statement.pdf"
    local_pdf.write_bytes(FAKE_PDF_BYTES)
    mod.run(str(local_pdf), TEST_PROMPT)
    _, mock_client = mock_llamacloud
    assert mock_client.parsing.parse.call_args.kwargs["tier"] == "fast"


def test_llamaparse_model_env_ignored_warning(
    mock_llamacloud, mock_gemini, tmp_path, monkeypatch, capsys
):
    os.chdir(tmp_path)
    monkeypatch.setenv("LLAMAPARSE_MODEL", "gemini-3.8-flash")
    local_pdf = tmp_path / "statement.pdf"
    local_pdf.write_bytes(FAKE_PDF_BYTES)
    mod.run(str(local_pdf), TEST_PROMPT)
    captured = capsys.readouterr()
    assert "LLAMAPARSE_MODEL is ignored in LlamaParse v2" in captured.out
    assert len(list((tmp_path / "reports").glob("*_analysis.txt"))) == 1


def test_llamaparse_failed_job_status(mock_download, mock_llamacloud, mock_gemini):
    _, mock_client = mock_llamacloud
    mock_client.parsing.parse.return_value = _make_parse_result(
        status="FAILED", error_message="corrupt PDF"
    )
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_skips_failed_pages(mock_llamacloud, mock_gemini, tmp_path):
    os.chdir(tmp_path)
    local_pdf = tmp_path / "statement.pdf"
    local_pdf.write_bytes(FAKE_PDF_BYTES)
    _, mock_client = mock_llamacloud
    mock_client.parsing.parse.return_value = _make_parse_result(
        pages=[(False, "bad page"), (True, "# Page 2\n\nGood content")]
    )
    mod.run(str(local_pdf), TEST_PROMPT)
    parsed_reports = list((tmp_path / "reports").glob("*_parsed.md"))
    assert len(parsed_reports) == 1
    assert parsed_reports[0].read_text(encoding="utf-8") == "# Page 2\n\nGood content"


def test_llamaparse_missing_api_key(monkeypatch, mock_download, mock_gemini):
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_missing_google_api_key(monkeypatch, mock_download, mock_llamacloud):
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_parse_failure(mock_download, mock_llamacloud, mock_gemini):
    _, mock_client = mock_llamacloud
    mock_client.parsing.parse.side_effect = Exception("parse error")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_llamaparse_gemini_failure(mock_download, mock_llamacloud, mock_gemini):
    mock_gemini.return_value.models.generate_content.side_effect = Exception("API down")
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
