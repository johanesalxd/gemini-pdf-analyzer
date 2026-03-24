"""Tests for the Gemini-native pipeline."""

from __future__ import annotations

import os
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
