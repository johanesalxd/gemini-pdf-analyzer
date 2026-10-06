"""Tests for the Gemini-native pipeline."""

import os
from unittest.mock import MagicMock, patch

import pytest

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


def test_happy_path(mock_get, mock_client_cls, tmp_path, monkeypatch):
    os.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")
    mod.run(TEST_URL, TEST_PROMPT)
    mock_client_cls.assert_called_once_with(api_key="test-api-key")
    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == FAKE_RESULT_TEXT
    call = mock_client_cls.return_value.models.generate_content.call_args
    assert call.kwargs["model"] == "gemini-3.8-flash"


def test_download_failure(mock_get, mock_client_cls, monkeypatch):
    import requests as req

    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")
    mock_get.side_effect = req.exceptions.ConnectionError("no network")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_api_failure(mock_get, mock_client_cls, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")
    mock_client_cls.return_value.models.generate_content.side_effect = Exception("API down")
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_missing_env_var(mock_get, mock_client_cls, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc_info:
        mod.run(TEST_URL, TEST_PROMPT)
    assert exc_info.value.code == 1


def test_null_result_text(mock_get, mock_client_cls, tmp_path, monkeypatch):
    """result.text returning None should save empty string rather than crash."""
    os.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")
    mock_client_cls.return_value.models.generate_content.return_value.text = None
    mod.run(TEST_URL, TEST_PROMPT)
    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text(encoding="utf-8") == ""
