import sys
import os
import pytest
from unittest.mock import patch, MagicMock


def reload_main():
    import importlib
    import analyze_pdf_gemini

    importlib.reload(analyze_pdf_gemini)
    return analyze_pdf_gemini


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_happy_path(mock_get, mock_client_cls, tmp_path):
    """Happy path: download + analyze → report saved."""
    mock_resp = MagicMock()
    mock_resp.content = b"fake-pdf-bytes"
    mock_resp.raise_for_status.return_value = None
    mock_get.return_value = mock_resp

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_result = MagicMock()
    mock_result.text = "This is the analysis result."
    mock_client.models.generate_content.return_value = mock_result

    os.chdir(tmp_path)
    sys.argv = [
        "analyze_pdf_gemini.py",
        "https://example.com/test.pdf",
        "Summarize this",
    ]

    mod = reload_main()
    mod.main()

    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text() == "This is the analysis result."


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_download_failure(mock_get, mock_client_cls):
    """Download failure → exits with code 1."""
    mock_get.side_effect = ConnectionError("Network error")
    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/bad.pdf", "Summarize"]

    mod = reload_main()
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_api_failure(mock_get, mock_client_cls):
    """Gemini API failure → exits with code 1."""
    mock_resp = MagicMock()
    mock_resp.content = b"fake-pdf-bytes"
    mock_resp.raise_for_status.return_value = None
    mock_get.return_value = mock_resp

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.models.generate_content.side_effect = Exception("API error")

    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/test.pdf", "Summarize"]

    mod = reload_main()
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_http_error(mock_get, mock_client_cls):
    """HTTP error on download → exits with code 1."""
    import requests

    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError("404")
    mock_get.return_value = mock_resp

    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/missing.pdf", "Summarize"]

    mod = reload_main()
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1


def test_missing_args():
    """No args → prints usage and exits with code 1."""
    sys.argv = ["analyze_pdf_gemini.py"]

    mod = reload_main()
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1
