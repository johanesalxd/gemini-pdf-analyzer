import sys
import os
import pytest
from unittest.mock import patch, MagicMock


def run_main(args):
    """Helper to call main() with patched sys.argv."""
    import importlib
    sys.argv = ["analyze_pdf_gemini.py"] + args
    import analyze_pdf_gemini
    importlib.reload(analyze_pdf_gemini)
    return analyze_pdf_gemini


def make_mock_file(state_name="ACTIVE"):
    f = MagicMock()
    f.name = "files/test-file-id"
    f.uri = "gs://fake-bucket/test.pdf"
    f.state = MagicMock()
    f.state.name = state_name
    return f


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_happy_path(mock_get, mock_client_cls, tmp_path):
    """Happy path: download + upload + analyze → report saved."""
    # Mock HTTP download
    mock_resp = MagicMock()
    mock_resp.iter_content.return_value = [b"fake-pdf-content"]
    mock_resp.raise_for_status.return_value = None
    mock_get.return_value = mock_resp

    # Mock Vertex client
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    mock_file = make_mock_file("ACTIVE")
    mock_client.files.upload.return_value = mock_file
    mock_client.files.get.return_value = mock_file

    mock_result = MagicMock()
    mock_result.text = "This is the analysis result."
    mock_client.models.generate_content.return_value = mock_result

    os.chdir(tmp_path)
    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/test.pdf", "Summarize this"]

    import analyze_pdf_gemini
    import importlib
    importlib.reload(analyze_pdf_gemini)
    analyze_pdf_gemini.main()

    reports = list((tmp_path / "reports").glob("*.txt"))
    assert len(reports) == 1
    assert reports[0].read_text() == "This is the analysis result."


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_download_failure(mock_get, mock_client_cls):
    """Download failure → exits with code 1."""
    mock_get.side_effect = ConnectionError("Network error")
    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/bad.pdf", "Summarize"]

    import analyze_pdf_gemini
    import importlib
    importlib.reload(analyze_pdf_gemini)
    with pytest.raises(SystemExit) as exc:
        analyze_pdf_gemini.main()
    assert exc.value.code == 1


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_upload_failure(mock_get, mock_client_cls):
    """File upload failure → exits with code 1."""
    mock_resp = MagicMock()
    mock_resp.iter_content.return_value = [b"pdf"]
    mock_resp.raise_for_status.return_value = None
    mock_get.return_value = mock_resp

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.files.upload.side_effect = Exception("Upload failed")

    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/test.pdf", "Summarize"]

    import analyze_pdf_gemini
    import importlib
    importlib.reload(analyze_pdf_gemini)
    with pytest.raises(SystemExit) as exc:
        analyze_pdf_gemini.main()
    assert exc.value.code == 1


@patch("analyze_pdf_gemini.genai.Client")
@patch("analyze_pdf_gemini.requests.get")
def test_file_processing_failed(mock_get, mock_client_cls):
    """File state == FAILED → exits with code 1."""
    mock_resp = MagicMock()
    mock_resp.iter_content.return_value = [b"pdf"]
    mock_resp.raise_for_status.return_value = None
    mock_get.return_value = mock_resp

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.files.upload.return_value = make_mock_file("FAILED")

    sys.argv = ["analyze_pdf_gemini.py", "https://example.com/test.pdf", "Summarize"]

    import analyze_pdf_gemini
    import importlib
    importlib.reload(analyze_pdf_gemini)
    with pytest.raises(SystemExit) as exc:
        analyze_pdf_gemini.main()
    assert exc.value.code == 1


def test_missing_args():
    """No args → prints usage and exits with code 1."""
    sys.argv = ["analyze_pdf_gemini.py"]

    import analyze_pdf_gemini
    import importlib
    importlib.reload(analyze_pdf_gemini)
    with pytest.raises(SystemExit) as exc:
        analyze_pdf_gemini.main()
    assert exc.value.code == 1
