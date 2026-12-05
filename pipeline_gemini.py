"""Gemini-native PDF analysis pipeline using API key auth."""

from __future__ import annotations

import datetime
import io
import os
import re
import sys
from pathlib import Path

import google.genai as genai
import requests
from google.genai import types

INLINE_PDF_MAX_BYTES = 20 * 1024 * 1024


def get_api_key() -> str:
    """Read GOOGLE_API_KEY from env, exit with error if missing.

    Returns:
        The API key string.

    Raises:
        SystemExit: If GOOGLE_API_KEY is not set.
    """
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        print("ERROR: GOOGLE_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)
    return key


def run(pdf_source: str, prompt: str) -> None:
    """Analyze a PDF from an HTTP(S) URL or local file path with Gemini.

    Args:
        pdf_source: HTTP/HTTPS URL or local file path of the PDF to analyze.
        prompt: Natural language analysis instruction.

    Raises:
        SystemExit: On any error (download/read failure, API error, missing env var).
    """
    try:
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

        client = genai.Client(api_key=get_api_key())
        pdf_bytes = _load_pdf_bytes(pdf_source)
        print(f"Loaded {len(pdf_bytes):,} bytes. Sending to {gemini_model}...")

        if len(pdf_bytes) <= INLINE_PDF_MAX_BYTES:
            result = client.models.generate_content(
                model=gemini_model,
                contents=[
                    types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                    prompt,
                ],
            )
        else:
            print(
                f"PDF exceeds {INLINE_PDF_MAX_BYTES // (1024 * 1024)} MB inline limit; "
                "uploading via Gemini Files API..."
            )
            uploaded_file = client.files.upload(
                file=io.BytesIO(pdf_bytes),
                config=types.UploadFileConfig(mime_type="application/pdf"),
            )
            try:
                result = client.models.generate_content(
                    model=gemini_model,
                    contents=[uploaded_file, prompt],
                )
            finally:
                try:
                    client.files.delete(name=uploaded_file.name)
                except Exception as cleanup_err:  # noqa: BLE001
                    print(f"Warning: failed to delete uploaded file: {cleanup_err}")

        output_text = result.text or ""

        print("\n--- Analysis Result ---\n")
        print(output_text)
        print("\n-----------------------\n")

        _save_report(pdf_source, output_text)

    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}")
        raise SystemExit(1) from e
    except OSError as e:
        print(f"Error reading local PDF: {e}")
        raise SystemExit(1) from e
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"An error occurred: {e}")
        raise SystemExit(1) from e


def _load_pdf_bytes(pdf_source: str) -> bytes:
    """Load PDF bytes from an HTTP(S) URL or local file path."""
    if pdf_source.startswith("http://") or pdf_source.startswith("https://"):
        print(f"Downloading {pdf_source}...")
        response = requests.get(pdf_source, timeout=60)
        response.raise_for_status()
        return response.content

    local_path = Path(pdf_source).expanduser()
    print(f"Reading local PDF {local_path}...")
    return local_path.read_bytes()


def _save_report(pdf_url: str, text: str) -> str:
    """Save analysis text to ./reports/ and return the file path.

    Args:
        pdf_url: Original PDF URL or path (used to derive the filename).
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
