"""Gemini-native PDF analysis pipeline using Vertex AI inline bytes."""

from __future__ import annotations

import datetime
import os
import re

import google.genai as genai
import requests
from google.genai import types


def run(pdf_url: str, prompt: str) -> None:
    """Download a PDF from pdf_url and analyze it with Gemini.

    Args:
        pdf_url: HTTP/HTTPS URL of the PDF to analyze.
        prompt: Natural language analysis instruction.

    Raises:
        SystemExit: On any error (download failure, API error, missing env var).
    """
    try:
        google_cloud_project = os.environ["GOOGLE_CLOUD_PROJECT"]
        google_cloud_location = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
        gemini_model = os.getenv("GEMINI_MODEL", "publishers/google/models/gemini-3.1-pro-preview")

        client = genai.Client(
            vertexai=True,
            project=google_cloud_project,
            location=google_cloud_location,
        )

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
        output_text = result.text or ""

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
