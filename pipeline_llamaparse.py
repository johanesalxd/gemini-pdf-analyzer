"""LlamaParse + Gemini pipeline for structured extraction of complex PDFs."""

from __future__ import annotations

import asyncio
import datetime
import os
import re
import sys
import tempfile
from pathlib import Path

import google.genai as genai
import requests
from jinja2 import Template
from llama_cloud_services import LlamaParse
from llama_cloud_services.parse.base import ResultType

_DEFAULT_TEMPLATE = """\
# Document Text

{{ extracted_text }}

# Tables

{{ extracted_tables }}

## Task

{{ user_prompt }}
"""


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
    """Analyze a PDF using LlamaParse for structured extraction + Gemini for summarization.

    Args:
        pdf_source: HTTP/HTTPS URL or local file path of the PDF.
        prompt: Natural language analysis instruction.

    Raises:
        SystemExit: On any error.
    """
    try:
        asyncio.run(_run_async(pdf_source, prompt))
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"An error occurred: {e}")
        raise SystemExit(1) from e


async def _run_async(pdf_source: str, prompt: str) -> None:
    """Async entry point for the LlamaParse pipeline."""
    # Resolve to a local file path (download if URL)
    if pdf_source.startswith("http://") or pdf_source.startswith("https://"):
        local_path = await _download_to_tmp(pdf_source)
        cleanup = True
    else:
        local_path = pdf_source
        cleanup = False

    try:
        await _run_pipeline(local_path, prompt, pdf_source)
    finally:
        if cleanup:
            try:
                Path(local_path).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass


async def _download_to_tmp(url: str) -> str:
    """Download a PDF from url to a temp file and return the local path."""
    print(f"Downloading {url}...")
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}")
        raise SystemExit(1) from e

    suffix = ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(response.content)
        print(f"Downloaded {len(response.content):,} bytes to {tmp.name}")
        return tmp.name


async def _run_pipeline(local_path: str, user_prompt: str, original_source: str) -> None:
    """Run the full LlamaParse -> extract -> summarize pipeline."""
    llama_api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if not llama_api_key:
        print("Missing required environment variable: LLAMA_CLOUD_API_KEY")
        raise SystemExit(1)

    llamaparse_model = os.getenv("LLAMAPARSE_MODEL", "gemini-3.1-pro")
    summary_model = os.getenv("SUMMARY_MODEL", "gemini-3-flash-preview")

    print(f"Parsing PDF with LlamaParse (model: {llamaparse_model})...")
    parser = LlamaParse(
        api_key=llama_api_key,
        parse_mode="parse_page_with_agent",
        model=llamaparse_model,
        result_type=ResultType.MD,
    )

    try:
        parsing_result = await parser.aparse(file_path=local_path)
    except Exception as e:  # noqa: BLE001
        print(f"LlamaParse parsing failed: {e}")
        raise SystemExit(1) from e

    print("Extracting text and tables in parallel...")
    text_task = asyncio.create_task(_extract_text(parsing_result))
    tables_task = asyncio.create_task(_extract_tables(parsing_result, parser))
    extracted_text, extracted_tables = await asyncio.gather(text_task, tables_task)

    print(f"Summarizing with Gemini ({summary_model})...")
    template_str = os.getenv("LLAMAPARSE_PROMPT_TEMPLATE", _DEFAULT_TEMPLATE)
    template = Template(template_str)
    final_prompt = template.render(
        extracted_text=extracted_text,
        extracted_tables=extracted_tables,
        user_prompt=user_prompt,
    )

    client = genai.Client(api_key=get_api_key())

    try:
        result = client.models.generate_content(
            model=summary_model,
            contents=[final_prompt],
        )
        output_text = result.text or ""
    except Exception as e:  # noqa: BLE001
        print(f"Gemini summarization failed: {e}")
        raise SystemExit(1) from e

    print("\n--- Analysis Result ---\n")
    print(output_text)
    print("\n-----------------------\n")

    _save_reports(original_source, extracted_text, extracted_tables, output_text)


async def _extract_text(parsing_result) -> str:  # type: ignore[type-arg]
    """Extract full Markdown text from a LlamaParse result."""
    try:
        pages = await parsing_result.aget_markdown()
        if isinstance(pages, list):
            return "\n\n".join(str(p) for p in pages)
        return str(pages)
    except Exception as e:  # noqa: BLE001
        print(f"Warning: text extraction failed ({e}), using empty string")
        return ""


async def _extract_tables(parsing_result, parser) -> str:  # type: ignore[type-arg]
    """Extract tables from a LlamaParse result and return as Markdown."""
    import io

    import pandas as pd

    try:
        table_data = await parsing_result.aget_json()
        if not table_data:
            return "(no tables found)"

        tables_md_parts: list[str] = []
        for i, item in enumerate(table_data):
            csv_content = item.get("csv", "")
            if not csv_content:
                continue
            try:
                df = pd.read_csv(io.StringIO(csv_content))
                tables_md_parts.append(f"### Table {i + 1}\n\n{df.to_markdown(index=False)}")
            except Exception:  # noqa: BLE001
                tables_md_parts.append(f"### Table {i + 1}\n\n```\n{csv_content}\n```")

        return "\n\n".join(tables_md_parts) if tables_md_parts else "(no tables found)"
    except Exception as e:  # noqa: BLE001
        print(f"Warning: table extraction failed ({e}), using empty string")
        return "(table extraction failed)"


def _save_reports(
    source: str,
    extracted_text: str,
    extracted_tables: str,
    analysis: str,
) -> None:
    """Save LlamaParse pipeline outputs to ./reports/.

    Args:
        source: Original PDF URL or path (used to derive filename prefix).
        extracted_text: Parsed Markdown text from LlamaParse.
        extracted_tables: Extracted tables as Markdown.
        analysis: Final LLM analysis/summary text.
    """
    os.makedirs("./reports", exist_ok=True)
    filename = source.split("/")[-1].split("?")[0]
    if not filename.endswith(".pdf"):
        filename = "document.pdf"
    safe_filename = re.sub(r"[^A-Za-z0-9_\-.]", "_", filename)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"./reports/{safe_filename}_{timestamp}"

    parsed_path = f"{prefix}_parsed.md"
    tables_path = f"{prefix}_tables.md"
    analysis_path = f"{prefix}_analysis.txt"

    with open(parsed_path, "w", encoding="utf-8") as f:
        f.write(extracted_text)
    with open(tables_path, "w", encoding="utf-8") as f:
        f.write(extracted_tables)
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write(analysis)

    print("Reports saved:")
    print(f"  Parsed text : {parsed_path}")
    print(f"  Tables      : {tables_path}")
    print(f"  Analysis    : {analysis_path}")
