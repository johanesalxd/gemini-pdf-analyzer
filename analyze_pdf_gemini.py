"""CLI entry point for gemini-pdf-analyzer.

Usage:
    uv run analyze_pdf_gemini.py <pdf_url> "<prompt>"
    uv run analyze_pdf_gemini.py --mode gemini <pdf_url> "<prompt>"
    uv run analyze_pdf_gemini.py --mode llamaparse <pdf_path_or_url> "<prompt>"
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate pipeline."""
    parser = argparse.ArgumentParser(
        description="Analyze a PDF using Gemini (optionally via LlamaParse).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Gemini-native (default)
  uv run analyze_pdf_gemini.py https://example.com/report.pdf "Summarize key findings"

  # LlamaParse mode (complex financial PDFs)
  uv run analyze_pdf_gemini.py --mode llamaparse statement.pdf "Explain my portfolio"
""",
    )
    parser.add_argument(
        "--mode",
        choices=["gemini", "llamaparse"],
        default="gemini",
        help="Pipeline to use (default: gemini)",
    )
    parser.add_argument("pdf_source", help="PDF URL or local file path")
    parser.add_argument("prompt", help="Natural language analysis instruction")

    # Support legacy positional-only usage (no --mode flag)
    # If first arg is not a flag, treat as positional (backward compat)
    args = parser.parse_args()

    if args.mode == "llamaparse":
        try:
            import pipeline_llamaparse
        except ImportError:
            print("LlamaParse dependencies not installed. Run:\n  uv sync --extra llamaparse")
            sys.exit(1)
        pipeline_llamaparse.run(args.pdf_source, args.prompt)
    else:
        import pipeline_gemini

        pipeline_gemini.run(args.pdf_source, args.prompt)


if __name__ == "__main__":
    main()
