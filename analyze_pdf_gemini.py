"""CLI entry point for gemini-pdf-analyzer.

Usage:
    uv run analyze_pdf_gemini.py <pdf_url> "<prompt>"
    uv run analyze_pdf_gemini.py --mode gemini <pdf_url> "<prompt>"
    uv run analyze_pdf_gemini.py --mode llamaparse <pdf_path_or_url> "<prompt>"
    uv run analyze_pdf_gemini.py rag store create <alias>
    uv run analyze_pdf_gemini.py rag store list
    uv run analyze_pdf_gemini.py rag store get <alias>
    uv run analyze_pdf_gemini.py rag store delete <alias> --force
    uv run analyze_pdf_gemini.py rag index <alias> <file_or_url>
    uv run analyze_pdf_gemini.py rag doc list <alias>
    uv run analyze_pdf_gemini.py rag doc get <alias> <doc_name>
    uv run analyze_pdf_gemini.py rag doc delete <alias> <doc_name>
    uv run analyze_pdf_gemini.py rag query <alias> "<question>"
"""

import argparse
import os
import sys


def _build_rag_parser() -> argparse.ArgumentParser:
    """Build the standalone 'rag' argument parser."""
    parser = argparse.ArgumentParser(
        prog="analyze-pdf rag",
        description="Gemini File Search RAG commands.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="rag_command", metavar="COMMAND")
    sub.required = True

    # -- store --
    store_parser = sub.add_parser("store", help="Store lifecycle commands")
    store_sub = store_parser.add_subparsers(dest="store_command", metavar="SUBCOMMAND")
    store_sub.required = True

    p = store_sub.add_parser("create", help="Create a new File Search store")
    p.add_argument("alias", help="Friendly alias for the store")
    p.add_argument("--display-name", metavar="NAME", help="Human-readable display name")
    _emb_default = os.getenv("RAG_EMBEDDING_MODEL", "models/gemini-embedding-2")
    p.add_argument(
        "--embedding-model",
        default=_emb_default,
        metavar="MODEL",
        help=(
            "Embedding model — cannot be changed after creation. "
            "Env: RAG_EMBEDDING_MODEL. Default: models/gemini-embedding-2"
        ),
    )

    store_sub.add_parser("list", help="List all File Search stores")

    p = store_sub.add_parser("get", help="Get details for a store")
    p.add_argument("alias", help="Friendly alias or resource name")

    p = store_sub.add_parser("delete", help="Delete a store")
    p.add_argument("alias", help="Friendly alias or resource name")
    p.add_argument("--force", action="store_true", help="Required to confirm deletion")

    # -- index --
    p = sub.add_parser("index", help="Upload and index a file into a store")
    p.add_argument("alias", help="Friendly alias or resource name")
    p.add_argument("file_or_url", help="Local file path or HTTP(S) URL")
    p.add_argument("--display-name", metavar="NAME", help="Document display name")
    p.add_argument(
        "--meta",
        dest="meta",
        action="append",
        metavar="KEY=VALUE",
        default=[],
        help="Custom metadata (repeatable, e.g. --meta year=2024 --meta tag=finance)",
    )
    p.add_argument("--max-tokens", type=int, metavar="N", help="Max tokens per chunk")
    p.add_argument("--overlap-tokens", type=int, metavar="N", help="Max overlap tokens per chunk")

    # -- doc --
    doc_parser = sub.add_parser("doc", help="Document management commands")
    doc_sub = doc_parser.add_subparsers(dest="doc_command", metavar="SUBCOMMAND")
    doc_sub.required = True

    p = doc_sub.add_parser("list", help="List documents in a store")
    p.add_argument("alias", help="Friendly alias or resource name")

    p = doc_sub.add_parser("get", help="Get details for a document")
    p.add_argument("alias", help="Friendly alias or resource name (for context)")
    p.add_argument("doc_name", help="Full document resource name")

    p = doc_sub.add_parser("delete", help="Delete a document from a store")
    p.add_argument("alias", help="Friendly alias or resource name (for context)")
    p.add_argument("doc_name", help="Full document resource name")

    # -- query --
    p = sub.add_parser("query", help="Query a store with a grounded question")
    p.add_argument("alias", help="Friendly alias or resource name")
    p.add_argument("question", help="Natural language question")
    p.add_argument(
        "--filter",
        dest="metadata_filter",
        metavar="EXPR",
        help="AIP-160 metadata filter expression",
    )
    p.add_argument("--model", metavar="MODEL", help="Generation model override")
    p.add_argument(
        "--save",
        action="store_true",
        help="Save answer and grounding JSON to reports/",
    )

    return parser


def _build_analyze_parser() -> argparse.ArgumentParser:
    """Build the legacy single-PDF analysis parser."""
    parser = argparse.ArgumentParser(
        prog="analyze-pdf",
        description="Analyze a PDF using Gemini (optionally via LlamaParse).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Gemini-native (default)
  analyze-pdf https://example.com/report.pdf "Summarize key findings"

  # LlamaParse mode (complex financial PDFs)
  analyze-pdf --mode llamaparse statement.pdf "Explain my portfolio"

  # RAG commands (File Search store management)
  analyze-pdf rag --help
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
    return parser


def _dispatch_rag(args: argparse.Namespace) -> None:
    """Dispatch parsed rag sub-commands to pipeline_rag handlers.

    Args:
        args: Parsed namespace from the rag parser.
    """
    import pipeline_rag as rag

    if args.rag_command == "store":
        if args.store_command == "create":
            rag.store_create(
                args.alias,
                display_name=args.display_name,
                embedding_model=args.embedding_model,
            )
        elif args.store_command == "list":
            rag.store_list()
        elif args.store_command == "get":
            rag.store_get(args.alias)
        elif args.store_command == "delete":
            rag.store_delete(args.alias, force=args.force)

    elif args.rag_command == "index":
        rag.index_document(
            args.alias,
            args.file_or_url,
            display_name=args.display_name,
            meta_pairs=args.meta,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
        )

    elif args.rag_command == "doc":
        if args.doc_command == "list":
            rag.doc_list(args.alias)
        elif args.doc_command == "get":
            rag.doc_get(args.alias, args.doc_name)
        elif args.doc_command == "delete":
            rag.doc_delete(args.alias, args.doc_name)

    elif args.rag_command == "query":
        rag.query_store(
            args.alias,
            args.question,
            metadata_filter=args.metadata_filter,
            model=args.model,
            save=args.save,
        )


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate pipeline.

    Routing logic:
    - If the first non-flag argument is 'rag', hand off to the RAG parser.
    - Otherwise, use the legacy single-PDF analysis parser.
    """
    argv = sys.argv[1:]

    # Check for 'rag' command by looking at the first positional token.
    # Skip leading option flags (e.g. --help at top level).
    first_positional = next(
        (a for a in argv if not a.startswith("-")),
        None,
    )

    if first_positional == "rag":
        # Drop only the first occurrence of 'rag'.
        try:
            idx = argv.index("rag")
            rag_argv = argv[idx + 1 :]
        except ValueError:
            rag_argv = []

        rag_parser = _build_rag_parser()
        args = rag_parser.parse_args(rag_argv)
        _dispatch_rag(args)
        return

    # Legacy single-PDF analysis mode.
    analyze_parser = _build_analyze_parser()
    args = analyze_parser.parse_args(argv)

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
