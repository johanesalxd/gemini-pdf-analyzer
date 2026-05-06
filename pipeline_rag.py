"""Gemini File Search RAG pipeline.

Provides store lifecycle management, document indexing, and grounded querying
using the Gemini File Search API. Intended for use via the `analyze-pdf rag`
CLI command group.

Store aliases are tracked in a local registry file (.rag_registry.json)
which maps friendly names to remote resource names. The remote store is
always authoritative; the registry is a convenience cache only.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import google.genai as genai
import requests
from google.genai import types

logger = logging.getLogger(__name__)

# Default embedding model for new stores (multimodal).
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-2"

# Default generation model for queries.
DEFAULT_QUERY_MODEL = "gemini-3-flash-preview"

# Local registry file path (relative to cwd).
REGISTRY_PATH = Path(".rag_registry.json")

# Operation polling defaults.
_POLL_INTERVAL_SECONDS = 5
_POLL_MAX_ATTEMPTS = 60


# ---------------------------------------------------------------------------
# API key helper (mirrors pipeline_gemini.py)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Local registry helpers
# ---------------------------------------------------------------------------


def load_registry() -> dict[str, Any]:
    """Load the local alias registry from disk.

    Returns:
        Parsed registry dict, or empty dict if file does not exist.
    """
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not read registry: %s", e)
    return {}


def save_registry(registry: dict[str, Any]) -> None:
    """Persist the alias registry to disk.

    Args:
        registry: Registry dict to write.
    """
    try:
        REGISTRY_PATH.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as e:
        logger.warning("Could not write registry: %s", e)


def resolve_alias(alias: str) -> str | None:
    """Resolve a friendly alias to the remote store name.

    Args:
        alias: Friendly alias string.

    Returns:
        Remote store resource name, or None if not found.
    """
    registry = load_registry()
    entry = registry.get(alias)
    if entry and isinstance(entry, dict):
        return entry.get("store_name")
    return None


def register_store(alias: str, store_name: str, display_name: str | None = None) -> None:
    """Add or update a store alias in the registry.

    Args:
        alias: Friendly alias string.
        store_name: Remote resource name (e.g. ``fileSearchStores/abc123``).
        display_name: Optional human-readable display name.
    """
    registry = load_registry()
    existing_docs = []
    existing = registry.get(alias)
    if isinstance(existing, dict):
        existing_docs = existing.get("documents", []) or []
    registry[alias] = {
        "store_name": store_name,
        "display_name": display_name or alias,
        "created_at": datetime.datetime.now().isoformat(),
        "documents": existing_docs,
    }
    save_registry(registry)


def register_document(
    alias: str,
    doc_name: str,
    *,
    source: str,
    display_name: str,
    metadata: list[types.CustomMetadata] | None = None,
) -> None:
    """Record document convenience metadata under a store alias.

    Args:
        alias: Friendly store alias.
        doc_name: Remote document resource name.
        source: Original local path or URL.
        display_name: Human-readable document display name.
        metadata: Optional custom metadata used during upload.
    """
    registry = load_registry()
    entry = registry.get(alias)
    if not isinstance(entry, dict):
        return

    docs = entry.setdefault("documents", [])
    docs[:] = [d for d in docs if d.get("doc_name") != doc_name]
    docs.append(
        {
            "doc_name": doc_name,
            "source": source,
            "display_name": display_name,
            "indexed_at": datetime.datetime.now().isoformat(),
            "metadata": _metadata_to_plain(metadata or []),
        }
    )
    save_registry(registry)


def unregister_document(alias: str, doc_name: str) -> None:
    """Remove a document entry from the local registry if present."""
    registry = load_registry()
    entry = registry.get(alias)
    if not isinstance(entry, dict):
        return
    docs = entry.get("documents", []) or []
    entry["documents"] = [d for d in docs if d.get("doc_name") != doc_name]
    save_registry(registry)


def _metadata_to_plain(metadata: list[types.CustomMetadata]) -> dict[str, Any]:
    """Convert SDK metadata objects into JSON-friendly key/value pairs."""
    plain: dict[str, Any] = {}
    for item in metadata:
        key = getattr(item, "key", "")
        if not key:
            continue
        plain[key] = (
            getattr(item, "numeric_value", None)
            if getattr(item, "numeric_value", None) is not None
            else getattr(item, "string_value", None)
        )
    return plain


def unregister_store(alias: str) -> None:
    """Remove a store alias from the registry.

    Args:
        alias: Friendly alias string to remove.
    """
    registry = load_registry()
    registry.pop(alias, None)
    save_registry(registry)


# ---------------------------------------------------------------------------
# Operation polling
# ---------------------------------------------------------------------------


def poll_operation(
    client: genai.Client,
    operation: Any,
    *,
    interval: float = _POLL_INTERVAL_SECONDS,
    max_attempts: int = _POLL_MAX_ATTEMPTS,
) -> Any:
    """Poll a long-running operation until done or timeout.

    Args:
        client: Authenticated Gemini client.
        operation: The operation object returned by the API.
        interval: Seconds between polls.
        max_attempts: Maximum number of poll attempts before giving up.

    Returns:
        The final operation object (done=True).

    Raises:
        TimeoutError: If the operation does not complete within max_attempts.
        RuntimeError: If the operation completes with an error.
    """
    for attempt in range(max_attempts):
        if getattr(operation, "done", None):
            break
        if attempt > 0:
            time.sleep(interval)
        try:
            operation = client.operations.get(operation)
        except Exception as e:  # noqa: BLE001
            logger.warning("Poll attempt %s failed: %s", attempt + 1, e)

    if not getattr(operation, "done", False):
        raise TimeoutError(
            f"Operation did not complete after {max_attempts} attempts "
            f"(~{max_attempts * interval}s)."
        )

    error = getattr(operation, "error", None)
    if error:
        raise RuntimeError(f"Operation failed: {error}")

    return operation


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------


def parse_meta_pairs(pairs: list[str]) -> list[types.CustomMetadata]:
    """Parse KEY=VALUE strings into CustomMetadata objects.

    Numeric values (parseable as float) are stored as numeric_value;
    all others are stored as string_value.

    Args:
        pairs: List of ``KEY=VALUE`` strings.

    Returns:
        List of CustomMetadata objects.
    """
    result: list[types.CustomMetadata] = []
    for pair in pairs:
        if "=" not in pair:
            logger.warning("Ignoring malformed --meta value (no '='): %s", pair)
            continue
        key, _, value = pair.partition("=")
        key = key.strip()
        value = value.strip()
        try:
            numeric = float(value)
            result.append(types.CustomMetadata(key=key, numeric_value=numeric))
        except ValueError:
            result.append(types.CustomMetadata(key=key, string_value=value))
    return result


# ---------------------------------------------------------------------------
# Store commands
# ---------------------------------------------------------------------------


def _sdk_supports_create_embedding_model() -> bool:
    """Return whether the installed SDK accepts embedding_model on store create."""
    config_cls = getattr(types, "CreateFileSearchStoreConfig", None)
    fields = getattr(config_cls, "model_fields", {}) or {}
    return "embedding_model" in fields


def _default_embedding_model() -> str:
    """Return the embedding model from env or the built-in default.

    Returns:
        Embedding model string, e.g. ``models/gemini-embedding-2``.
    """
    return os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def store_create(
    alias: str,
    *,
    display_name: str | None = None,
    embedding_model: str | None = None,
) -> None:
    """Create a new File Search store and register it under an alias.

    Note: The embedding model cannot be changed after store creation.

    Args:
        alias: Friendly alias for the new store.
        display_name: Optional human-readable name (defaults to alias).
        embedding_model: Embedding model to use. Falls back to
            ``RAG_EMBEDDING_MODEL`` env var, then ``models/gemini-embedding-2``.
    """
    client = genai.Client(api_key=get_api_key())
    effective_display = display_name or alias
    embedding_model = embedding_model or _default_embedding_model()

    if embedding_model and not _sdk_supports_create_embedding_model():
        print(
            "ERROR: The installed google-genai SDK does not expose "
            "CreateFileSearchStoreConfig.embedding_model. "
            "Upgrade to google-genai>=1.75.0 for multimodal File Search store creation.",
            file=sys.stderr,
        )
        sys.exit(1)

    config = {
        "display_name": effective_display,
        "embedding_model": embedding_model,
    }

    try:
        store = client.file_search_stores.create(config=config)
    except Exception as e:  # noqa: BLE001
        print(f"Error creating store: {e}")
        sys.exit(1)

    store_name = getattr(store, "name", None) or ""
    register_store(alias, store_name, effective_display)

    print(f"Store created: {store_name}")
    print(f"  alias      : {alias}")
    print(f"  display    : {effective_display}")
    print(f"  embedding  : {embedding_model} (note: set at creation time)")
    print(f"  registered in {REGISTRY_PATH}")


def store_list() -> None:
    """List all File Search stores visible to the current API key."""
    client = genai.Client(api_key=get_api_key())
    try:
        pager = client.file_search_stores.list()
        stores = list(pager)
    except Exception as e:  # noqa: BLE001
        print(f"Error listing stores: {e}")
        sys.exit(1)

    if not stores:
        print("No stores found.")
        return

    registry = load_registry()
    alias_by_name = {v.get("store_name"): k for k, v in registry.items() if isinstance(v, dict)}

    for store in stores:
        name = getattr(store, "name", "(unknown)")
        display = getattr(store, "display_name", "")
        alias = alias_by_name.get(name, "")
        active = getattr(store, "active_documents_count", 0) or 0
        pending = getattr(store, "pending_documents_count", 0) or 0
        failed = getattr(store, "failed_documents_count", 0) or 0
        size = getattr(store, "size_bytes", 0) or 0
        print(
            f"{name}  alias={alias!r}  display={display!r}  "
            f"docs(active={active} pending={pending} failed={failed})  "
            f"size={size}B"
        )


def store_get(alias: str) -> None:
    """Print details for a store by alias or resource name.

    Args:
        alias: Friendly alias or full resource name.
    """
    store_name = resolve_alias(alias) or alias
    client = genai.Client(api_key=get_api_key())
    try:
        store = client.file_search_stores.get(name=store_name)
    except Exception as e:  # noqa: BLE001
        print(f"Error fetching store '{alias}': {e}")
        sys.exit(1)

    print(f"name         : {getattr(store, 'name', '')}")
    print(f"display_name : {getattr(store, 'display_name', '')}")
    print(f"create_time  : {getattr(store, 'create_time', '')}")
    print(f"update_time  : {getattr(store, 'update_time', '')}")
    print(f"active_docs  : {getattr(store, 'active_documents_count', 0)}")
    print(f"pending_docs : {getattr(store, 'pending_documents_count', 0)}")
    print(f"failed_docs  : {getattr(store, 'failed_documents_count', 0)}")
    print(f"size_bytes   : {getattr(store, 'size_bytes', 0)}")


def store_delete(alias: str, *, force: bool = False) -> None:
    """Delete a store by alias and remove it from the registry.

    Args:
        alias: Friendly alias or full resource name.
        force: Must be True to proceed (safety guard).

    Raises:
        SystemExit: If force is False or deletion fails.
    """
    if not force:
        print("Refusing to delete without --force flag.")
        sys.exit(1)

    store_name = resolve_alias(alias) or alias
    client = genai.Client(api_key=get_api_key())
    try:
        client.file_search_stores.delete(name=store_name, config={"force": True})
    except Exception as e:  # noqa: BLE001
        print(f"Error deleting store '{alias}': {e}")
        sys.exit(1)

    unregister_store(alias)
    print(f"Deleted store: {store_name}")
    print(f"Removed alias '{alias}' from registry.")


# ---------------------------------------------------------------------------
# Index command
# ---------------------------------------------------------------------------


def index_document(
    alias: str,
    file_or_url: str,
    *,
    display_name: str | None = None,
    meta_pairs: list[str] | None = None,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
    poll_interval: float = _POLL_INTERVAL_SECONDS,
    poll_max_attempts: int = _POLL_MAX_ATTEMPTS,
) -> None:
    """Upload and index a local file or URL into a File Search store.

    For URLs, the file is downloaded to a temporary location and cleaned up
    after the upload completes.

    Args:
        alias: Friendly alias or full resource name.
        file_or_url: Local file path or HTTP(S) URL.
        display_name: Optional human-readable name for the document.
        meta_pairs: List of ``KEY=VALUE`` metadata strings.
        max_tokens: Maximum tokens per chunk (whitespace chunking).
        overlap_tokens: Maximum overlap tokens between adjacent chunks.
        poll_interval: Seconds between operation status polls.
        poll_max_attempts: Maximum number of poll attempts.
    """
    store_name = resolve_alias(alias) or alias
    client = genai.Client(api_key=get_api_key())

    # Build chunking config if requested.
    chunking_config: types.ChunkingConfig | None = None
    if max_tokens is not None or overlap_tokens is not None:
        ws_config = types.WhiteSpaceConfig(
            max_tokens_per_chunk=max_tokens,
            max_overlap_tokens=overlap_tokens,
        )
        chunking_config = types.ChunkingConfig(white_space_config=ws_config)

    # Build custom metadata.
    custom_metadata: list[types.CustomMetadata] | None = None
    if meta_pairs:
        custom_metadata = parse_meta_pairs(meta_pairs)

    upload_config = types.UploadToFileSearchStoreConfig(
        display_name=display_name,
        custom_metadata=custom_metadata,
        chunking_config=chunking_config,
    )

    tmp_path: str | None = None
    try:
        if file_or_url.startswith("http://") or file_or_url.startswith("https://"):
            print(f"Downloading {file_or_url}...")
            response = requests.get(file_or_url, timeout=120)
            response.raise_for_status()

            suffix = Path(file_or_url.split("?")[0]).suffix or ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(response.content)
                tmp_path = tmp.name
            upload_source = tmp_path
            effective_display = display_name or file_or_url.split("/")[-1].split("?")[0]
        else:
            upload_source = file_or_url
            effective_display = display_name or Path(file_or_url).name

        if not upload_config.display_name:
            upload_config = types.UploadToFileSearchStoreConfig(
                display_name=effective_display,
                custom_metadata=custom_metadata,
                chunking_config=chunking_config,
            )

        print(f"Uploading '{effective_display}' to store {store_name}...")
        operation = client.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store_name,
            file=upload_source,
            config=upload_config,
        )

        if not getattr(operation, "done", False):
            print("Indexing in progress — polling for completion...")
            operation = poll_operation(
                client,
                operation,
                interval=poll_interval,
                max_attempts=poll_max_attempts,
            )

        # Extract document name from the response.
        doc_name = ""
        response_obj = getattr(operation, "response", None)
        if response_obj:
            doc_name = getattr(response_obj, "name", "") or ""

        if doc_name and resolve_alias(alias):
            register_document(
                alias,
                doc_name,
                source=file_or_url,
                display_name=effective_display,
                metadata=custom_metadata,
            )
        print(f"Indexed successfully: {doc_name or '(name not returned)'}")

    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")
        sys.exit(1)
    except (TimeoutError, RuntimeError) as e:
        print(f"Indexing error: {e}")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"An error occurred during indexing: {e}")
        sys.exit(1)
    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Document commands
# ---------------------------------------------------------------------------


def doc_list(alias: str) -> None:
    """List documents in a store by alias.

    Args:
        alias: Friendly alias or full resource name.
    """
    store_name = resolve_alias(alias) or alias
    client = genai.Client(api_key=get_api_key())
    try:
        pager = client.file_search_stores.documents.list(parent=store_name)
        docs = list(pager)
    except Exception as e:  # noqa: BLE001
        print(f"Error listing documents in '{alias}': {e}")
        sys.exit(1)

    if not docs:
        print("No documents found.")
        return

    for doc in docs:
        name = getattr(doc, "name", "(unknown)")
        display = getattr(doc, "display_name", "")
        state = getattr(doc, "state", "")
        size = getattr(doc, "size_bytes", 0) or 0
        mime = getattr(doc, "mime_type", "")
        print(f"{name}  display={display!r}  state={state}  size={size}B  mime={mime!r}")


def doc_get(alias: str, doc_name: str) -> None:
    """Print details for a specific document.

    Args:
        alias: Friendly alias or full resource name (used to resolve store context).
        doc_name: Full document resource name.
    """
    client = genai.Client(api_key=get_api_key())
    try:
        doc = client.file_search_stores.documents.get(name=doc_name)
    except Exception as e:  # noqa: BLE001
        print(f"Error fetching document '{doc_name}': {e}")
        sys.exit(1)

    print(f"name         : {getattr(doc, 'name', '')}")
    print(f"display_name : {getattr(doc, 'display_name', '')}")
    print(f"state        : {getattr(doc, 'state', '')}")
    print(f"size_bytes   : {getattr(doc, 'size_bytes', 0)}")
    print(f"mime_type    : {getattr(doc, 'mime_type', '')}")
    print(f"create_time  : {getattr(doc, 'create_time', '')}")
    print(f"update_time  : {getattr(doc, 'update_time', '')}")

    meta = getattr(doc, "custom_metadata", None) or []
    if meta:
        print("custom_metadata:")
        for m in meta:
            key = getattr(m, "key", "")
            val = (
                getattr(m, "numeric_value", None)
                or getattr(m, "string_value", None)
                or getattr(m, "string_list_value", None)
            )
            print(f"  {key} = {val}")


def doc_delete(alias: str, doc_name: str) -> None:
    """Delete a document from a store.

    Args:
        alias: Friendly alias or full resource name (used for context/messaging).
        doc_name: Full document resource name.
    """
    client = genai.Client(api_key=get_api_key())
    try:
        client.file_search_stores.documents.delete(name=doc_name)
    except Exception as e:  # noqa: BLE001
        print(f"Error deleting document '{doc_name}': {e}")
        sys.exit(1)

    if resolve_alias(alias):
        unregister_document(alias, doc_name)
    print(f"Deleted document: {doc_name}")


# ---------------------------------------------------------------------------
# Grounding extraction
# ---------------------------------------------------------------------------


def _extract_grounding(candidates: list[Any]) -> list[dict[str, Any]]:
    """Extract citation/grounding data from response candidates.

    Walks known grounding fields defensively; never raises if fields are absent.

    Args:
        candidates: List of response candidate objects.

    Returns:
        List of citation dicts with title, uri, text, and document_name fields.
    """
    citations: list[dict[str, Any]] = []
    for candidate in candidates or []:
        grounding_meta = getattr(candidate, "grounding_metadata", None)
        if grounding_meta is None:
            continue
        chunks = getattr(grounding_meta, "grounding_chunks", None) or []
        for chunk in chunks:
            retrieved = getattr(chunk, "retrieved_context", None)
            if retrieved is None:
                continue
            citations.append(
                {
                    "title": getattr(retrieved, "title", None),
                    "uri": getattr(retrieved, "uri", None),
                    "text": getattr(retrieved, "text", None),
                    "document_name": getattr(retrieved, "document_name", None),
                    "page_number": getattr(retrieved, "page_number", None),
                    "media_id": getattr(retrieved, "media_id", None),
                }
            )
    return citations


# ---------------------------------------------------------------------------
# Query command
# ---------------------------------------------------------------------------


def query_store(
    alias: str,
    question: str,
    *,
    metadata_filter: str | None = None,
    model: str | None = None,
    save: bool = False,
) -> None:
    """Query a File Search store and print grounded answer.

    Args:
        alias: Friendly alias or full resource name.
        question: Natural language question to answer.
        metadata_filter: Optional AIP-160 filter expression.
        model: Gemini generation model to use (defaults to
            ``DEFAULT_QUERY_MODEL``).
        save: If True, write answer and grounding JSON to ``reports/``.
    """
    store_name = resolve_alias(alias) or alias
    effective_model = model or os.getenv("GEMINI_MODEL", DEFAULT_QUERY_MODEL)

    client = genai.Client(api_key=get_api_key())

    file_search = types.FileSearch(
        file_search_store_names=[store_name],
        metadata_filter=metadata_filter,
    )
    tool = types.Tool(file_search=file_search)
    config = types.GenerateContentConfig(tools=[tool])

    try:
        result = client.models.generate_content(
            model=effective_model,
            contents=question,
            config=config,
        )
    except Exception as e:  # noqa: BLE001
        print(f"Error querying store '{alias}': {e}")
        sys.exit(1)

    answer = result.text or ""
    candidates = getattr(result, "candidates", None) or []
    citations = _extract_grounding(candidates)

    print("\n--- Answer ---\n")
    print(answer)
    print("\n--------------\n")

    if citations:
        print("Citations:")
        for i, c in enumerate(citations, 1):
            title = c.get("title") or c.get("document_name") or "(unknown)"
            uri = c.get("uri") or ""
            snippet = (c.get("text") or "")[:200]
            page = c.get("page_number")
            media_id = c.get("media_id")
            suffix = []
            if page:
                suffix.append(f"page={page}")
            if media_id:
                suffix.append(f"media_id={media_id}")
            suffix_text = f" ({', '.join(suffix)})" if suffix else ""
            print(f"  [{i}] {title}{suffix_text}  {uri}")
            if snippet:
                print(f"       {snippet}")

    if save:
        _save_query_report(alias, question, answer, citations)


def _save_query_report(
    alias: str,
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
) -> None:
    """Save query answer and grounding JSON to ./reports/.

    Args:
        alias: Store alias used in the query.
        question: The question that was asked.
        answer: The generated answer text.
        citations: List of citation dicts from grounding extraction.
    """
    os.makedirs("./reports", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_alias = "".join(c if c.isalnum() or c in "_-" else "_" for c in alias)

    answer_path = f"./reports/rag_{safe_alias}_{timestamp}.txt"
    grounding_path = f"./reports/rag_{safe_alias}_{timestamp}_grounding.json"

    with open(answer_path, "w", encoding="utf-8") as f:
        f.write(f"Question: {question}\n\nAnswer:\n{answer}\n")
    print(f"Answer saved to {answer_path}")

    with open(grounding_path, "w", encoding="utf-8") as f:
        json.dump({"question": question, "citations": citations}, f, indent=2, ensure_ascii=False)
    print(f"Grounding saved to {grounding_path}")
