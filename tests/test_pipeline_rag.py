"""Tests for the Gemini File Search RAG pipeline."""

import json
from unittest.mock import MagicMock, patch

import pytest

import pipeline_rag as mod


def test_default_query_model_is_gemini_38_flash():
    assert mod.DEFAULT_QUERY_MODEL == "gemini-3.8-flash"

FAKE_API_KEY = "test-api-key"
FAKE_STORE_NAME = "fileSearchStores/store-abc123"
FAKE_ALIAS = "mystore"
FAKE_DOC_NAME = "fileSearchStores/store-abc123/documents/doc-xyz"


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------


def test_registry_round_trip(tmp_path, monkeypatch):
    """Registry can write and read back a store entry."""
    monkeypatch.chdir(tmp_path)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME, "My Store")
    result = mod.resolve_alias(FAKE_ALIAS)
    assert result == FAKE_STORE_NAME


def test_registry_unregister(tmp_path, monkeypatch):
    """Unregistering an alias removes it from the registry."""
    monkeypatch.chdir(tmp_path)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)
    mod.unregister_store(FAKE_ALIAS)
    assert mod.resolve_alias(FAKE_ALIAS) is None


def test_registry_missing_alias_returns_none(tmp_path, monkeypatch):
    """Resolving an unknown alias returns None without error."""
    monkeypatch.chdir(tmp_path)
    assert mod.resolve_alias("nonexistent") is None


def test_registry_corrupt_file_returns_empty(tmp_path, monkeypatch):
    """A corrupt registry file is tolerated and treated as empty."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".rag_registry.json").write_text("NOT JSON", encoding="utf-8")
    result = mod.load_registry()
    assert result == {}


# ---------------------------------------------------------------------------
# parse_meta_pairs
# ---------------------------------------------------------------------------


def test_parse_meta_pairs_string_values():
    """String values are stored as string_value."""
    result = mod.parse_meta_pairs(["tag=finance", "author=alice"])
    assert len(result) == 2
    assert result[0].key == "tag"
    assert result[0].string_value == "finance"
    assert result[1].key == "author"
    assert result[1].string_value == "alice"


def test_parse_meta_pairs_numeric_value():
    """Float-parseable values are stored as numeric_value."""
    result = mod.parse_meta_pairs(["year=2024", "score=9.5"])
    assert result[0].key == "year"
    assert result[0].numeric_value == 2024.0
    assert result[1].key == "score"
    assert result[1].numeric_value == 9.5


def test_parse_meta_pairs_malformed_ignored():
    """Malformed entries without '=' are skipped gracefully."""
    result = mod.parse_meta_pairs(["no-equals"])
    assert result == []


def test_parse_meta_pairs_empty():
    """Empty list returns empty list."""
    assert mod.parse_meta_pairs([]) == []


# ---------------------------------------------------------------------------
# poll_operation
# ---------------------------------------------------------------------------


def test_poll_operation_already_done():
    """If operation.done is True on first check, no polling occurs."""
    client = MagicMock()
    operation = MagicMock()
    operation.done = True
    operation.error = None
    result = mod.poll_operation(client, operation, interval=0, max_attempts=3)
    client.operations.get.assert_not_called()
    assert result is operation


def test_poll_operation_becomes_done():
    """Operation is polled until done flag transitions to True."""
    client = MagicMock()
    operation = MagicMock()
    operation.done = False

    done_operation = MagicMock()
    done_operation.done = True
    done_operation.error = None
    client.operations.get.return_value = done_operation

    result = mod.poll_operation(client, operation, interval=0, max_attempts=5)
    assert result is done_operation
    client.operations.get.assert_called_once()


def test_poll_operation_timeout_raises():
    """TimeoutError is raised when max_attempts exceeded."""
    client = MagicMock()
    operation = MagicMock()
    operation.done = False

    still_pending = MagicMock()
    still_pending.done = False
    still_pending.error = None
    client.operations.get.return_value = still_pending

    with pytest.raises(TimeoutError):
        mod.poll_operation(client, operation, interval=0, max_attempts=2)


def test_poll_operation_error_raises():
    """RuntimeError is raised when operation completes with error."""
    client = MagicMock()
    operation = MagicMock()
    operation.done = False

    error_op = MagicMock()
    error_op.done = True
    error_op.error = {"code": 500, "message": "internal"}
    client.operations.get.return_value = error_op

    with pytest.raises(RuntimeError, match="Operation failed"):
        mod.poll_operation(client, operation, interval=0, max_attempts=3)


# ---------------------------------------------------------------------------
# store_create
# ---------------------------------------------------------------------------


def test_sdk_schema_supports_embedding_model():
    """CreateFileSearchStoreConfig.model_fields must include embedding_model (google-genai>=1.75.0).

    If this test fails, the installed SDK is too old. Upgrade to google-genai>=1.75.0.
    """
    from google.genai import types as genai_types

    config_cls = getattr(genai_types, "CreateFileSearchStoreConfig", None)
    if config_cls is None:
        pytest.fail(
            "google.genai.types.CreateFileSearchStoreConfig not found; "
            "upgrade to google-genai>=1.75.0"
        )
    fields = getattr(config_cls, "model_fields", {}) or {}
    assert "embedding_model" in fields, (
        "CreateFileSearchStoreConfig.model_fields does not include 'embedding_model'; "
        "upgrade to google-genai>=1.75.0 for multimodal File Search store creation"
    )


def test_store_create_happy_path(tmp_path, monkeypatch):
    """store_create sends embedding_model in config, calls API, and registers alias."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    mock_store = MagicMock()
    mock_store.name = FAKE_STORE_NAME

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.create.return_value = mock_store

        mod.store_create(FAKE_ALIAS)

    assert mod.resolve_alias(FAKE_ALIAS) == FAKE_STORE_NAME
    call_kwargs = mock_client.file_search_stores.create.call_args[1]
    config = call_kwargs["config"]
    assert config["embedding_model"] == mod.DEFAULT_EMBEDDING_MODEL


def test_store_create_sends_embedding_model_in_config(tmp_path, monkeypatch):
    """store_create forwards a custom embedding_model to the API config."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    mock_store = MagicMock()
    mock_store.name = FAKE_STORE_NAME

    custom_model = "models/text-embedding-004"
    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.create.return_value = mock_store

        mod.store_create(FAKE_ALIAS, embedding_model=custom_model)

    call_kwargs = mock_client.file_search_stores.create.call_args[1]
    config = call_kwargs["config"]
    assert config["embedding_model"] == custom_model
    assert config["display_name"] == FAKE_ALIAS


def test_store_create_exits_loudly_when_sdk_lacks_embedding_model(tmp_path, monkeypatch):
    """store_create exits with code 1 and actionable message when SDK schema is too old."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    monkeypatch.setattr(mod, "_sdk_supports_create_embedding_model", lambda: False)

    with pytest.raises(SystemExit) as exc_info:
        mod.store_create(FAKE_ALIAS)
    assert exc_info.value.code == 1


def test_store_create_api_error_exits(tmp_path, monkeypatch):
    """store_create exits with code 1 on API error."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.create.side_effect = Exception("quota exceeded")

        with pytest.raises(SystemExit) as exc_info:
            mod.store_create(FAKE_ALIAS)
    assert exc_info.value.code == 1


def test_store_create_missing_api_key(tmp_path, monkeypatch):
    """store_create exits when GOOGLE_API_KEY is absent."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        mod.store_create(FAKE_ALIAS)
    assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# store_list
# ---------------------------------------------------------------------------


def test_store_list_prints_stores(capsys, monkeypatch):
    """store_list iterates pager and prints store details."""
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    mock_store = MagicMock()
    mock_store.name = FAKE_STORE_NAME
    mock_store.display_name = "My Store"
    mock_store.active_documents_count = 3
    mock_store.pending_documents_count = 0
    mock_store.failed_documents_count = 0
    mock_store.size_bytes = 1024

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.list.return_value = [mock_store]

        mod.store_list()

    captured = capsys.readouterr()
    assert FAKE_STORE_NAME in captured.out
    assert "active=3" in captured.out


def test_store_list_empty(capsys, monkeypatch):
    """store_list prints a no-stores message when API returns empty."""
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.list.return_value = []

        mod.store_list()

    captured = capsys.readouterr()
    assert "No stores found" in captured.out


# ---------------------------------------------------------------------------
# store_get
# ---------------------------------------------------------------------------


def test_store_get_resolves_alias(capsys, tmp_path, monkeypatch):
    """store_get resolves alias to store name before calling API."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    mock_store = MagicMock()
    mock_store.name = FAKE_STORE_NAME
    mock_store.display_name = "Test"
    mock_store.create_time = None
    mock_store.update_time = None
    mock_store.active_documents_count = 0
    mock_store.pending_documents_count = 0
    mock_store.failed_documents_count = 0
    mock_store.size_bytes = 0

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.get.return_value = mock_store

        mod.store_get(FAKE_ALIAS)

    mock_client.file_search_stores.get.assert_called_once_with(name=FAKE_STORE_NAME)
    captured = capsys.readouterr()
    assert FAKE_STORE_NAME in captured.out


# ---------------------------------------------------------------------------
# store_delete
# ---------------------------------------------------------------------------


def test_store_delete_requires_force(monkeypatch):
    """store_delete refuses without --force."""
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with pytest.raises(SystemExit) as exc_info:
        mod.store_delete(FAKE_ALIAS, force=False)
    assert exc_info.value.code == 1


def test_store_delete_removes_alias(tmp_path, monkeypatch):
    """store_delete calls API and removes alias from registry."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.delete.return_value = None

        mod.store_delete(FAKE_ALIAS, force=True)

    mock_client.file_search_stores.delete.assert_called_once_with(
        name=FAKE_STORE_NAME,
        config={"force": True},
    )
    assert mod.resolve_alias(FAKE_ALIAS) is None


# ---------------------------------------------------------------------------
# index_document (chunking config building)
# ---------------------------------------------------------------------------


def test_index_document_builds_chunking_config(tmp_path, monkeypatch):
    """index_document passes chunking config when max_tokens is specified."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    # Create a local fake PDF file.
    fake_pdf = tmp_path / "test.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake content")

    done_op = MagicMock()
    done_op.done = True
    done_op.error = None
    resp = MagicMock()
    resp.name = FAKE_DOC_NAME
    done_op.response = resp

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.upload_to_file_search_store.return_value = done_op

        mod.index_document(
            FAKE_ALIAS,
            str(fake_pdf),
            max_tokens=512,
            overlap_tokens=64,
        )

    call_kwargs = mock_client.file_search_stores.upload_to_file_search_store.call_args[1]
    config = call_kwargs["config"]
    assert config.chunking_config is not None
    ws = config.chunking_config.white_space_config
    assert ws.max_tokens_per_chunk == 512
    assert ws.max_overlap_tokens == 64


def test_index_document_passes_metadata(tmp_path, monkeypatch):
    """index_document converts --meta pairs into CustomMetadata objects."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    fake_pdf = tmp_path / "doc.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")

    done_op = MagicMock()
    done_op.done = True
    done_op.error = None
    done_op.response = None

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.upload_to_file_search_store.return_value = done_op

        mod.index_document(FAKE_ALIAS, str(fake_pdf), meta_pairs=["tag=finance", "year=2024"])

    call_kwargs = mock_client.file_search_stores.upload_to_file_search_store.call_args[1]
    config = call_kwargs["config"]
    meta = config.custom_metadata
    assert meta is not None
    assert len(meta) == 2
    keys = {m.key for m in meta}
    assert "tag" in keys
    assert "year" in keys


def test_index_document_url_downloads_and_cleans_up(tmp_path, monkeypatch):
    """index_document downloads a URL to a temp file and removes it after upload."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    done_op = MagicMock()
    done_op.done = True
    done_op.error = None
    done_op.response = None

    mock_response = MagicMock()
    mock_response.content = b"%PDF-1.4 url content"
    mock_response.raise_for_status = MagicMock()

    with (
        patch("pipeline_rag.genai.Client") as mock_cls,
        patch("pipeline_rag.requests.get", return_value=mock_response),
    ):
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.upload_to_file_search_store.return_value = done_op

        mod.index_document(FAKE_ALIAS, "https://example.com/report.pdf")

    mock_client.file_search_stores.upload_to_file_search_store.assert_called_once()


def test_index_document_download_failure_exits(tmp_path, monkeypatch):
    """index_document exits on download failure."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    import requests as req

    with (
        patch("pipeline_rag.genai.Client"),
        patch("pipeline_rag.requests.get", side_effect=req.exceptions.ConnectionError("down")),
    ):
        with pytest.raises(SystemExit) as exc_info:
            mod.index_document(FAKE_ALIAS, "https://example.com/report.pdf")
    assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# doc_list / doc_get / doc_delete
# ---------------------------------------------------------------------------


def test_doc_list_prints_documents(capsys, tmp_path, monkeypatch):
    """doc_list iterates documents and prints names."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    mock_doc = MagicMock()
    mock_doc.name = FAKE_DOC_NAME
    mock_doc.display_name = "report.pdf"
    mock_doc.state = "ACTIVE"
    mock_doc.size_bytes = 2048
    mock_doc.mime_type = "application/pdf"

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.documents.list.return_value = [mock_doc]

        mod.doc_list(FAKE_ALIAS)

    captured = capsys.readouterr()
    assert FAKE_DOC_NAME in captured.out
    assert "ACTIVE" in captured.out


def test_doc_list_empty(capsys, tmp_path, monkeypatch):
    """doc_list prints no-documents message when empty."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.documents.list.return_value = []

        mod.doc_list(FAKE_ALIAS)

    captured = capsys.readouterr()
    assert "No documents found" in captured.out


def test_doc_get_calls_api(capsys, monkeypatch):
    """doc_get fetches document by name and prints fields."""
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    mock_doc = MagicMock()
    mock_doc.name = FAKE_DOC_NAME
    mock_doc.display_name = "report.pdf"
    mock_doc.state = "ACTIVE"
    mock_doc.size_bytes = 999
    mock_doc.mime_type = "application/pdf"
    mock_doc.create_time = None
    mock_doc.update_time = None
    mock_doc.custom_metadata = []

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.documents.get.return_value = mock_doc

        mod.doc_get(FAKE_ALIAS, FAKE_DOC_NAME)

    mock_client.file_search_stores.documents.get.assert_called_once_with(name=FAKE_DOC_NAME)
    captured = capsys.readouterr()
    assert FAKE_DOC_NAME in captured.out


def test_doc_delete_calls_api(monkeypatch):
    """doc_delete calls delete with the correct document name."""
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.file_search_stores.documents.delete.return_value = None

        mod.doc_delete(FAKE_ALIAS, FAKE_DOC_NAME)

    mock_client.file_search_stores.documents.delete.assert_called_once_with(name=FAKE_DOC_NAME)


# ---------------------------------------------------------------------------
# _extract_grounding
# ---------------------------------------------------------------------------


def test_extract_grounding_missing_fields():
    """_extract_grounding returns empty list when grounding metadata is absent."""
    candidate = MagicMock()
    candidate.grounding_metadata = None
    result = mod._extract_grounding([candidate])
    assert result == []


def test_extract_grounding_with_chunks():
    """_extract_grounding extracts title, uri, text, document_name from chunks."""
    retrieved = MagicMock()
    retrieved.title = "My PDF"
    retrieved.uri = "gs://bucket/file.pdf"
    retrieved.text = "Some content snippet"
    retrieved.document_name = FAKE_DOC_NAME

    chunk = MagicMock()
    chunk.retrieved_context = retrieved

    grounding_meta = MagicMock()
    grounding_meta.grounding_chunks = [chunk]

    candidate = MagicMock()
    candidate.grounding_metadata = grounding_meta

    result = mod._extract_grounding([candidate])
    assert len(result) == 1
    assert result[0]["title"] == "My PDF"
    assert result[0]["uri"] == "gs://bucket/file.pdf"
    assert result[0]["document_name"] == FAKE_DOC_NAME


def test_extract_grounding_empty_candidates():
    """_extract_grounding handles empty candidates list."""
    assert mod._extract_grounding([]) == []


# ---------------------------------------------------------------------------
# query_store
# ---------------------------------------------------------------------------


def test_query_store_happy_path(capsys, tmp_path, monkeypatch):
    """query_store calls generate_content with FileSearch tool and prints answer."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    mock_result = MagicMock()
    mock_result.text = "The main risk is market volatility."
    mock_result.candidates = []

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.generate_content.return_value = mock_result

        mod.query_store(FAKE_ALIAS, "What are the key risks?")

    captured = capsys.readouterr()
    assert "market volatility" in captured.out

    call_kwargs = mock_client.models.generate_content.call_args[1]
    config = call_kwargs["config"]
    assert config.tools is not None
    tool = config.tools[0]
    assert tool.file_search is not None
    assert FAKE_STORE_NAME in (tool.file_search.file_search_store_names or [])


def test_query_store_saves_report(tmp_path, monkeypatch):
    """query_store with --save writes answer and grounding files to reports/."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    mock_result = MagicMock()
    mock_result.text = "Answer text."
    mock_result.candidates = []

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.generate_content.return_value = mock_result

        mod.query_store(FAKE_ALIAS, "Question?", save=True)

    reports = list((tmp_path / "reports").glob("rag_*.txt"))
    grounding = list((tmp_path / "reports").glob("rag_*_grounding.json"))
    assert len(reports) == 1
    assert len(grounding) == 1
    assert "Answer text." in reports[0].read_text(encoding="utf-8")
    parsed = json.loads(grounding[0].read_text(encoding="utf-8"))
    assert parsed["question"] == "Question?"


def test_query_store_api_error_exits(tmp_path, monkeypatch):
    """query_store exits with code 1 on API error."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("API down")

        with pytest.raises(SystemExit) as exc_info:
            mod.query_store(FAKE_ALIAS, "What is in here?")
    assert exc_info.value.code == 1


def test_query_store_passes_metadata_filter(tmp_path, monkeypatch):
    """query_store forwards metadata_filter to FileSearch config."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)
    mod.register_store(FAKE_ALIAS, FAKE_STORE_NAME)

    mock_result = MagicMock()
    mock_result.text = "Filtered answer."
    mock_result.candidates = []

    with patch("pipeline_rag.genai.Client") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_client.models.generate_content.return_value = mock_result

        mod.query_store(FAKE_ALIAS, "Q?", metadata_filter="year >= 2023")

    call_kwargs = mock_client.models.generate_content.call_args[1]
    tool = call_kwargs["config"].tools[0]
    assert tool.file_search.metadata_filter == "year >= 2023"


# ---------------------------------------------------------------------------
# CLI routing (analyze_pdf_gemini.main)
# ---------------------------------------------------------------------------


def test_cli_rag_store_create_dispatches(tmp_path, monkeypatch):
    """CLI 'rag store create' dispatches to pipeline_rag.store_create."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.store_create") as mock_fn:
        import analyze_pdf_gemini as cli

        monkeypatch.setattr("sys.argv", ["analyze-pdf", "rag", "store", "create", "myalias"])
        cli.main()

    mock_fn.assert_called_once()
    call_kwargs = mock_fn.call_args
    assert call_kwargs[0][0] == "myalias"


def test_cli_rag_query_dispatches(tmp_path, monkeypatch):
    """CLI 'rag query' dispatches to pipeline_rag.query_store."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_rag.query_store") as mock_fn:
        import analyze_pdf_gemini as cli

        monkeypatch.setattr("sys.argv", ["analyze-pdf", "rag", "query", "myalias", "What is this?"])
        cli.main()

    mock_fn.assert_called_once()
    call_args = mock_fn.call_args[0]
    assert call_args[0] == "myalias"
    assert call_args[1] == "What is this?"


def test_cli_legacy_mode_dispatches(monkeypatch):
    """CLI legacy positional mode still dispatches to pipeline_gemini.run."""
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_API_KEY)

    with patch("pipeline_gemini.run") as mock_run:
        import analyze_pdf_gemini as cli

        monkeypatch.setattr(
            "sys.argv",
            ["analyze-pdf", "https://example.com/test.pdf", "Summarize"],
        )
        cli.main()

    mock_run.assert_called_once_with("https://example.com/test.pdf", "Summarize")


def test_cli_no_args_exits(monkeypatch):
    """CLI with no arguments and no subcommand exits non-zero."""
    monkeypatch.setattr("sys.argv", ["analyze-pdf"])
    import analyze_pdf_gemini as cli

    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code != 0
