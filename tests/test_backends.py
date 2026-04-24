import os
import sqlite3

import chromadb
import pytest

from mempalace.backends import (
    GetResult,
    PalaceRef,
    QueryResult,
    UnsupportedFilterError,
    available_backends,
    get_backend,
)
from mempalace.backends.chroma import (
    _CAPPED_EMBEDDER_CACHE,
    _build_capped_embedder,
    _read_thread_cap,
    ChromaBackend,
    ChromaCollection,
    _fix_blob_seq_ids,
    quarantine_stale_hnsw,
)


class _FakeCollection:
    """Stand-in for a chromadb.Collection returning raw chroma-shaped dicts."""

    def __init__(self, query_response=None, get_response=None, count_value=7):
        self.calls = []
        self._query_response = query_response or {
            "ids": [["a", "b"]],
            "documents": [["da", "db"]],
            "metadatas": [[{"wing": "w1"}, {"wing": "w2"}]],
            "distances": [[0.1, 0.2]],
        }
        self._get_response = get_response or {
            "ids": ["a"],
            "documents": ["da"],
            "metadatas": [{"wing": "w1"}],
        }
        self._count_value = count_value

    def add(self, **kwargs):
        self.calls.append(("add", kwargs))

    def upsert(self, **kwargs):
        self.calls.append(("upsert", kwargs))

    def update(self, **kwargs):
        self.calls.append(("update", kwargs))

    def query(self, **kwargs):
        self.calls.append(("query", kwargs))
        return self._query_response

    def get(self, **kwargs):
        self.calls.append(("get", kwargs))
        return self._get_response

    def delete(self, **kwargs):
        self.calls.append(("delete", kwargs))

    def count(self):
        self.calls.append(("count", {}))
        return self._count_value


def test_chroma_collection_returns_typed_query_result():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)

    result = collection.query(query_texts=["q"])

    assert isinstance(result, QueryResult)
    assert result.ids == [["a", "b"]]
    assert result.documents == [["da", "db"]]
    assert result.metadatas == [[{"wing": "w1"}, {"wing": "w2"}]]
    assert result.distances == [[0.1, 0.2]]
    assert result.embeddings is None


def test_chroma_collection_returns_typed_get_result():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)

    result = collection.get(where={"wing": "w1"})

    assert isinstance(result, GetResult)
    assert result.ids == ["a"]
    assert result.documents == ["da"]
    assert result.metadatas == [{"wing": "w1"}]


def test_query_result_empty_preserves_outer_dimension():
    empty = QueryResult.empty(num_queries=2)
    assert empty.ids == [[], []]
    assert empty.documents == [[], []]
    assert empty.distances == [[], []]
    assert empty.embeddings is None


def test_typed_results_support_dict_compat_access():
    """Transitional compat shim per base.py — retained until callers migrate to attrs."""
    result = GetResult(ids=["a"], documents=["da"], metadatas=[{"w": 1}])
    assert result["ids"] == ["a"]
    assert result.get("documents") == ["da"]
    assert result.get("missing", "default") == "default"
    assert "ids" in result
    assert "missing" not in result


def test_chroma_collection_query_empty_result_preserves_outer_shape():
    fake = _FakeCollection(
        query_response={"ids": [], "documents": [], "metadatas": [], "distances": []}
    )
    collection = ChromaCollection(fake)

    result = collection.query(query_texts=["q1", "q2"])
    assert result.ids == [[], []]
    assert result.documents == [[], []]
    assert result.distances == [[], []]


def test_chroma_collection_rejects_unknown_where_operator():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)

    with pytest.raises(UnsupportedFilterError):
        collection.query(query_texts=["q"], where={"$regex": "foo"})


def test_chroma_collection_delegates_writes():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)

    collection.add(documents=["d"], ids=["1"], metadatas=[{"wing": "w"}])
    collection.upsert(documents=["u"], ids=["2"], metadatas=[{"room": "r"}])
    collection.delete(ids=["1"])
    assert collection.count() == 7

    kinds = [call[0] for call in fake.calls]
    assert kinds == ["add", "upsert", "delete", "count"]


def test_registry_exposes_chroma_by_default():
    names = available_backends()
    assert "chroma" in names
    assert isinstance(get_backend("chroma"), ChromaBackend)


def test_registry_unknown_backend_raises():
    with pytest.raises(KeyError):
        get_backend("no-such-backend-exists")


def test_resolve_backend_priority_order(tmp_path):
    from mempalace.backends import resolve_backend_for_palace

    # explicit kwarg wins over everything
    assert resolve_backend_for_palace(explicit="pg", config_value="lance") == "pg"
    # config value wins over env / default
    assert resolve_backend_for_palace(config_value="lance", env_value="qdrant") == "lance"
    # env wins over default
    assert resolve_backend_for_palace(env_value="qdrant", default="chroma") == "qdrant"
    # falls back to default
    assert resolve_backend_for_palace() == "chroma"


def test_chroma_detect_matches_palace_with_chroma_sqlite(tmp_path):
    (tmp_path / "chroma.sqlite3").write_bytes(b"")
    assert ChromaBackend.detect(str(tmp_path)) is True
    assert ChromaBackend.detect(str(tmp_path.parent)) is False


def test_query_rejects_missing_input():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)
    with pytest.raises(ValueError):
        collection.query()


def test_query_rejects_both_texts_and_embeddings():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)
    with pytest.raises(ValueError):
        collection.query(query_texts=["q"], query_embeddings=[[0.1, 0.2]])


def test_query_rejects_empty_input_list():
    fake = _FakeCollection()
    collection = ChromaCollection(fake)
    with pytest.raises(ValueError):
        collection.query(query_texts=[])


def test_query_empty_preserves_embeddings_outer_shape_when_requested():
    fake = _FakeCollection(
        query_response={"ids": [], "documents": [], "metadatas": [], "distances": []}
    )
    collection = ChromaCollection(fake)

    requested = collection.query(query_texts=["q1", "q2"], include=["documents", "embeddings"])
    assert requested.embeddings == [[], []]

    not_requested = collection.query(query_texts=["q1", "q2"], include=["documents"])
    assert not_requested.embeddings is None


def test_chroma_cache_invalidates_when_db_file_missing(tmp_path):
    """A palace rebuild that removes chroma.sqlite3 must drop the stale cache.

    Primes backend._clients/_freshness directly with a sentinel rather than
    opening a real ``PersistentClient``: on Windows the sqlite file handle
    would still be live and ``Path.unlink`` would raise ``PermissionError``,
    making the test unable to exercise the branch we care about. The decision
    logic under test is pure (no chromadb calls before the branch), so a
    sentinel is sufficient.
    """
    backend = ChromaBackend()
    palace_path = tmp_path / "palace"
    palace_path.mkdir()
    db_file = palace_path / "chroma.sqlite3"
    db_file.write_bytes(b"")  # any file is enough for _db_stat to see it
    st = db_file.stat()

    sentinel = object()
    backend._clients[str(palace_path)] = sentinel
    backend._freshness[str(palace_path)] = (st.st_ino, st.st_mtime)

    # Simulate a rebuild mid-flight: chroma.sqlite3 goes away. Safe to unlink
    # because nothing in this test is holding an OS handle on the file.
    db_file.unlink()

    prior_freshness = (st.st_ino, st.st_mtime)
    new_client = backend._client(str(palace_path))
    # Cache was replaced (not the sentinel) and freshness reflects the post-
    # rebuild stat (chromadb re-creates chroma.sqlite3 during PersistentClient
    # construction; _client re-stats after the constructor so freshness is
    # not frozen at the pre-rebuild value). The stale cached sentinel would
    # have served wrong data if returned.
    assert new_client is not sentinel
    assert backend._freshness[str(palace_path)] != prior_freshness


def test_chroma_cache_picks_up_db_created_after_first_open(tmp_path):
    """The 0 → nonzero stat transition invalidates a cache built before the DB existed."""
    backend = ChromaBackend()
    palace_path = tmp_path / "palace"
    palace_path.mkdir()

    # Seed an entry in the caches as if a prior _client() call had opened the
    # palace when chroma.sqlite3 did not exist yet. Freshness (0, 0.0) is the
    # signal that the DB was absent at cache time.
    sentinel = object()
    backend._clients[str(palace_path)] = sentinel
    backend._freshness[str(palace_path)] = (0, 0.0)

    # The DB file now appears (real chromadb would have created it by now).
    # Use a real chromadb call so _fix_blob_seq_ids and PersistentClient succeed.
    import chromadb as _chromadb

    _chromadb.PersistentClient(path=str(palace_path)).get_or_create_collection("seed")
    assert (palace_path / "chroma.sqlite3").is_file()

    # Next _client() call must detect the 0 → nonzero transition and rebuild.
    refreshed = backend._client(str(palace_path))
    assert refreshed is not sentinel
    assert backend._freshness[str(palace_path)] != (0, 0.0)


def test_base_collection_update_default_rejects_mismatched_lengths():
    """The ABC default update() raises ValueError rather than silently misaligning."""
    from mempalace.backends.base import BaseCollection

    collection = ChromaCollection(_FakeCollection())

    with pytest.raises(ValueError, match="documents length"):
        BaseCollection.update(collection, ids=["1", "2"], documents=["only-one"])

    with pytest.raises(ValueError, match="metadatas length"):
        BaseCollection.update(collection, ids=["1", "2"], metadatas=[{"k": 9}])


def test_chroma_backend_accepts_palace_ref_kwarg(tmp_path):
    palace_path = tmp_path / "palace"
    backend = ChromaBackend()
    collection = backend.get_collection(
        palace=PalaceRef(id=str(palace_path), local_path=str(palace_path)),
        collection_name="mempalace_drawers",
        create=True,
    )
    assert palace_path.is_dir()
    assert isinstance(collection, ChromaCollection)


def test_chroma_backend_create_false_raises_without_creating_directory(tmp_path):
    palace_path = tmp_path / "missing-palace"

    with pytest.raises(FileNotFoundError):
        ChromaBackend().get_collection(
            str(palace_path),
            collection_name="mempalace_drawers",
            create=False,
        )

    assert not palace_path.exists()


def test_chroma_backend_create_true_creates_directory_and_collection(tmp_path):
    palace_path = tmp_path / "palace"

    collection = ChromaBackend().get_collection(
        str(palace_path),
        collection_name="mempalace_drawers",
        create=True,
    )

    assert palace_path.is_dir()
    assert isinstance(collection, ChromaCollection)

    client = chromadb.PersistentClient(path=str(palace_path))
    client.get_collection("mempalace_drawers")


def test_chroma_backend_creates_collection_with_cosine_distance(tmp_path):
    palace_path = tmp_path / "palace"

    ChromaBackend().get_collection(
        str(palace_path),
        collection_name="mempalace_drawers",
        create=True,
    )

    client = chromadb.PersistentClient(path=str(palace_path))
    col = client.get_collection("mempalace_drawers")
    assert col.metadata.get("hnsw:space") == "cosine"


def test_fix_blob_seq_ids_converts_blobs_to_integers(tmp_path):
    """Simulate a ChromaDB 0.6.x database with BLOB seq_ids and verify repair."""
    db_path = tmp_path / "chroma.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE embeddings (rowid INTEGER PRIMARY KEY, seq_id)")
    conn.execute("CREATE TABLE max_seq_id (rowid INTEGER PRIMARY KEY, seq_id)")
    # Insert BLOB seq_ids like ChromaDB 0.6.x would
    blob_42 = (42).to_bytes(8, byteorder="big")
    blob_99 = (99).to_bytes(8, byteorder="big")
    conn.execute("INSERT INTO embeddings (seq_id) VALUES (?)", (blob_42,))
    conn.execute("INSERT INTO max_seq_id (seq_id) VALUES (?)", (blob_99,))
    conn.commit()
    conn.close()

    _fix_blob_seq_ids(str(tmp_path))

    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT seq_id, typeof(seq_id) FROM embeddings").fetchone()
    assert row == (42, "integer")
    row = conn.execute("SELECT seq_id, typeof(seq_id) FROM max_seq_id").fetchone()
    assert row == (99, "integer")
    conn.close()


def test_fix_blob_seq_ids_noop_without_blobs(tmp_path):
    """No error when seq_ids are already integers."""
    db_path = tmp_path / "chroma.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE embeddings (rowid INTEGER PRIMARY KEY, seq_id INTEGER)")
    conn.execute("INSERT INTO embeddings (seq_id) VALUES (42)")
    conn.commit()
    conn.close()

    _fix_blob_seq_ids(str(tmp_path))

    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT seq_id, typeof(seq_id) FROM embeddings").fetchone()
    assert row == (42, "integer")
    conn.close()


def test_fix_blob_seq_ids_noop_without_database(tmp_path):
    """No error when palace has no chroma.sqlite3."""
    _fix_blob_seq_ids(str(tmp_path))  # should not raise


# ── quarantine_stale_hnsw ─────────────────────────────────────────────────


def _make_palace_with_segment(tmp_path, hnsw_mtime, sqlite_mtime):
    """Helper: build a palace dir with one HNSW segment + sqlite at given mtimes."""
    palace = tmp_path / "palace"
    palace.mkdir()
    (palace / "chroma.sqlite3").write_text("")
    seg = palace / "abcd-1234-5678"
    seg.mkdir()
    (seg / "data_level0.bin").write_text("")
    os.utime(seg / "data_level0.bin", (hnsw_mtime, hnsw_mtime))
    os.utime(palace / "chroma.sqlite3", (sqlite_mtime, sqlite_mtime))
    return palace, seg


def test_quarantine_stale_hnsw_renames_drifted_segment(tmp_path):
    """Segment whose data_level0.bin is 2h older than sqlite gets renamed."""
    now = 1_700_000_000.0
    palace, seg = _make_palace_with_segment(tmp_path, hnsw_mtime=now - 7200, sqlite_mtime=now)
    moved = quarantine_stale_hnsw(str(palace), stale_seconds=3600.0)
    assert len(moved) == 1
    assert ".drift-" in moved[0]
    assert not seg.exists()
    # the renamed directory still exists and contains the original file
    renamed = list(palace.iterdir())
    drift_dirs = [p for p in renamed if ".drift-" in p.name]
    assert len(drift_dirs) == 1
    assert (drift_dirs[0] / "data_level0.bin").exists()


def test_quarantine_stale_hnsw_leaves_fresh_segment_alone(tmp_path):
    """Segment with recent mtime vs sqlite is not touched."""
    now = 1_700_000_000.0
    palace, seg = _make_palace_with_segment(tmp_path, hnsw_mtime=now - 10, sqlite_mtime=now)
    moved = quarantine_stale_hnsw(str(palace), stale_seconds=3600.0)
    assert moved == []
    assert seg.exists()


def test_quarantine_stale_hnsw_no_palace(tmp_path):
    """Missing palace path or chroma.sqlite3: return [] without raising."""
    assert quarantine_stale_hnsw(str(tmp_path / "missing")) == []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert quarantine_stale_hnsw(str(empty)) == []


def test_quarantine_stale_hnsw_skips_already_quarantined(tmp_path):
    """Directories already named with ``.drift-`` suffix are never re-renamed."""
    now = 1_700_000_000.0
    palace = tmp_path / "palace"
    palace.mkdir()
    (palace / "chroma.sqlite3").write_text("")
    os.utime(palace / "chroma.sqlite3", (now, now))
    drift = palace / "abcd-1234.drift-20260101-000000"
    drift.mkdir()
    (drift / "data_level0.bin").write_text("")
    os.utime(drift / "data_level0.bin", (now - 99999, now - 99999))

    moved = quarantine_stale_hnsw(str(palace), stale_seconds=3600.0)
    assert moved == []
    assert drift.exists()


# ── MEMPAL_MAX_THREADS: ONNX intra_op cap ────────────────────────────────


@pytest.fixture(autouse=False)
def _clear_embedder_cache():
    """Reset the per-thread embedder singleton between tests so they don't leak."""
    _CAPPED_EMBEDDER_CACHE.clear()
    yield
    _CAPPED_EMBEDDER_CACHE.clear()


def test_read_thread_cap_default(monkeypatch):
    """Unset MEMPAL_MAX_THREADS → default cap of 2."""
    monkeypatch.delenv("MEMPAL_MAX_THREADS", raising=False)
    assert _read_thread_cap() == 2


@pytest.mark.parametrize("value", ["0", "off", "default", "none", "", "  "])
def test_read_thread_cap_disabled_values(monkeypatch, value):
    """Sentinel strings disable the cap (return 0 → chromadb defaults)."""
    monkeypatch.setenv("MEMPAL_MAX_THREADS", value)
    assert _read_thread_cap() == 0


@pytest.mark.parametrize("value,expected", [("1", 1), ("2", 2), ("4", 4), ("16", 16)])
def test_read_thread_cap_positive_int(monkeypatch, value, expected):
    monkeypatch.setenv("MEMPAL_MAX_THREADS", value)
    assert _read_thread_cap() == expected


def test_read_thread_cap_bad_value_is_disabled(monkeypatch, caplog):
    """Non-integer input falls back to 0 (no cap) and logs a warning."""
    monkeypatch.setenv("MEMPAL_MAX_THREADS", "banana")
    with caplog.at_level("WARNING"):
        assert _read_thread_cap() == 0
    assert any("MEMPAL_MAX_THREADS" in r.message for r in caplog.records)


def test_read_thread_cap_negative_is_disabled(monkeypatch):
    monkeypatch.setenv("MEMPAL_MAX_THREADS", "-1")
    assert _read_thread_cap() == 0


def test_build_capped_embedder_zero_returns_none(_clear_embedder_cache):
    """n <= 0 → None (caller passes no embedding_function → chromadb defaults)."""
    assert _build_capped_embedder(0) is None
    assert _build_capped_embedder(-1) is None
    assert _CAPPED_EMBEDDER_CACHE == {}


def test_build_capped_embedder_caches_instance(_clear_embedder_cache):
    """Two calls with the same n return the same instance (one ONNX session)."""
    first = _build_capped_embedder(2)
    second = _build_capped_embedder(2)
    assert first is not None
    assert first is second


def test_build_capped_embedder_records_cap(_clear_embedder_cache):
    """Instance exposes its cap via ``_mempal_thread_cap`` for introspection."""
    embedder = _build_capped_embedder(3)
    assert embedder is not None
    assert embedder._mempal_thread_cap == 3


def test_build_capped_embedder_inherits_chroma_name(_clear_embedder_cache):
    """name() must match the parent so existing collections accept us."""
    from chromadb.utils import embedding_functions

    embedder = _build_capped_embedder(2)
    assert embedder is not None
    assert embedder.name() == embedding_functions.ONNXMiniLM_L6_V2.name()


def test_build_capped_embedder_applies_session_options(_clear_embedder_cache):
    """The ``model`` cached_property must build an ORT session with our cap.

    Monkey-patches ``self.ort`` on the embedder instance so we don't download
    the real 90 MB ONNX model; instead we capture the SessionOptions passed to
    ``InferenceSession`` and assert on them.
    """
    embedder = _build_capped_embedder(2)
    assert embedder is not None

    captured: dict = {}

    class _FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None
            self.log_severity_level = None

    class _FakeORT:
        SessionOptions = _FakeSessionOptions

        @staticmethod
        def InferenceSession(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return "fake-session"

        @staticmethod
        def get_available_providers():
            return ["CPUExecutionProvider"]

    embedder.ort = _FakeORT
    embedder._preferred_providers = None
    # Drop any previously-materialized cached_property so ``model`` re-runs.
    embedder.__dict__.pop("model", None)

    session = embedder.model
    assert session == "fake-session"
    so = captured["kwargs"]["sess_options"]
    assert so.intra_op_num_threads == 2
    assert so.inter_op_num_threads == 1
    assert so.log_severity_level == 3
    assert captured["kwargs"]["providers"] == ["CPUExecutionProvider"]


def test_get_collection_passes_embedder_and_hnsw_threads(tmp_path, monkeypatch):
    """When MEMPAL_MAX_THREADS is set, get_collection must pass both knobs.

    Uses a fake chromadb client that captures what get_or_create_collection
    is called with, so we don't need a real ONNX model or palace.
    """
    monkeypatch.setenv("MEMPAL_MAX_THREADS", "2")

    captured: dict = {}

    class _FakeClient:
        def get_or_create_collection(self, **kwargs):
            captured["create"] = kwargs
            return _FakeCollection()

        def get_collection(self, **kwargs):
            captured["get"] = kwargs
            return _FakeCollection()

    backend = ChromaBackend()
    # Short-circuit _client so we don't touch PersistentClient or the FS.
    monkeypatch.setattr(backend, "_client", lambda _path: _FakeClient())
    # Trick create=True past the path check by actually making the dir.
    palace = tmp_path / "palace"
    palace.mkdir()

    backend.get_collection(str(palace), "drawers", create=True)

    create_kwargs = captured["create"]
    assert create_kwargs["name"] == "drawers"
    meta = create_kwargs["metadata"]
    assert meta["hnsw:space"] == "cosine"
    assert meta["hnsw:num_threads"] == 2
    assert "embedding_function" in create_kwargs
    assert create_kwargs["embedding_function"]._mempal_thread_cap == 2


def test_get_collection_omits_embedder_when_cap_disabled(tmp_path, monkeypatch):
    """MEMPAL_MAX_THREADS=0 → no embedding_function passed, no hnsw:num_threads."""
    monkeypatch.setenv("MEMPAL_MAX_THREADS", "0")

    captured: dict = {}

    class _FakeClient:
        def get_or_create_collection(self, **kwargs):
            captured["create"] = kwargs
            return _FakeCollection()

    backend = ChromaBackend()
    monkeypatch.setattr(backend, "_client", lambda _path: _FakeClient())
    palace = tmp_path / "palace"
    palace.mkdir()

    backend.get_collection(str(palace), "drawers", create=True)

    create_kwargs = captured["create"]
    assert "embedding_function" not in create_kwargs
    assert "hnsw:num_threads" not in create_kwargs["metadata"]
    assert create_kwargs["metadata"]["hnsw:space"] == "cosine"


def test_get_collection_falls_back_on_embedding_identity_mismatch(tmp_path, monkeypatch, caplog):
    """Legacy palaces persisted the sentinel ``"default"`` embedder; our subclass
    reports ``"onnx_mini_lm_l6_v2"`` so chromadb raises ``ValueError``. The
    backend must retry without the embedder and log a warning so the user
    knows the cap isn't active for that palace.
    """
    monkeypatch.setenv("MEMPAL_MAX_THREADS", "2")

    calls: list[dict] = []

    class _FakeClient:
        def get_collection(self, **kwargs):
            calls.append(kwargs)
            # First attempt (with embedder) fails; second (without) succeeds.
            if "embedding_function" in kwargs:
                raise ValueError(
                    "Embedding function conflict: new: onnx_mini_lm_l6_v2 vs persisted: default"
                )
            return _FakeCollection()

    backend = ChromaBackend()
    monkeypatch.setattr(backend, "_client", lambda _path: _FakeClient())
    palace = tmp_path / "palace"
    palace.mkdir()

    with caplog.at_level("WARNING"):
        collection = backend.get_collection(str(palace), "drawers", create=False)

    assert isinstance(collection, ChromaCollection)
    # First call had embedder; second (fallback) didn't.
    assert len(calls) == 2
    assert "embedding_function" in calls[0]
    assert "embedding_function" not in calls[1]
    assert any("rejected capped embedder" in r.message.lower() for r in caplog.records)


def test_get_collection_reraises_unrelated_value_errors(tmp_path, monkeypatch):
    """Only identity-mismatch ValueErrors trigger fallback; others propagate."""
    monkeypatch.setenv("MEMPAL_MAX_THREADS", "2")

    class _FakeClient:
        def get_collection(self, **kwargs):
            raise ValueError("some unrelated boom")

    backend = ChromaBackend()
    monkeypatch.setattr(backend, "_client", lambda _path: _FakeClient())
    palace = tmp_path / "palace"
    palace.mkdir()

    with pytest.raises(ValueError, match="unrelated boom"):
        backend.get_collection(str(palace), "drawers", create=False)
