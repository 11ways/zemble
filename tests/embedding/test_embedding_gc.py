"""Behaviour journeys over the embedding cache's use stamps and its garbage collection."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import make_chunk
from tests.embedding.test_embedding_cache import CountingEmbedder
from zemble.cache import resolve_cache_folder
from zemble.chunking.capsule import embedding_text
from zemble.cli import _cli_main
from zemble.embedding.cache import (
    JOURNAL_SIZE_LIMIT_BYTES,
    STAMP_REFRESH_DAYS,
    STAMPS_SINCE_KEY,
    CachingEmbedder,
    EmbeddingCache,
    today,
)
from zemble.embedding.gc import MIN_GRACE_DAYS, collect_embeddings, collect_unused, collect_unused_daily
from zemble.embedding.keys import cache_key, text_hash
from zemble.embedding.server_cli import run_embed_server
from zemble.index.chunk_store import save_chunks
from zemble.types import Chunk

_FAMILY = "voyage:voyage-4-lite"
_DIMS = 256


def _index(
    cache_folder: Path, key: str, chunks: list[Chunk], embedder: str = f"{_FAMILY}@{_DIMS}", variant: str = "index"
) -> Path:
    """Save a minimal index (or, with an `overlay` variant, lane overlay) folder: chunk columns plus its embedder."""
    folder = cache_folder / key / variant
    save_chunks(folder / "chunks", chunks)
    (folder / "metadata.json").write_text(json.dumps({"root_path": "/nowhere", "embedder": embedder}))
    return folder


def _vector() -> np.ndarray:
    """A vector wide enough that sweeping rows visibly shrinks the file."""
    return np.ones(_DIMS, dtype=np.float32)


def _digests(path: Path) -> set[str]:
    """Every text hash a cache file holds."""
    connection = sqlite3.connect(path)
    try:
        return {row[0] for row in connection.execute("SELECT text_sha256 FROM embeddings")}
    finally:
        connection.close()


def _set(path: Path, sql: str, *params: object) -> None:
    """Run one write against a cache file, standing in for days that passed."""
    connection = sqlite3.connect(path)
    try:
        connection.execute(sql, params)
        connection.commit()
    finally:
        connection.close()


@pytest.fixture
def holder() -> Iterator[callable]:
    """Start processes that hold a file open, and stop them afterwards."""
    started: list[subprocess.Popen] = []

    def hold(path: Path) -> int:
        script = "import sys, time\nf = open(sys.argv[1], 'rb')\nprint('ready', flush=True)\ntime.sleep(120)\n"
        process = subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE, text=True)
        assert process.stdout is not None and process.stdout.readline().strip() == "ready"
        started.append(process)
        return process.pid

    yield hold
    for process in started:
        process.kill()
        process.wait()


def test_vectors_are_stamped_when_stored_and_when_served(tmp_path: Path) -> None:
    """A stored or served vector carries today's stamp, and the WAL has a size limit."""
    inner = CountingEmbedder(dimensions=8)
    embedder = CachingEmbedder(inner, "fake:counting", tmp_path)
    path = embedder.cache.path

    # 1. Storing a vector stamps it today, and the stamps record when they began.
    embedder.embed_documents(["alpha"])
    connection = sqlite3.connect(path)
    assert connection.execute("SELECT day FROM used").fetchall() == [(today(),)], "step 1: stamped on store"
    assert connection.execute("SELECT value FROM cache_meta WHERE key = ?", (STAMPS_SINCE_KEY,)).fetchone() == (
        str(today()),
    ), "step 1: the first day of stamps is recorded"
    connection.close()

    # 2. An old stamp moves to today when the vector is served from the cache again.
    _set(path, "UPDATE used SET day = ?", today() - 40)
    embedder.embed_documents(["alpha"])
    assert inner.document_batches == [["alpha"]], "step 2: served from the cache"
    connection = sqlite3.connect(path)
    assert connection.execute("SELECT day FROM used").fetchall() == [(today(),)], "step 2: re-stamped on use"
    connection.close()

    # 3. The cache's own connection truncates its WAL back to a bounded size.
    limit = embedder.cache._connection.execute("PRAGMA journal_size_limit").fetchone()[0]
    assert limit == JOURNAL_SIZE_LIMIT_BYTES, "step 3: journal_size_limit is set"


def test_stamping_writes_only_held_stale_stamps_in_small_transactions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`stamp_held` stamps any held width, an unknown hash never, a fresh stamp never, a few per transaction."""
    cache = EmbeddingCache(_FAMILY, tmp_path)
    narrow, wide, unknown = text_hash("narrow"), text_hash("wide"), text_hash("unknown")
    cache.put_many([(narrow, 8, np.ones(8, dtype=np.float32)), (wide, 16, np.ones(16, dtype=np.float32))])
    _set(cache.path, "UPDATE used SET day = ?", today() - 40)

    def days() -> dict[str, int]:
        connection = sqlite3.connect(cache.path)
        try:
            return dict(connection.execute("SELECT text_sha256, day FROM used").fetchall())
        finally:
            connection.close()

    # 1. A lookup stamps nothing.
    assert cache.covered([narrow, wide, unknown], 16) == {wide}
    assert days() == {narrow: today() - 40, wide: today() - 40}, "step 1: a lookup writes nothing"

    # 2. Held hashes are stamped at any width and counted, one per transaction here; an unknown one gets no row.
    monkeypatch.setattr("zemble.embedding.cache.STAMPS_PER_TRANSACTION", 1)
    transactions = []
    cache._connection.set_trace_callback(lambda sql: transactions.append(sql) if sql == "BEGIN IMMEDIATE" else None)
    assert cache.stamp_held([narrow, wide, unknown]) == 2
    assert days() == {narrow: today(), wide: today()}, "step 2: no row for an unknown hash"
    assert len(transactions) == 2, "step 2: one small write transaction per slice"
    cache._connection.set_trace_callback(None)

    # 3. A repeat while the stamp is fresh never asks for the writer: another connection holds it and nothing waits.
    other = sqlite3.connect(cache.path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    cache._connection.execute("PRAGMA busy_timeout = 50")
    try:
        assert cache.stamp_held([narrow, wide, unknown]) == 2, "step 3: no writer lock was needed"
        cache.touch([narrow])
    finally:
        other.execute("ROLLBACK")
        other.close()

    # 4. A stamp inside the refresh window is left alone by every stamping path; one past it is refreshed.
    _set(cache.path, "UPDATE used SET day = ? WHERE text_sha256 = ?", today() - 3, narrow)
    _set(cache.path, "UPDATE used SET day = ? WHERE text_sha256 = ?", today() - STAMP_REFRESH_DAYS - 1, wide)
    try:
        cache.stamp_held([narrow, wide])
        assert days() == {narrow: today() - 3, wide: today()}, "step 4: a report keeps today-3, refreshes today-8"
        _set(cache.path, "UPDATE used SET day = ? WHERE text_sha256 = ?", today() - STAMP_REFRESH_DAYS - 1, wide)
        cache.touch([narrow, wide])
        assert days() == {narrow: today() - 3, wide: today()}, "step 4: so does a served lookup"
        _set(cache.path, "UPDATE used SET day = ? WHERE text_sha256 = ?", today() - STAMP_REFRESH_DAYS - 1, wide)
        cache.put_many([(narrow, 8, np.ones(8, dtype=np.float32)), (wide, 16, np.ones(16, dtype=np.float32))])
        assert days() == {narrow: today() - 3, wide: today()}, "step 4: and storing again"
    finally:
        cache.close()


def test_a_grace_period_inside_the_refresh_window_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A vector in daily use can show a stamp REFRESH-1 days old, so no collection accepts a grace that short."""
    EmbeddingCache(_FAMILY, tmp_path / "data").close()
    for grace in (0, STAMP_REFRESH_DAYS):
        with pytest.raises(ValueError, match="grace period must be at least"):
            collect_unused(tmp_path / "data", grace_days=grace, dry_run=True)
        with pytest.raises(ValueError, match="grace period must be at least"):
            collect_embeddings(resolve_cache_folder(), grace_days=grace, dry_run=False)
    assert collect_unused(tmp_path / "data", grace_days=MIN_GRACE_DAYS, dry_run=True)[0].refused is None

    # Both command lines refuse it with a non-zero exit.
    monkeypatch.setattr(sys, "argv", ["zemble", "clear", "embeddings", "--grace-days", "3"])
    with pytest.raises(SystemExit) as refused:
        _cli_main()
    assert "at least" in str(refused.value.code), "the client gc names the minimum"
    args = argparse.Namespace(embed_server_action="gc", data_dir=tmp_path / "data", grace_days=3, dry_run=False)
    assert run_embed_server(args) == 1
    assert "at least" in capsys.readouterr().err


def test_a_collection_keeps_references_and_recent_use_and_sweeps_the_rest(tmp_path: Path, holder) -> None:
    """Referenced and recently used vectors survive; the rest is swept and the file shrinks."""
    cache_folder = tmp_path / "cache"
    kept_chunks = [make_chunk(f"def kept_{i}(): pass") for i in range(3)]
    _index(cache_folder, "a" * 64, kept_chunks)
    cache = EmbeddingCache(_FAMILY, cache_folder / "embeddings")
    path = cache.path
    referenced = {text_hash(embedding_text(chunk)) for chunk in kept_chunks}
    recent, stale, unstamped = text_hash("recent"), text_hash("stale"), text_hash("unstamped")
    padding = {text_hash(f"padding {i}") for i in range(400)}
    cache.put_many([(digest, _DIMS, _vector()) for digest in [*referenced, recent, stale, unstamped, *padding]])
    cache.close()
    # Days pass: stamps began long ago, `recent` was served yesterday, everything else last ages ago.
    _set(path, "UPDATE cache_meta SET value = ? WHERE key = ?", str(today() - 100), STAMPS_SINCE_KEY)
    _set(path, "UPDATE used SET day = ?", today() - 40)
    _set(path, "UPDATE used SET day = ? WHERE text_sha256 = ?", today() - 1, recent)
    _set(path, "DELETE FROM used WHERE text_sha256 = ?", unstamped)
    before = path.stat().st_size

    # 1. A dry run counts what would go and changes nothing.
    [report] = collect_embeddings(cache_folder, grace_days=14, dry_run=True)
    assert (report.rows, report.referenced, report.swept) == (406, 3, 402), "step 1: stale, unstamped and padding"
    assert report.swept_bytes > 402 * _DIMS * 4, "step 1: at least the vector bytes are counted"
    assert len(_digests(path)) == 406 and path.stat().st_size == before, "step 1: nothing was written"

    # 2. While another process has the file open a real run refuses.
    pid = holder(path)
    [refused] = collect_embeddings(cache_folder, grace_days=14, dry_run=False)
    assert refused.refused is not None and str(pid) in refused.refused, "step 2: refused, naming the holder"
    assert len(_digests(path)) == 406, "step 2: and nothing was swept"


def test_a_real_collection_sweeps_and_vacuums(tmp_path: Path) -> None:
    """The real run deletes exactly what the dry run counted, and VACUUM hands the space back."""
    cache_folder = tmp_path / "cache"
    kept_chunks = [make_chunk(f"def kept_{i}(): pass") for i in range(3)]
    _index(cache_folder, "a" * 64, kept_chunks)
    cache = EmbeddingCache(_FAMILY, cache_folder / "embeddings")
    path = cache.path
    referenced = {text_hash(embedding_text(chunk)) for chunk in kept_chunks}
    recent = text_hash("recent")
    padding = {text_hash(f"padding {i}") for i in range(400)}
    cache.put_many([(digest, _DIMS, _vector()) for digest in [*referenced, recent, *padding]])
    cache.close()
    _set(path, "UPDATE cache_meta SET value = ? WHERE key = ?", str(today() - 100), STAMPS_SINCE_KEY)
    _set(path, "UPDATE used SET day = ? WHERE text_sha256 != ?", today() - 40, recent)

    # 1. The sweep keeps the referenced and the recently used vectors only.
    [report] = collect_embeddings(cache_folder, grace_days=14, dry_run=False)
    assert report.refused is None and report.swept == 400, "step 1: the padding went"
    assert _digests(path) == referenced | {recent}, "step 1: exactly the referenced and recent ones stayed"
    connection = sqlite3.connect(path)
    assert connection.execute("SELECT COUNT(*) FROM used").fetchone()[0] == 4, "step 1: their stamps went too"
    connection.close()

    # 2. VACUUM returned the space, and the WAL was truncated.
    assert report.vacuumed and report.vacuum_short is None, "step 2: the disk had room for VACUUM"
    assert report.size_after is not None and report.size_after < report.size_before // 4, "step 2: the file shrank"
    wal = path.with_name(path.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0, "step 2: no WAL left over"


def test_a_sweep_that_finds_nothing_rewrites_nothing_and_runs_once_a_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clone report sweeps its base's mirror after every run: only one with something to hand back may cost."""
    cache = EmbeddingCache(_FAMILY, tmp_path)
    cache.put_many([(text_hash(f"body {i}"), _DIMS, _vector()) for i in range(50)])
    cache.close()
    _set(cache.path, "UPDATE cache_meta SET value = ? WHERE key = ?", str(today() - 100), STAMPS_SINCE_KEY)

    # 1. A sweep with nothing to delete does not VACUUM: that would only copy the whole file twice.
    [nothing] = collect_unused(tmp_path, grace_days=MIN_GRACE_DAYS, dry_run=False)
    assert (nothing.refused, nothing.swept, nothing.vacuumed) == (None, 0, False), "step 1: swept, nothing rewritten"

    # 2. The daily sweep runs for real once, then not again that day.
    [first] = collect_unused_daily(tmp_path, grace_days=MIN_GRACE_DAYS)
    assert first.refused is None, "step 2: the first of the day sweeps"
    assert collect_unused_daily(tmp_path, grace_days=MIN_GRACE_DAYS) == [], "step 2: the second does nothing"

    # 3. Another grace period, or another day, is another sweep; what went unused meanwhile goes with it.
    assert collect_unused_daily(tmp_path, grace_days=MIN_GRACE_DAYS + 1), "step 3: a different question"
    monkeypatch.setattr("zemble.embedding.gc.today", lambda: today() + MIN_GRACE_DAYS + 1)
    [later] = collect_unused_daily(tmp_path, grace_days=MIN_GRACE_DAYS)
    assert (later.swept, later.vacuumed) == (50, True), "step 3: days later the unused vectors go, and their space"


def test_a_disk_without_room_for_vacuum_keeps_the_sweep_and_skips_vacuum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Short of space for VACUUM's copy, the deletes still commit, the WAL is checkpointed, and both outputs say why."""
    cache_folder = resolve_cache_folder()
    _index(cache_folder, "a" * 64, [make_chunk("def kept(): pass")])
    cache = EmbeddingCache(_FAMILY, cache_folder / "embeddings")
    path = cache.path
    cache.put_many([(text_hash(f"padding {i}"), _DIMS, _vector()) for i in range(200)])
    cache.close()
    _set(path, "UPDATE used SET day = ?", today() - 40)
    # The temp database lands beside the file, so both of VACUUM's copies are needed on one disk.
    monkeypatch.setenv("SQLITE_TMPDIR", str(path.parent))
    free = {"bytes": 10**12}
    monkeypatch.setattr("zemble.embedding.gc.shutil.disk_usage", lambda place: SimpleNamespace(free=free["bytes"]))

    # 1. With room, a dry run reports the free pages the file already has and no VACUUM note.
    [dry] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=True)
    assert dry.vacuum_short is None and dry.free_page_bytes >= 0, "step 1: room enough"

    # 2. With a few bytes free, the dry run predicts the skip and both copies are counted on the one disk.
    free["bytes"] = 1000
    [dry] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=True)
    assert dry.vacuum_short is not None and dry.vacuum_short.where == path.parent, "step 2: the skip is predicted"
    monkeypatch.setattr(sys, "argv", ["zemble", "clear", "embeddings", "--dry-run", "--grace-days", "8"])
    _cli_main()
    out = capsys.readouterr().out
    assert "VACUUM would be skipped: needs ~" in out and "free pages new vectors fill" in out, out

    # 3. A real run deletes and checkpoints, skips VACUUM, and says so.
    monkeypatch.setattr(sys, "argv", ["zemble", "clear", "embeddings", "--grace-days", "8"])
    _cli_main()
    out = capsys.readouterr().out
    assert "VACUUM skipped: needs ~" in out and "freed pages are reused by new vectors" in out, out
    assert _digests(path) == set(), "step 3: the sweep committed"
    wal = path.with_name(path.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0, "step 3: the WAL was checkpointed"
    connection = sqlite3.connect(path)
    freelist, page_size, page_count = (
        connection.execute(f"PRAGMA {name}").fetchone()[0] for name in ("freelist_count", "page_size", "page_count")
    )
    connection.close()
    assert freelist * page_size > 200 * _DIMS * 4 * 0.9, "step 3: the swept pages stay as free pages, unvacuumed"

    # 4. The estimate is the live pages, free ones aside, with a margin, once per copy on the one disk.
    [last] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=False)
    assert last.vacuum_short is not None
    assert last.vacuum_short.needed == 2 * int((page_count - freelist) * page_size * 1.1), "step 4"


def test_an_overlay_keeps_its_own_chunks_vectors(tmp_path: Path) -> None:
    """A lane overlay's saved chunk store references vectors like an index of its own."""
    cache_folder = tmp_path / "cache"
    _index(cache_folder, "a" * 64, [make_chunk("def base(): pass")])
    _index(cache_folder, "b" * 64, [make_chunk("def lane_only(): pass")], variant="overlay-code-docs")
    cache = EmbeddingCache(_FAMILY, cache_folder / "embeddings")
    lane_only = text_hash(embedding_text(make_chunk("def lane_only(): pass")))
    cache.put_many([(lane_only, _DIMS, _vector()), (text_hash("dead"), _DIMS, _vector())])
    cache.close()
    _set(cache.path, "UPDATE used SET day = ?", today() - 40)
    [report] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=False)
    assert (report.indexes, report.swept) == (2, 1), "the overlay counts as a user of the family"
    assert _digests(report.path) == {lane_only}, "and its chunk's vector is kept"


def test_a_collection_moves_an_old_whole_text_key_to_its_path_free_key_first(tmp_path: Path) -> None:
    """A vector an index saved before path-free keys references survives under its key; the stale old row goes."""
    cache_folder = tmp_path / "cache"
    chunk = replace(make_chunk("def moved(): pass"), context="repo/src/module.py repo src module py | def moved")
    _index(cache_folder, "a" * 64, [chunk])
    text = embedding_text(chunk)
    cache = EmbeddingCache(_FAMILY, cache_folder / "embeddings")
    cache.put_many([(text_hash(text), _DIMS, _vector())])
    cache.close()
    _set(cache.path, "UPDATE used SET day = ?", today() - 40)

    # 1. A dry run writes nothing.
    [dry] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=True)
    assert dry.rekeyed == 0 and _digests(cache.path) == {text_hash(text)}, "step 1"

    # 2. A real run copies the vector to the key the index now references, then sweeps the stale old row.
    [report] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=False)
    assert (report.rekeyed, report.referenced, report.swept) == (1, 1, 1), "step 2"
    assert _digests(cache.path) == {cache_key(text)}, "step 2: the vector lives on under its path-free key"

    # 3. Again: nothing left to copy or sweep.
    [again] = collect_embeddings(cache_folder, grace_days=MIN_GRACE_DAYS, dry_run=False)
    assert (again.rekeyed, again.swept) == (0, 0), "step 3"


def test_an_unrecorded_age_fails_closed(tmp_path: Path) -> None:
    """Vectors stored before stamps existed count as used the day stamps began, so a fresh upgrade sweeps nothing."""
    cache_folder = tmp_path / "cache"
    _index(cache_folder, "a" * 64, [make_chunk("def kept(): pass")])
    path = cache_folder / "embeddings" / "voyage-voyage-4-lite.sqlite"
    path.parent.mkdir(parents=True)
    # 1. A file as an older zemble left it: vectors, no stamp tables at all.
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE embeddings (text_sha256 TEXT, dims INTEGER, vec BLOB, PRIMARY KEY (text_sha256, dims))")
    old.executemany(
        "INSERT INTO embeddings VALUES (?, ?, ?)",
        [(text_hash(f"old {i}"), _DIMS, _vector().tobytes()) for i in range(5)],
    )
    old.commit()
    old.close()

    # 2. A dry run over it counts every unstamped vector as used today.
    [dry] = collect_embeddings(cache_folder, grace_days=14, dry_run=True)
    assert (dry.swept, dry.stamps_since) == (0, None), "step 2: nothing old enough to prove unused"

    # 3. A real run opens it with stamps from today: still nothing goes, and no grace short enough to sweep
    #    vectors in use is accepted.
    [real] = collect_embeddings(cache_folder, grace_days=14, dry_run=False)
    assert (real.swept, real.stamps_since) == (0, today()), "step 3: stamps began today"
    with pytest.raises(ValueError):
        collect_embeddings(cache_folder, grace_days=0, dry_run=False)

    # 4. Once the stamps began long enough ago, the unstamped, unreferenced ones go.
    _set(path, "UPDATE cache_meta SET value = ? WHERE key = ?", str(today() - 100), STAMPS_SINCE_KEY)
    [aged] = collect_embeddings(cache_folder, grace_days=14, dry_run=False)
    assert aged.swept == 5 and _digests(path) == set(), "step 4: the unreferenced ones go"


def test_collection_leaves_unused_files_and_refuses_an_unreadable_index(tmp_path: Path) -> None:
    """A file no index uses is left to `clear orphans`, and an index it cannot read stops its family's sweep."""
    cache_folder = tmp_path / "cache"
    EmbeddingCache("voyage:voyage-code-4", cache_folder / "embeddings").close()
    folder = _index(cache_folder, "b" * 64, [make_chunk("def kept(): pass")])
    EmbeddingCache(_FAMILY, cache_folder / "embeddings").close()
    (folder / "chunks" / "chunks.json").write_text("not json")

    reports = {report.path.name: report for report in collect_embeddings(cache_folder, grace_days=14, dry_run=False)}
    assert "clear orphans" in (reports["voyage-voyage-code-4.sqlite"].refused or ""), "an unused file is not swept"
    assert "unreadable" in (reports["voyage-voyage-4-lite.sqlite"].refused or ""), "an unreadable index refuses"


def test_clear_embeddings_on_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`zemble clear embeddings` reports a dry run in sizes and dates, then sweeps for real."""
    cache_folder = resolve_cache_folder()
    _index(cache_folder, "a" * 64, [make_chunk("def kept(): pass")])
    cache = EmbeddingCache(_FAMILY, cache_folder / "embeddings")
    cache.put_many([(text_hash(f"padding {i}"), _DIMS, _vector()) for i in range(50)])
    cache.close()
    _set(cache.path, "UPDATE used SET day = ?", today() - 40)

    # 1. The dry run names the counts, the grace period and what it would free, and sweeps nothing.
    monkeypatch.setattr(sys, "argv", ["zemble", "clear", "embeddings", "--dry-run", "--grace-days", "8"])
    _cli_main()
    out = capsys.readouterr().out
    assert "50 unreferenced; 50 of those last used on" in out and "would free about" in out, out
    assert len(_digests(cache.path)) == 50, "step 1: nothing swept"

    # 2. The real run sweeps them and reports the size it went from and to.
    monkeypatch.setattr(sys, "argv", ["zemble", "clear", "embeddings", "--grace-days", "8"])
    _cli_main()
    out = capsys.readouterr().out
    assert " -> " in out and _digests(cache.path) == set(), out

    # 3. --dry-run is refused where it would mean nothing.
    monkeypatch.setattr(sys, "argv", ["zemble", "clear", "index", "--dry-run"])
    with pytest.raises(SystemExit):
        _cli_main()
