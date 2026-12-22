"""Garbage collection of the shared embedding cache: keep what an index references or what was used lately."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from zemble.chunking.capsule import embedding_text
from zemble.embedding.cache import STAMP_REFRESH_DAYS, connect_cache, family_slug, rekey_rows, stamps_since, today
from zemble.embedding.keys import cache_key, text_hash
from zemble.embedding.registry import cached_family
from zemble.index.chunk_store import load_chunks
from zemble.openfiles import holders

#: Days a vector stays after its last use even when no saved index references it. It covers
#: what only ever lived in memory: benchmark variants, `dupes --kind logic` bodies, a build
#: whose index is not saved yet.
DEFAULT_GRACE_DAYS = 14
#: The shortest grace period a collection accepts: a vector in daily use can show a stamp up to
#: `STAMP_REFRESH_DAYS - 1` days old, so a grace no longer than the refresh window would sweep it.
MIN_GRACE_DAYS = STAMP_REFRESH_DAYS + 1


def require_grace(grace_days: int) -> None:
    """Refuse a grace period a fresh-but-unrewritten stamp could fall outside of.

    :raises ValueError: If `grace_days` is not longer than the stamp refresh window.
    """
    if grace_days < MIN_GRACE_DAYS:
        raise ValueError(
            f"a grace period of {grace_days} day(s) could sweep vectors in daily use: a stamp is only rewritten "
            f"once it is {STAMP_REFRESH_DAYS} days old, so the grace period must be at least {MIN_GRACE_DAYS} days"
        )


#: Rough per-row cost of the key, the row header and the `used` stamp beside the vector bytes.
_ROW_OVERHEAD_BYTES = 100

#: Head room VACUUM gets on top of its estimate before it is run on a nearly full disk.
_VACUUM_MARGIN = 1.1


@dataclass(frozen=True)
class VacuumRoom:
    """Space a VACUUM needs on one filesystem against what is free there."""

    needed: int
    free: int
    where: Path


@dataclass
class EmbeddingSweep:
    """What a collection found, or did, in one embedder family's cache file."""

    path: Path
    rows: int = 0
    referenced: int = 0
    #: Referenced vectors held only under an older whole-text key, copied to their path-free key before the sweep.
    rekeyed: int = 0
    swept: int = 0
    swept_bytes: int = 0
    #: Free pages and WAL bytes a VACUUM and a truncating checkpoint return, swept rows aside.
    slack_bytes: int = 0
    size_before: int = 0
    size_after: int | None = None
    stamps_since: int | None = None
    #: The newest day of last use that is still swept.
    cutoff_day: int = 0
    indexes: int = 0
    refused: str | None = None
    holders: list[int] = field(default_factory=list)
    #: Bytes of free pages the file already holds; new vectors reuse them without growing it.
    free_page_bytes: int = 0
    #: Set when the disk cannot hold a VACUUM: a real run then skipped it, a dry run would.
    vacuum_short: VacuumRoom | None = None
    vacuumed: bool = False


def vacuum_note(report: EmbeddingSweep, *, dry_run: bool) -> str | None:
    """Render why a sweep did not, or would not, VACUUM; None when the disk holds it."""
    from zemble.index.scope import megabytes

    short = report.vacuum_short
    if short is None:
        return None
    verb = "would be skipped" if dry_run else "skipped"
    return (
        f"VACUUM {verb}: needs ~{megabytes(short.needed)} on {short.where}, {megabytes(short.free)} free; "
        "freed pages are reused by new vectors"
    )


def day_text(day: int) -> str:
    """Render a use-stamp day number as an ISO date."""
    return (date(1970, 1, 1) + timedelta(days=day)).isoformat()


def file_size(path: Path) -> int:
    """Return the bytes a sqlite file and its WAL take, zero for what is missing."""
    total = 0
    for candidate in (path, path.with_name(path.name + "-wal")):
        try:
            total += candidate.stat().st_size
        except FileNotFoundError:
            pass
    return total


def last_activity(path: Path) -> float:
    """Return when a cache file was last written to or served from, as far as the disk records it.

    An empty WAL is ignored: sqlite truncates it on every open and close, so its time dates an
    open, not a write. A served vector leaves only its `used` stamp, a day, read as that day's start.
    Call it only on a file no process holds: it opens the file read-only.

    :return: A POSIX timestamp.
    """
    times = [path.stat().st_mtime]
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size > 0:
        times.append(wal.stat().st_mtime)
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            if _has_table(connection, "used"):
                day = connection.execute("SELECT MAX(day) FROM used").fetchone()[0]
                if day is not None:
                    times.append(float(day) * 86400)
        finally:
            connection.close()
    except sqlite3.Error:
        pass
    return max(times)


def saved_indexes(cache_folder: Path) -> Iterator[tuple[str, Path]]:
    """Yield the embedder spec and folder of every saved index and lane overlay with its own chunk store."""
    for metadata_path in sorted(
        [*cache_folder.glob("*/index*/metadata.json"), *cache_folder.glob("*/overlay*/metadata.json")]
    ):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        embedder = metadata.get("embedder") if isinstance(metadata, dict) else None
        if isinstance(embedder, str):
            yield embedder, metadata_path.parent


def indexes_by_family(cache_folder: Path) -> dict[str, list[Path]]:
    """Group every saved index and overlay folder by the slug of the embedding-cache file its embedder reads.

    :return: Cache-file slug to index folders; an index whose embedder is never cached is absent.
    """
    grouped: dict[str, list[Path]] = {}
    for embedder, folder in saved_indexes(cache_folder):
        family = cached_family(embedder)
        if family is not None:
            grouped.setdefault(family_slug(family), []).append(folder)
    return grouped


def index_keys(folder: Path) -> Iterator[tuple[str, str]]:
    """Yield the whole-text hash and the cache key of every chunk one saved index embedded, once per chunk.

    Both are recomputed from the stored chunk exactly as a build computes them (`embedding_text`,
    then `text_hash` and `cache_key`), so the two can never disagree, and an index saved before keys
    left the path out reads the same: no key is stored in it, so it needs no rebuild.

    :raises OSError, ValueError: If the index cannot be read.
    """
    for chunk in load_chunks(folder / "chunks"):
        text = embedding_text(chunk)
        yield text_hash(text), cache_key(text)


@dataclass
class References:
    """The cache keys some saved indexes reference, and the older whole-text key of each that has one."""

    keys: set[str] = field(default_factory=set)
    #: Whole-text hash to cache key, for every chunk whose two differ.
    legacy: dict[str, str] = field(default_factory=dict)


def referenced_keys(index_folders: Iterable[Path]) -> References:
    """Return the cache key, and legacy key, of every chunk any of these indexes embedded.

    :raises OSError, ValueError: If an index cannot be read; a collection then refuses, because a
        reference it cannot see would be swept.
    """
    references = References()
    for folder in index_folders:
        for digest, key in index_keys(folder):
            references.keys.add(key)
            if digest != key:
                references.legacy[digest] = key
    return references


def collect_embeddings(cache_folder: Path, *, grace_days: int, dry_run: bool) -> list[EmbeddingSweep]:
    """Sweep every embedding-cache file of the vectors no index references and nobody used lately, then VACUUM.

    A file no index uses at all is left alone here: deleting it whole is `zemble clear orphans`'s
    job. A file another process holds open is refused, because VACUUM needs it to itself and a
    process mid-build would buy back what was swept.

    :param cache_folder: The zemble cache folder.
    :param grace_days: Keep an unreferenced vector used (stored or served) within this many days.
    :raises ValueError: If the grace period is not longer than the stamp refresh window.
    :param dry_run: Report what would go, writing nothing.
    :return: One report per cache file, in name order.
    """
    require_grace(grace_days)
    directory = cache_folder / "embeddings"
    users = indexes_by_family(cache_folder)
    reports: list[EmbeddingSweep] = []
    for path in sorted(directory.glob("*.sqlite")) if directory.is_dir() else []:
        report = EmbeddingSweep(path=path, size_before=file_size(path), cutoff_day=today() - grace_days)
        reports.append(report)
        folders = users.get(path.stem, [])
        report.indexes = len(folders)
        if not folders:
            report.refused = "no index uses this embedder; `zemble clear orphans` removes the whole file"
            continue
        found = holders(path, exclude_self=True)
        if found is None:
            report.refused = "cannot tell which processes have it open (no /proc)"
            continue
        report.holders = found
        if found and not dry_run:
            report.refused = f"held open by pid {', '.join(map(str, found))}; stop them (`zemble daemon stop`) first"
            continue
        try:
            marked = referenced_keys(folders)
        except (OSError, ValueError) as exc:
            report.refused = f"an index of this embedder is unreadable ({exc}); nothing swept"
            continue
        _sweep_file(report, marked.keys, dry_run=dry_run, legacy=marked.legacy)
    return reports


#: `cache_meta` key: the day and grace period of the last real sweep of a file no index references.
_SWEPT_KEY = "swept"


def _swept_today(path: Path, grace_days: int) -> bool:
    """Whether a file was already swept today with this grace period."""
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT value FROM cache_meta WHERE key = ?", (_SWEPT_KEY,)).fetchone()
    except sqlite3.OperationalError:
        return False
    finally:
        connection.close()
    return row is not None and row[0] == _sweep_mark(grace_days)


def _sweep_mark(grace_days: int) -> str:
    """What a sweep of today with this grace period leaves in a file."""
    return f"{today()}/{grace_days}"


def collect_unused_daily(directory: Path, *, grace_days: int) -> list[EmbeddingSweep]:
    """Run :func:`collect_unused` for real, at most once a day per folder.

    Use stamps count days, so whatever the first sweep of a day kept, a later one that day keeps too: a clone
    report that swept on every run read and rewrote its whole 893 MB mirror to find nothing (4.2 of 11 s,
    2026-12-22). A refused sweep leaves no mark and is tried again.

    :param directory: The folder holding the per-family sqlite files.
    :param grace_days: Keep a vector stored or served within this many days.
    :return: One report per cache file, or nothing when every file was swept today.
    """
    paths = sorted(directory.glob("*.sqlite")) if directory.is_dir() else []
    if all(_swept_today(path, grace_days) for path in paths):
        return []
    reports = collect_unused(directory, grace_days=grace_days, dry_run=False)
    for report in reports:
        if report.refused is None:
            connection = connect_cache(report.path)
            try:
                connection.execute(
                    "INSERT OR REPLACE INTO cache_meta (key, value) VALUES (?, ?)",
                    (_SWEPT_KEY, _sweep_mark(grace_days)),
                )
            finally:
                connection.close()
    return reports


def collect_unused(directory: Path, *, grace_days: int, dry_run: bool) -> list[EmbeddingSweep]:
    """Sweep the vectors nobody used within the grace period, for a cache no saved index references.

    The embedding server's files are such a cache: its clients' indexes live on other machines,
    so the use stamps it writes on every serve are the only evidence of what is still wanted.

    :param directory: The folder holding the per-family sqlite files.
    :param grace_days: Keep a vector stored or served within this many days.
    :raises ValueError: If the grace period is not longer than the stamp refresh window.
    :param dry_run: Report what would go, writing nothing.
    :return: One report per cache file, in name order.
    """
    require_grace(grace_days)
    reports: list[EmbeddingSweep] = []
    for path in sorted(directory.glob("*.sqlite")) if directory.is_dir() else []:
        report = EmbeddingSweep(path=path, size_before=file_size(path), cutoff_day=today() - grace_days)
        reports.append(report)
        found = holders(path, exclude_self=True)
        if found is None:
            report.refused = "cannot tell which processes have it open (no /proc)"
            continue
        report.holders = found
        if found and not dry_run:
            report.refused = f"held open by pid {', '.join(map(str, found))}; stop the embedding server first"
            continue
        _sweep_file(report, set(), dry_run=dry_run)
    return reports


def _sweep_file(
    report: EmbeddingSweep, marked: set[str], *, dry_run: bool, legacy: dict[str, str] | None = None
) -> None:
    """Count, and unless dry, delete the rows of one file that are neither marked nor recent, then VACUUM any free page.

    A real run first copies each marked key held only under its `legacy` key to the key, so the
    sweep can age the old row out without losing the vector.
    """
    if dry_run:
        connection = sqlite3.connect(f"{report.path.resolve().as_uri()}?mode=ro", uri=True)
    else:
        connection = connect_cache(report.path)
    try:
        if not dry_run:
            # Select doomed rows under the same writer lease that deletes them.
            connection.execute("BEGIN IMMEDIATE")
            report.rekeyed = len(rekey_rows(connection, (legacy or {}).items()))
        has_stamps = _has_table(connection, "used")
        # A vector stored before stamps existed counts as used the day they began, never as
        # unused forever: an age nobody recorded fails closed.
        report.stamps_since = stamps_since(connection) if has_stamps else None
        unstamped_day = report.stamps_since if report.stamps_since is not None else today()
        connection.execute("CREATE TEMP TABLE keep (digest TEXT PRIMARY KEY) WITHOUT ROWID")
        connection.executemany("INSERT OR IGNORE INTO keep (digest) VALUES (?)", ((digest,) for digest in marked))
        last_used = "COALESCE(u.day, :unstamped)" if has_stamps else ":unstamped"
        stamp_join = "LEFT JOIN used u ON u.text_sha256 = e.text_sha256" if has_stamps else ""
        connection.execute(
            f"""
            CREATE TEMP TABLE doomed AS
            SELECT e.rowid AS rid, length(e.vec) AS size FROM embeddings e
            LEFT JOIN keep k ON k.digest = e.text_sha256
            {stamp_join}
            WHERE k.digest IS NULL AND {last_used} <= :cutoff
            """,  # noqa: S608 - both fragments are fixed strings chosen above
            {"unstamped": unstamped_day, "cutoff": report.cutoff_day},
        )
        report.rows = connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        report.referenced = connection.execute(
            "SELECT COUNT(*) FROM embeddings e JOIN keep k ON k.digest = e.text_sha256"
        ).fetchone()[0]
        count, size = connection.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM doomed").fetchone()
        report.swept = count
        report.swept_bytes = size + count * _ROW_OVERHEAD_BYTES
        pages = connection.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        wal = report.path.with_name(report.path.name + "-wal")
        report.free_page_bytes = pages * page_size
        report.slack_bytes = report.free_page_bytes + (wal.stat().st_size if wal.exists() else 0)
        temp_in_memory = connection.execute("PRAGMA temp_store").fetchone()[0] == 2
        if dry_run:
            live = _live_bytes(connection) - report.swept_bytes
            report.vacuum_short = _vacuum_shortfall(report.path, max(live, 0), temp_in_memory)
            return
        connection.execute("DELETE FROM embeddings WHERE rowid IN (SELECT rid FROM doomed)")
        connection.execute("DELETE FROM used WHERE text_sha256 NOT IN (SELECT text_sha256 FROM embeddings)")
        connection.commit()
        connection.execute("DROP TABLE doomed")
        connection.execute("DROP TABLE keep")
        report.vacuum_short = _vacuum_shortfall(report.path, _live_bytes(connection), temp_in_memory)
        # Without a free page there is nothing to hand back, and VACUUM would only copy the file twice.
        if report.vacuum_short is None and connection.execute("PRAGMA freelist_count").fetchone()[0]:
            connection.execute("VACUUM")
            report.vacuumed = True
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()
    report.size_after = file_size(report.path)


def _live_bytes(connection: sqlite3.Connection) -> int:
    """Return the bytes of the pages a database uses, free pages aside."""
    page_count = connection.execute("PRAGMA page_count").fetchone()[0]
    free = connection.execute("PRAGMA freelist_count").fetchone()[0]
    page_size = connection.execute("PRAGMA page_size").fetchone()[0]
    return int((page_count - free) * page_size)


def _sqlite_temp_dir() -> Path:
    """Return the folder sqlite puts a temp database in on unix, searched in sqlite's own order."""
    candidates = [os.environ.get("SQLITE_TMPDIR"), os.environ.get("TMPDIR"), "/var/tmp", "/usr/tmp", "/tmp"]
    for candidate in candidates:
        if candidate and os.path.isdir(candidate) and os.access(candidate, os.W_OK | os.X_OK):
            return Path(candidate)
    return Path.cwd()


def _vacuum_shortfall(path: Path, live_bytes: int, temp_in_memory: bool) -> VacuumRoom | None:
    """Return where a VACUUM of a database with this many live bytes would run out of disk, or None.

    In WAL mode VACUUM first copies the live pages into a temp database, then writes every page of
    the rebuilt file into the WAL; the main file only shrinks at the checkpoint after it. So it needs
    about the live size beside the file and the live size again in the temp folder.
    """
    needed_each = int(live_bytes * _VACUUM_MARGIN)
    places = [path.parent] if temp_in_memory else [path.parent, _sqlite_temp_dir()]
    by_device: dict[int, VacuumRoom] = {}
    for place in places:
        device = place.stat().st_dev
        known = by_device.get(device)
        if known is None:
            by_device[device] = VacuumRoom(needed_each, shutil.disk_usage(place).free, place)
        else:
            by_device[device] = VacuumRoom(known.needed + needed_each, known.free, known.where)
    for room in by_device.values():
        if room.needed > room.free:
            return room
    return None


def _has_table(connection: sqlite3.Connection, name: str) -> bool:
    """Return whether the main database of a connection has a table."""
    row = connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
    return row is not None
