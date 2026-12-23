"""The per-root unit index a focused scan reads: every file's unit hashes and bodies, keyed by content.

A focused run (`zemble dupes --focus`) compares a handful of files against the whole workspace,
so it needs every OTHER file's units without parsing them again. Statement windows dominate a
workspace's units (1.76M units, 57k bodies on the javaweb workspace, 2026-10-09) and pickled they
cost 1.4 GB and 17 s to load, so a row keeps only what the comparison reads: both stream hashes of
every unit, and the whole-body units (with their text) that logic mode embeds and checks. A file
whose hashes meet a focus hash is parsed again for its full units.

AIDEV-NOTE: a row is valid for exactly one file content AND one extraction: the signature folds in
the extraction options, the source of every module that decides a unit, and the grammar package
versions, so an edited extractor or a grammar upgrade can never serve units it would not produce.

AIDEV-NOTE: each version of that code has an index file of its own, so what an upgrade leaves behind goes with an
unlink. In one shared file its rows (450 MB per version on the zenit workspace, as much again in its lanes) only became
free pages, six versions grew it to 2.4 GB in a day, and the VACUUM that would shrink it needs that much disk again
(2026-12-23, a quota that crashed servers).
"""

from __future__ import annotations

import functools
import hashlib
import json
import pickle
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TypeVar

from zemble.dedup.model import LostDeclaration, Unit
from zemble.dedup.units import FileUnits
from zemble.embedding.cache import today
from zemble.openfiles import held_open

#: What every index file inside a root's cache folder is called, whatever version of the code wrote it.
_INDEX_FILE_GLOB = "dupes-units*.sqlite"
#: The folder, beside the index, holding the local mirror of the body vectors logic mode reads.
VECTOR_FOLDER_NAME = "dupes-vectors"
#: Bytes one unit's hashes take in a row: the exact and the alpha-renamed digest, 16 bytes each.
HASH_BYTES = 32
#: Packages whose version decides what a grammar parses a file into.
_GRAMMAR_PACKAGES = ("tree-sitter", "semble-grammars")
#: Days the rows of an extraction nobody ran (other options, another version of the code) are kept.
UNUSED_SIGNATURE_DAYS = 7
#: Seconds a writer waits for another process's transaction.
_BUSY_TIMEOUT_SECONDS = 30.0
#: What one read of matching rows answers per path: a whole row, or only its digest.
_Read = TypeVar("_Read")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT NOT NULL,
    signature TEXT NOT NULL,
    digest TEXT NOT NULL,
    failed INTEGER NOT NULL,
    hashes BLOB NOT NULL,
    bodies BLOB NOT NULL,
    lost BLOB,
    PRIMARY KEY (path, signature)
);
CREATE TABLE IF NOT EXISTS signatures (signature TEXT PRIMARY KEY, day INTEGER NOT NULL);
"""


@dataclass(frozen=True, slots=True)
class FileRow:
    """What the index holds for one file: its content digest, unit hashes and whole-body units."""

    path: str
    digest: str
    failed: bool
    #: `HASH_BYTES` per unit, in extraction order: exact digest then alpha-renamed digest.
    hashes: bytes = b""
    bodies: tuple[Unit, ...] = ()
    #: The members the file's parse lost, nearly always none.
    lost: tuple[LostDeclaration, ...] = ()

    @property
    def unit_count(self) -> int:
        """How many units (bodies and windows) the file produced."""
        return len(self.hashes) // HASH_BYTES

    @classmethod
    def of(cls, path: str, digest: str, extracted: FileUnits | None) -> FileRow:
        """Build the row of one extracted file; None means the extraction failed."""
        if extracted is None:
            return cls(path=path, digest=digest, failed=True)
        units = extracted.units
        hashes = b"".join(bytes.fromhex(unit.exact_hash) + bytes.fromhex(unit.renamed_hash) for unit in units)
        return cls(
            path=path,
            digest=digest,
            failed=False,
            hashes=hashes,
            bodies=tuple(unit for unit in units if unit.is_body),
            lost=tuple(extracted.lost),
        )


@functools.cache
def _code_fingerprint() -> str:
    """Hash the dedup and language modules plus the grammar package versions, once per process."""
    package = Path(__file__).resolve().parent.parent
    sources = sorted(
        [*(package / "dedup").rglob("*.py"), *(package / "languages").rglob("*.py")],
        key=lambda path: path.as_posix(),
    )
    digest = hashlib.blake2b(digest_size=16)
    for source in sources:
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes())
    for name in _GRAMMAR_PACKAGES:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = "absent"
        digest.update(f"{name}={version}".encode())
    return digest.hexdigest()


def extraction_signature(extract_options: Mapping[str, object]) -> str:
    """The key part naming one extraction: its options plus the code that runs it.

    :param extract_options: The keyword arguments `extract_units` is called with.
    :return: A short hex digest.
    """
    payload = json.dumps(dict(extract_options), sort_keys=True) + _code_fingerprint()
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()


def index_file_name() -> str:
    """Return the name of the index file this version of the code reads and writes."""
    return f"dupes-units-{_code_fingerprint()[:12]}.sqlite"


def retired_index_files(folder: Path) -> list[Path]:
    """Return the index files in a root's cache folder that this version of the code never reads.

    :param folder: The root's cache folder.
    :return: Every other version's database, each followed by the `-wal` and `-shm` sqlite left beside it.
    """
    others = sorted(path for path in folder.glob(_INDEX_FILE_GLOB) if path.name != index_file_name())
    return [file for path in others for file in _with_sidecars(path) if file.exists()]


def _with_sidecars(path: Path) -> list[Path]:
    """Return a sqlite file and the files sqlite keeps beside it."""
    return [path, *(path.with_name(path.name + suffix) for suffix in ("-wal", "-shm"))]


def _drop_unused_versions(folder: Path) -> None:
    """Delete the index files of versions nobody ran for `UNUSED_SIGNATURE_DAYS`, unless a process holds one open."""
    oldest = time.time() - UNUSED_SIGNATURE_DAYS * 86400
    for path in retired_index_files(folder):
        try:
            unused = path.suffix == ".sqlite" and path.stat().st_mtime < oldest
        except FileNotFoundError:
            continue  # another process deleted it since the listing
        if unused and not held_open(path):
            for file in _with_sidecars(path):
                file.unlink(missing_ok=True)


def content_digest(data: bytes) -> str:
    """The digest a row is valid for."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def root_cache_folder(root: Path) -> Path:
    """The cache folder of a root: the one its search index and graph live in, gone with the root."""
    from zemble.cache import cache_key, resolve_cache_folder

    return resolve_cache_folder() / cache_key(str(root))


def lane_base(root: Path) -> Path | None:
    """Return the base workspace whose dupes caches a lane root reads and fills, or None for a root that is no lane.

    AIDEV-NOTE: a lane root's base is its base whether or not a scan of the base itself ever ran. Requiring the base's
    own index made every lane of a base nobody scans (pushes run from lanes, never from the base) extract the whole
    workspace from nothing: 515 s of a 516 s push check, 2026-12-16 (lanes/media-svg, 27,950 files). A lane hands the
    base the rows of the content they share, so the first lane fills it and the next one reads it.
    """
    from zemble.lane import find_lane

    found = find_lane(root, lambda base: (root_cache_folder(Path(base)) / index_file_name()).is_file())
    if found is None:
        found = find_lane(root, lambda _base: True)
    if found is None or found[1] is not None:
        return None
    return found[0].base


def vector_mirror_folder(root: Path) -> Path:
    """Return the body-vector mirror a root reads and fills: its base's for a lane, as vectors key on text alone."""
    return root_cache_folder(lane_base(root) or root) / VECTOR_FOLDER_NAME


class UnitIndex:
    """The sqlite file of one root's rows for this version of the code, read for one extraction signature.

    AIDEV-NOTE: a lane root (a folder of worktrees of an indexed base, `zemble.lane`) also reads its base's
    rows: a row is valid for one path's exact content, and a lane keeps the base's layout, so a base row whose
    digest matches the lane's file is the row the lane would extract. Misses are extracted and stored in the
    lane's own (small) index, and also in the base's wherever the base's own file has that exact content, so a
    signature change (any edit to the extractor's code) is healed by whichever root runs first.
    """

    def __init__(self, root: Path, signature: str) -> None:
        """Open (creating if needed) the index of a root, and of its base when the root is a lane."""
        self.signature = signature
        self.path = _open_folder(root)
        self._connection = _connect(self.path, signature)
        self.base_root = lane_base(root)
        self.base_path = None
        if self.base_root is not None:
            self.base_path = _open_folder(self.base_root)
            if not self.base_path.is_file():
                # The base's first rows come from a lane: its file is created, never rewritten by a lane's mere read.
                _connect(self.base_path, signature).close()

    def close(self) -> None:
        """Close the connection."""
        self._connection.close()

    def load(self, wanted: Mapping[str, str]) -> dict[str, FileRow]:
        """Return the rows whose path and content digest both match, the lane's own first, then its base's.

        :param wanted: Content digest by root-relative path.
        :return: The matching rows by path; a changed or unknown file is simply absent.
        """
        return self._read_both(wanted, _matching_rows)

    def known(self, wanted: Mapping[str, str]) -> set[str]:
        """Return the wanted paths `load` would answer, without reading (or unpickling) any row's units."""
        return set(self._read_both(wanted, _matching_digests))

    def _read_both(self, wanted: Mapping[str, str], read: Callable[..., dict[str, _Read]]) -> dict[str, _Read]:
        """Read the matches of the wanted paths from this index, then the misses from a lane's base.

        A failed extraction is never read from the base: it says what happened to one run, not what the content holds.
        """
        found = read(self._connection, self.signature, wanted)
        if self.base_path is not None:
            missing = {path: digest for path, digest in wanted.items() if path not in found}
            if missing:
                base = sqlite3.connect(f"file:{self.base_path}?mode=ro", uri=True, timeout=_BUSY_TIMEOUT_SECONDS)
                try:
                    found.update(read(base, self.signature, missing, extracted_only=True))
                except sqlite3.DatabaseError:
                    pass
                finally:
                    base.close()
        return found

    def store(self, rows: Iterable[FileRow]) -> None:
        """Write rows, replacing each path's previous one; a lane also hands its base its extracted shared rows.

        AIDEV-NOTE: a failed row (a parse that raised, a MemoryError) stays the lane's own: shared, one lane's transient
        failure would hide that file's duplicates from the base and every later lane.
        """
        rows = list(rows)
        _write_rows(self._connection, self.signature, rows)
        if self.base_root is None or self.base_path is None:
            return
        shared = []
        for row in rows:
            if row.failed:
                continue
            try:
                if content_digest((self.base_root / row.path).read_bytes()) == row.digest:
                    shared.append(row)
            except OSError:
                continue
        if not shared:
            return
        base = sqlite3.connect(self.base_path, timeout=_BUSY_TIMEOUT_SECONDS)
        try:
            with base:
                base.execute(
                    "INSERT OR REPLACE INTO signatures (signature, day) VALUES (?, ?)", (self.signature, today())
                )
            _write_rows(base, self.signature, shared)
        finally:
            base.close()

    def retain(self, paths: Iterable[str]) -> None:
        """Drop this signature's rows of every file a whole-root walk no longer finds, and unused extractions.

        An unused option set's rows become free pages of this file; another version's file is deleted.
        """
        with self._connection:
            self._connection.execute("CREATE TEMP TABLE IF NOT EXISTS walked (path TEXT PRIMARY KEY)")
            self._connection.execute("DELETE FROM walked")
            self._connection.executemany("INSERT OR IGNORE INTO walked (path) VALUES (?)", ((path,) for path in paths))
            self._connection.execute(
                "DELETE FROM files WHERE signature = ? AND path NOT IN (SELECT path FROM walked)", (self.signature,)
            )
            stale = today() - UNUSED_SIGNATURE_DAYS
            self._connection.execute(
                "DELETE FROM files WHERE signature IN (SELECT signature FROM signatures WHERE day < ?)", (stale,)
            )
            self._connection.execute("DELETE FROM signatures WHERE day < ?", (stale,))
        _drop_unused_versions(self.path.parent)


def _open_folder(root: Path) -> Path:
    """Create a root's cache folder, mark it as that root's, and return its index file's path."""
    folder = root_cache_folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    from zemble.cache import mark_root

    mark_root(folder, str(root))
    return folder / index_file_name()


def _connect(path: Path, signature: str) -> sqlite3.Connection:
    """Open an index file with its schema, recording that `signature` is in use today."""
    connection = sqlite3.connect(path, timeout=_BUSY_TIMEOUT_SECONDS)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(_SCHEMA)
    with connection:
        connection.execute("INSERT OR REPLACE INTO signatures (signature, day) VALUES (?, ?)", (signature, today()))
    return connection


def _matching(
    connection: sqlite3.Connection, signature: str, wanted: Mapping[str, str], columns: str, extracted_only: bool
) -> Iterator[tuple]:
    """Yield one signature's rows of the wanted paths whose stored digest is the wanted one: path, digest, columns."""
    connection.execute("CREATE TEMP TABLE IF NOT EXISTS wanted (path TEXT PRIMARY KEY)")
    connection.execute("DELETE FROM wanted")
    connection.executemany("INSERT OR IGNORE INTO wanted (path) VALUES (?)", ((path,) for path in wanted))
    cursor = connection.execute(
        f"SELECT path, digest{columns} FROM files WHERE signature = ? AND path IN (SELECT path FROM wanted)"
        + (" AND failed = 0" if extracted_only else ""),
        (signature,),
    )
    for row in cursor:
        if wanted.get(row[0]) == row[1]:
            yield row


def _matching_rows(
    connection: sqlite3.Connection, signature: str, wanted: Mapping[str, str], extracted_only: bool = False
) -> dict[str, FileRow]:
    """Read one signature's rows of the wanted paths whose stored digest is the wanted one (failed ones left out)."""
    return {
        path: FileRow(
            path=path,
            digest=digest,
            failed=bool(failed),
            hashes=hashes,
            bodies=tuple(pickle.loads(bodies)),
            lost=pickle.loads(lost) if lost is not None else (),
        )
        for path, digest, failed, hashes, bodies, lost in _matching(
            connection, signature, wanted, ", failed, hashes, bodies, lost", extracted_only
        )
    }


def _matching_digests(
    connection: sqlite3.Connection, signature: str, wanted: Mapping[str, str], extracted_only: bool = False
) -> dict[str, str]:
    """Read the paths (with their digests) of the rows `_matching_rows` would read, and nothing else."""
    return {path: digest for path, digest in _matching(connection, signature, wanted, "", extracted_only)}


def _write_rows(connection: sqlite3.Connection, signature: str, rows: Sequence[FileRow]) -> None:
    """Write rows of one signature, replacing each path's previous one."""
    payload = [
        (
            row.path,
            signature,
            row.digest,
            int(row.failed),
            row.hashes,
            pickle.dumps(list(row.bodies)),
            pickle.dumps(row.lost) if row.lost else None,
        )
        for row in rows
    ]
    if not payload:
        return
    with connection:
        connection.executemany(
            "INSERT OR REPLACE INTO files (path, signature, digest, failed, hashes, bodies, lost) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            payload,
        )


__all__ = [
    "HASH_BYTES",
    "VECTOR_FOLDER_NAME",
    "FileRow",
    "UnitIndex",
    "content_digest",
    "extraction_signature",
    "index_file_name",
    "lane_base",
    "retired_index_files",
    "root_cache_folder",
    "vector_mirror_folder",
]
