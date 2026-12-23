"""What a refresh must resolve again beyond the files it extracted: everything their change can reach, and no more.

An edge resolves on its own (`zemble.graph.resolve.Resolver`), from its file's text and, outside that file, from
exactly these answers. Each has its rule here, and an edge no rule names has nothing to resolve anew from:

- the TYPES the names it writes can mean: its own name, its receiver's type, its file's imports. Every edge writing
  the name of a type that came, went or changed kind is asked again; an import that brings such a type in under no
  name of its own (a static import, an alias) has its file resolved whole.
- the SUPERTYPES of those types. A supertype edge is asked first, so the hierarchy is final before anything reads it;
  every type below one whose supertypes came out different then counts as a moved type, and its file is resolved whole.
- the CALLABLES and fields of the name it writes: every call and import writing the name of one that came or went is
  asked again (a Java call only at its arity).
- for a template, the Hawkeye registration keys it writes: its file is resolved whole when one moved.

Asked again, an edge answers as stored or it does not, and only then is its file resolved whole, which also derives
its test and exercise edges anew. What a method overrides is derived again and compared for every method sharing a
moved one's name, and the file of a test named after a moved type is resolved whole.

AIDEV-NOTE: a file that wrote any moved name used to be resolved whole. One lane of 255 changed files moved 2,249 names
(`get`, `of`, and `read` because a PACKAGE of that name gained a file), so 20,312 of 29,322 files, 6.8M edges, were
resolved again in 344 s, and 19,718 of those files came out as they were (2026-12-22).
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, TypeVar, assert_never

import orjson

from zemble.graph import overlay as lane_overlay
from zemble.graph.facts import TREE_SITTER_SOURCE
from zemble.graph.java import FileExtraction
from zemble.graph.lookup import (
    FUNCTION_KEY_SEPARATOR,
    HIERARCHY_KINDS,
    DeclarationKey,
    SqliteLookup,
    symbol_from_row,
)
from zemble.graph.model import ANONYMOUS_MARKER, Edge, EdgeKind, SymbolKind
from zemble.graph.resolve import Resolver, file_language, test_names_of

#: The symbol kinds the resolver matches only at a call's own arity; FIELD no Java call of a known arity reaches.
_ARITY_MATCHED_KINDS = frozenset({SymbolKind.METHOD.value, SymbolKind.FUNCTION.value})
_UNCALLED_KINDS = frozenset({SymbolKind.FIELD.value})
#: Kinds no edge resolves to by their name: nothing asks for a package, and a template or block answers to its
#: registration keys alone. A package's name is its last segment (`read`, `server`), and every file added to it would
#: move that name.
_UNNAMED_KINDS = frozenset({SymbolKind.PACKAGE.value, SymbolKind.TEMPLATE.value, SymbolKind.BLOCK.value})
#: The shape of a symbol no call with a known arity can resolve to.
_NO_CALL = -1
#: The edge kinds that can resolve to a callable or a field: every other extracted kind names a type.
_CALLABLE_EDGES = (EdgeKind.CALLS.value, EdgeKind.IMPORTS.value)
#: The edge kinds a build derives from the others, which are never asked on their own.
DERIVED_KINDS = (EdgeKind.OVERRIDES.value, EdgeKind.TESTS.value, EdgeKind.EXERCISES.value)
#: A registration key and its value, as `decl_keys` holds them.
Registration = tuple[str, str]
#: What a constructor call to the supertype writes as its name.
_SUPER = "super"
_Item = TypeVar("_Item")


def chunks(items: Sequence[_Item], size: int = 400) -> Iterator[Sequence[_Item]]:
    """Split a sequence into chunks small enough for a sqlite IN clause."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _marks(chunk: Sequence[object]) -> str:
    """The placeholders of an IN clause over a chunk."""
    return ",".join("?" * len(chunk))


# ---- what moved -----------------------------------------------------------


@dataclass(frozen=True)
class NameMove:
    """How one written name's declarations moved: which of its symbols left, and the arities a moved callable has.

    AIDEV-NOTE: Java resolution matches a call only against methods of the call's own arity (Resolver._members_named,
    _resolve_call_by_name, the facts mapper's candidates), so a moved method reaches no Java call written with another
    arity, and a moved field none at all (only imports and arity-less refs resolve to fields). Any other moved kind (a
    type, a constructor, whose fallback answer changes with any overload) moves every arity: None. Other languages
    are not narrowed: an explicit import resolves a call by name alone.
    """

    #: The symbols of the name that left; None when unknown (a debt recorded before moves were), which reaches all.
    lost: frozenset[str] | None = frozenset()
    arities: frozenset[int] | None = frozenset()

    UNKNOWN: ClassVar[NameMove]
    TYPE: ClassVar[NameMove]

    def __or__(self, other: NameMove) -> NameMove:
        """Both moves of one name together."""
        lost = None if self.lost is None or other.lost is None else self.lost | other.lost
        arities = None if self.arities is None or other.arities is None else self.arities | other.arities
        return NameMove(lost, arities)

    @property
    def is_type(self) -> bool:
        """Whether more than a callable or a field moved, or nobody knows what did."""
        return self.lost is None or self.arities is None

    def reaches(self, *, dst_id: str | None, arity: int | None, source: str | None, java: bool) -> bool:
        """Whether an edge written to the name, stored as given, may resolve differently after this move.

        A compiler fact named its target's owner and descriptor, so one mapped onto a symbol that stayed keeps it
        whatever method moved; a moved type or constructor may change its mapping (a type stands for a constructor
        it lacked).
        """
        if self.lost is None or (dst_id is not None and dst_id in self.lost) or self.arities is None:
            return True
        if (source or TREE_SITTER_SOURCE) != TREE_SITTER_SOURCE:
            return dst_id is None
        return not java or arity is None or arity < 0 or arity in self.arities

    def to_json(self) -> dict[str, list | None]:
        """The move as an overlay's recorded debt keeps it."""
        return {
            "lost": None if self.lost is None else sorted(self.lost),
            "arities": None if self.arities is None else sorted(self.arities),
        }

    @classmethod
    def from_json(cls, raw: dict) -> NameMove:
        """Read a recorded move."""
        lost, arities = raw.get("lost"), raw.get("arities")
        return cls(None if lost is None else frozenset(lost), None if arities is None else frozenset(arities))


NameMove.UNKNOWN = NameMove(lost=None, arities=None)
#: A type that stayed but means something else to whoever writes its name.
NameMove.TYPE = NameMove(arities=None)


@dataclass
class Owed:
    """What a build has yet to resolve again: moved names, moved registrations, and files to resolve whatever moved."""

    names: dict[str, NameMove] = field(default_factory=dict)
    files: set[str] = field(default_factory=set)
    keys: set[Registration] = field(default_factory=set)
    #: Files resolved from their source alone, whose compiler facts, if any describe them, are still to be mapped.
    unmapped: set[str] = field(default_factory=set)

    def __bool__(self) -> bool:
        """Whether anything is owed."""
        return bool(self.names or self.files or self.keys or self.unmapped)

    @property
    def types(self) -> set[str]:
        """The simple names of the moved types; an anonymous class has none a source could write."""
        simple = (name.rsplit(".", 1)[-1] for name, move in self.names.items() if move.is_type)
        return {name for name in simple if not name.startswith(ANONYMOUS_MARKER)}

    def __or__(self, other: Owed) -> Owed:
        """Both debts together."""
        names = dict(self.names)
        for name, move in other.names.items():
            names[name] = names[name] | move if name in names else move
        return Owed(names, self.files | other.files, self.keys | other.keys, self.unmapped | other.unmapped)

    def to_json(self) -> str:
        """The debt as the overlay's meta records it."""
        return json.dumps(
            {
                "moves": {name: move.to_json() for name, move in sorted(self.names.items())},
                "files": sorted(self.files),
                "keys": sorted(self.keys),
                "unmapped": sorted(self.unmapped),
            }
        )

    @classmethod
    def from_json(cls, text: str | None) -> Owed:
        """Read a recorded debt; nothing recorded owes nothing, a bare moved name (older debts) every edge of it."""
        raw = json.loads(text) if text else {}
        names = {name: NameMove.UNKNOWN for name in raw.get("names", ())}
        names.update({name: NameMove.from_json(move) for name, move in raw.get("moves", {}).items()})
        keys = {(key, value) for key, value in raw.get("keys", ())}
        return cls(names, set(raw.get("files", ())), keys, set(raw.get("unmapped", ())))


#: Written name -> the id of each symbol it names -> that symbol's shape.
DeclarationIndex = dict[str, dict[str, "int | str"]]


def _shape(kind: str, param_types: Sequence[str]) -> int | str:
    """The arity a call must write to reach a symbol, _NO_CALL for none, or the kind of a symbol any edge may reach."""
    if kind in _UNCALLED_KINDS:
        return _NO_CALL
    return len(param_types) if kind in _ARITY_MATCHED_KINDS else kind


def _index(declared: Iterable[tuple[str, str, str, str, Sequence[str]]]) -> DeclarationIndex:
    """Index symbols, given as id, name, qualified name, kind and parameter types, by both names."""
    index: DeclarationIndex = {}
    for symbol_id, name, qualified_name, kind, param_types in declared:
        if kind in _UNNAMED_KINDS:
            continue
        shape = _shape(kind, param_types)
        index.setdefault(name, {})[symbol_id] = shape
        index.setdefault(qualified_name, {})[symbol_id] = shape
        if kind == SymbolKind.CONSTRUCTOR.value:
            # A broken parse reads a method as a constructor by its own name; a call reaches it by its type's.
            index.setdefault(qualified_name.rpartition(".")[0].rpartition(".")[2], {})[symbol_id] = shape
    return index


def stored_declarations(connection: sqlite3.Connection, paths: Sequence[str]) -> DeclarationIndex:
    """Map every written name declared in the given files, as stored, to the symbols that carry it."""
    return _index(
        (row["id"], row["name"], row["qualified_name"], row["kind"], json.loads(row["param_types"] or "[]"))
        for chunk in chunks(paths)
        for row in connection.execute(
            f"SELECT name, qualified_name, id, kind, param_types FROM symbols WHERE file_path IN ({_marks(chunk)})",  # noqa: S608
            chunk,
        )
    )


def extracted_declarations(extractions: Iterable[FileExtraction]) -> DeclarationIndex:
    """Build the same map from freshly extracted files."""
    return _index(
        (symbol.id, symbol.name, symbol.qualified_name, symbol.kind.value, symbol.param_types)
        for extraction in extractions
        for symbol in extraction.symbols
    )


#: What a declaration index answers for a symbol it does not hold: never a shape.
_ABSENT = object()


def moved_names(before: DeclarationIndex, after: DeclarationIndex) -> dict[str, NameMove]:
    """Return the names whose declaration set changed, so their users must re-resolve, each with how it moved.

    Re-resolving every file that merely mentions a name declared in a touched file
    is correct but hopeless in practice: a common method name like `of` drags in
    thousands of files on every save. What actually invalidates a resolution is the
    name pointing somewhere else, which is exactly a change in this map. A rename, a
    move between packages and a file rename all change it; re-saving a file does not.
    """
    moves: dict[str, NameMove] = {}
    for name in before.keys() | after.keys():
        was, now = before.get(name, {}), after.get(name, {})
        if was == now:
            continue
        changed = [was[i] for i in was if now.get(i, _ABSENT) != was[i]] + [
            now[i] for i in now if was.get(i, _ABSENT) != now[i]
        ]
        arities = [shape for shape in changed if isinstance(shape, int)]
        moves[name] = NameMove(
            frozenset(was.keys() - now.keys()),
            frozenset(arity for arity in arities if arity != _NO_CALL) if len(arities) == len(changed) else None,
        )
    return moves


def registrations(connection: sqlite3.Connection, paths: Sequence[str]) -> set[tuple[str, str, str]]:
    """Every registration the given files hold: key, value and the symbol it stands for."""
    return {
        (key, value, symbol_id)
        for chunk in chunks(paths)
        for key, value, symbol_id in connection.execute(
            f"SELECT key, value, symbol_id FROM decl_keys WHERE file_path IN ({_marks(chunk)})",  # noqa: S608
            chunk,
        )
    }


def supertypes(connection: sqlite3.Connection, paths: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The resolved supertypes of every type the given files declare, in the order a chain walks them."""
    found: dict[str, list[str]] = {}
    for chunk in chunks(paths):
        rows = connection.execute(
            f"SELECT src_id, dst_id FROM edges WHERE file_path IN ({_marks(chunk)}) "  # noqa: S608
            f"AND kind IN ({_marks(HIERARCHY_KINDS)}) AND dst_id IS NOT NULL",
            [*chunk, *HIERARCHY_KINDS],
        )
        for src_id, dst_id in rows:
            known = found.setdefault(src_id, [])
            if dst_id not in known:
                known.append(dst_id)
    return {type_id: tuple(parents) for type_id, parents in found.items()}


def reshaped(connection: sqlite3.Connection, before: dict[str, tuple[str, ...]], paths: Sequence[str]) -> Owed:
    """What is owed because types of the given, just resolved files have other supertypes than they had.

    A call on such a type, or on any type below it, may find another member first, without a name having moved.

    :param before: What :func:`supertypes` answered for these files before they were resolved.
    :return: The names of those types, as moved types, and the other files declaring them.
    """
    after = supertypes(connection, paths)
    frontier = sorted(t for t in before.keys() | after.keys() if before.get(t, ()) != after.get(t, ()))
    seen = set(frontier)
    while frontier:
        below: set[str] = set()
        for chunk in chunks(frontier):
            below.update(
                src_id
                for (src_id,) in connection.execute(
                    f"SELECT DISTINCT src_id FROM edges WHERE dst_id IN ({_marks(chunk)}) "  # noqa: S608
                    f"AND kind IN ({_marks(HIERARCHY_KINDS)})",
                    [*chunk, *HIERARCHY_KINDS],
                )
            )
        frontier = sorted(below - seen)
        seen |= below
    owed = Owed()
    for chunk in chunks(sorted(seen)):
        query = f"SELECT name, file_path FROM symbols WHERE id IN ({_marks(chunk)})"  # noqa: S608
        for name, file_path in connection.execute(query, chunk):
            owed.names[name] = NameMove.TYPE
            owed.files.add(file_path)
    owed.files.difference_update(paths)
    return owed


# ---- what a move reaches --------------------------------------------------


class _Mentions:
    """Whether a written name, dotted or not (`Outer.Inner`, `Palette.RED`, `Row[]`), has a segment among some names."""

    def __init__(self, names: set[str]) -> None:
        """Look for *names*."""
        self._names = names
        self._known: dict[str, bool] = {}

    def __call__(self, written: str | None) -> bool:
        """Answer for one written name, once per distinct text."""
        if not written:
            return False
        found = self._known.get(written)
        if found is None:
            found = self._known[written] = not self._names.isdisjoint(written.removesuffix("[]").split("."))
        return found


@dataclass(frozen=True)
class _EdgeTable:
    """One table of edge rows, with the rows of it that count and where their texts are."""

    rows: str
    refs: str
    #: A condition over the row `e`: a lane's overlay stands for the base rows it masks.
    counts: str = "1"


def _edge_tables(connection: sqlite3.Connection) -> tuple[_EdgeTable, ...]:
    """The tables holding a graph's edge rows, read one by one: a lane's layered view of them is never scanned whole."""
    own = _EdgeTable("main.edge_rows", "refs")
    if not lane_overlay.is_overlay(connection):
        return (own,)
    base = lane_overlay.BASE_SCHEMA
    unmasked = "NOT EXISTS (SELECT 1 FROM main.overlay_masked_edges m WHERE m.key = e.file)"
    return (own, _EdgeTable(f"{base}.edge_rows", f"{base}.refs", unmasked))


class Reach:
    """Finds what one build's change reaches, inside that build's scratch database.

    `first_files` before anything of the change is resolved, then `other_files` once those are.
    """

    def __init__(self, connection: sqlite3.Connection, owed: Owed) -> None:
        """Look for what is *owed* in the graph the connection writes."""
        self._connection = connection
        self._owed = owed
        self._tables = _edge_tables(connection)
        #: Whether an ambiguous call's count of candidates is kept: no answer reads it, and a lane leaves its base's.
        self._counted = len(self._tables) == 1
        #: How many edges and methods were asked about.
        self.asked = 0
        #: How many stored rows had only their count of candidates rewritten, where they are.
        self.recounted = 0
        #: Files whose stored edges do not say how a supertype was written, so they are to be extracted again.
        self.unread: set[str] = set()

    def first_files(self) -> set[str]:
        """Return the files to resolve before any other: the owed ones, and those whose supertypes may differ."""
        types = self._owed.types
        files = set(self._owed.files)
        if types:
            files |= self._importers_of(types) | self._tests_named_after(types)
            files |= self._ask(types, {}, HIERARCHY_KINDS, files)
        if self._owed.keys:
            files |= self._templates_writing(self._owed.keys)
        return files

    def other_files(self, below: Owed, resolved: set[str]) -> set[str]:
        """Return the files left to resolve once the hierarchy is final: those with an edge that answers differently.

        :param below: What :func:`reshaped` owes for the files resolved first.
        :param resolved: The files resolved first.
        """
        files = below.files - resolved
        if below.types:
            files |= self._importers_of(below.types) - resolved
        skip = resolved | files
        callables = {name: move for name, move in self._owed.names.items() if not move.is_type}
        kinds = tuple(kind.value for kind in EdgeKind if kind.value not in DERIVED_KINDS)
        files |= self._ask(self._owed.types | below.types, callables, kinds, skip)
        return files | self._ask_overrides(skip | files)

    # ---- files resolved whole --------------------------------------------

    def _importers_of(self, types: set[str]) -> set[str]:
        """The files whose imports bring one of these types in without its name: a static import, an alias."""
        mentions = _Mentions(types)
        found: set[str] = set()
        for path, imports in self._connection.execute("SELECT path, imports FROM files WHERE imports IS NOT NULL"):
            written = orjson.loads(imports)
            owners = (*written.get("static_members", {}).values(), *written.get("static_wildcards", ()))
            if any(map(mentions, owners)) or any(
                mentions(imported)
                for name, imported in written.get("explicit", {}).items()
                if imported.rsplit(".", 1)[-1] != name
            ):
                found.add(path)
        return found

    def _tests_named_after(self, types: set[str]) -> set[str]:
        """The files declaring a test type whose name implies one of these types as its subject."""
        named = sorted({test for subject in types for test in test_names_of(subject)})
        return {
            path
            for chunk in chunks(named)
            for (path,) in self._connection.execute(
                f"SELECT DISTINCT file_path FROM symbols WHERE name IN ({_marks(chunk)}) AND is_test",  # noqa: S608
                chunk,
            )
        }

    def _templates_writing(self, keys: set[Registration]) -> set[str]:
        """The templates writing one of these registration keys, as `Resolver._match_for_template` reads them."""
        names: set[str] = set()
        paths: set[str] = set()
        for raw, value in keys:
            key = DeclarationKey(raw)
            match key:
                case DeclarationKey.TEMPLATE_TAG | DeclarationKey.ELEMENT_TAG | DeclarationKey.FUNCTION_NAME:
                    names.add(value)
                case DeclarationKey.FUNCTION_KEY:
                    names.add(value.partition(FUNCTION_KEY_SEPARATOR)[2])
                case DeclarationKey.TEMPLATE_ID:
                    paths.add(value)
                case _:
                    assert_never(key)
        templates = [path for (path,) in self._connection.execute("SELECT path FROM files WHERE path LIKE '%.hwk'")]
        found: set[str] = set()
        for chunk in chunks(sorted(templates)):
            rows = self._connection.execute(
                f"SELECT DISTINCT file_path, dst_name FROM edges WHERE file_path IN ({_marks(chunk)})",  # noqa: S608
                chunk,
            )
            for path, name in rows:
                # A template reference is written `namespace:path`, or as the bare path.
                _namespace, separator, below = name.partition(":")
                if name in names or (below if separator else name) in paths:
                    found.add(path)
        return found

    # ---- edges asked again -----------------------------------------------

    def _ask(self, types: set[str], callables: dict[str, NameMove], kinds: Sequence[str], skip: set[str]) -> set[str]:
        """Ask every edge of some kinds that writes one of these names again; return the files where one differs.

        An ambiguous edge that merely counts another candidate names no destination: a whole graph has that count
        rewritten where it is, a lane's overlay leaves it (`zemble.graph.overlay.restore_unchanged`).

        :param skip: Files resolved whole anyway.
        """
        lookup = SqliteLookup(self._connection)
        resolver = Resolver(lookup)
        changed: set[str] = set()
        recounts: list[tuple[int, int]] = []
        for row in self._reached(types, callables, kinds):
            path = row["file_path"]
            if path in skip or path in changed:
                continue
            if (row["source"] or TREE_SITTER_SOURCE) != TREE_SITTER_SOURCE:
                # Only mapping its facts file can say what a compiler fact means now.
                changed.add(path)
                continue
            edge = Edge(
                src_id=row["src_id"],
                dst_name=row["dst_name"],
                kind=EdgeKind(row["kind"]),
                line=row["line"],
                arity=row["arity"],
                receiver=row["receiver"],
                receiver_type=row["receiver_type"],
                is_new=bool(row["is_new"]),
            )
            resolver.resolve_edge(edge)
            self.asked += 1
            if (edge.dst_id, edge.resolution.value, edge.kind.value) != (row["dst_id"], row["resolution"], row["kind"]):
                changed.add(path)
            elif edge.ambiguity() != (row["candidate_count"] or 0):
                recounts.append((edge.ambiguity(), row["target"]))
            if row["kind"] == EdgeKind.IMPLEMENTS.value and self._supertype_unread(edge, row["dst_id"], lookup):
                changed.add(path)
                self.unread.add(path)
            lookup.release()
        if self._counted:
            self._connection.executemany("UPDATE main.edge_rows SET candidate_count = ? WHERE rowid = ?", recounts)
            self.recounted += len(recounts)
        return changed

    def _reached(self, types: set[str], callables: dict[str, NameMove], kinds: Sequence[str]) -> Iterator[sqlite3.Row]:
        """Every stored edge of some kinds that one of these moves can reach, a file at a time."""
        mentions = _Mentions(types)
        for table in self._tables:
            self._select(table, mentions, types, callables, kinds)
            for row in self._selected(table):
                written = row["dst_name"]
                if (
                    mentions(written)
                    or mentions(row["receiver_type"])
                    or written == _SUPER
                    or callables[written].reaches(
                        dst_id=row["dst_id"],
                        arity=row["arity"],
                        source=row["source"],
                        java=file_language(row["file_path"]) == "java",
                    )
                ):
                    yield row

    @staticmethod
    def _supertype_unread(edge: Edge, stored: str | None, lookup: SqliteLookup) -> bool:
        """Whether a stored IMPLEMENTS edge may be an `extends` in its source, now that it is not sure to be right.

        Resolution stores an `extends` that lands on an interface (every anonymous class of one) as IMPLEMENTS, and
        keeps no trace of it, so once the target is no interface only the source says which of the two it is.
        """
        if edge.dst_id is None:
            return stored is not None
        target = lookup.by_id(edge.dst_id)
        return target is None or target.kind is not SymbolKind.INTERFACE

    def _select(
        self,
        table: _EdgeTable,
        mentions: _Mentions,
        types: set[str],
        callables: dict[str, NameMove],
        kinds: Sequence[str],
    ) -> None:
        """Note the rows of one table to ask again, by file, so each file's scope is read once."""
        connection = self._connection
        connection.execute("DROP TABLE IF EXISTS scratch.asked")
        connection.execute(
            "CREATE TABLE scratch.asked (file INTEGER, target INTEGER, PRIMARY KEY (file, target)) WITHOUT ROWID"
        )
        note = (
            f"INSERT OR IGNORE INTO scratch.asked SELECT e.file, e.rowid FROM {table.rows} e WHERE {table.counts} AND "  # noqa: S608
        )
        for chunk in chunks(sorted(callables)):
            asked = [kind for kind in _CALLABLE_EDGES if kind in kinds]
            connection.execute(
                f"{note} e.dst_name IN ({_marks(chunk)}) AND e.kind IN ({_marks(asked)})", [*chunk, *asked]
            )
        if not types:
            return
        dotted = f"SELECT DISTINCT dst_name FROM {table.rows} WHERE instr(dst_name, '.') OR instr(dst_name, '[')"  # noqa: S608
        names = sorted(types | {name for (name,) in connection.execute(dotted) if mentions(name)})
        for chunk in chunks(names):
            connection.execute(
                f"{note} e.dst_name IN ({_marks(chunk)}) AND e.kind IN ({_marks(kinds)})", [*chunk, *kinds]
            )
        if EdgeKind.CALLS.value not in kinds:
            return
        # A receiver's type stands in no index: this reads the table once, whatever the number of names.
        connection.create_function("mentions", 1, mentions, deterministic=True)
        connection.execute(f"{note} e.receiver_type IS NOT NULL AND mentions(e.receiver_type)")
        for chunk in chunks(names):
            # `super(...)` reaches the constructors of a type the call does not name, only its file's supertypes do.
            connection.execute(
                f"{note} e.dst_name = ? AND e.file IN (SELECT file FROM {table.rows} "  # noqa: S608
                f"WHERE dst_name IN ({_marks(chunk)}) AND kind IN ({_marks(HIERARCHY_KINDS)}))",
                [_SUPER, *chunk, *HIERARCHY_KINDS],
            )

    def _selected(self, table: _EdgeTable) -> sqlite3.Cursor:
        """Read the noted rows, a file at a time."""
        # Scalar lookups, not joins, as in `store._publish_resolved`: `refs` may be a lane's layered view.
        texts = ", ".join(
            f"(SELECT text FROM {table.refs} WHERE key = e.{key}) AS {name}"  # noqa: S608
            for key, name in (("src", "src_id"), ("dst", "dst_id"), ("file", "file_path"))
        )
        return self._connection.execute(
            f"SELECT a.target, {texts}, e.dst_name, e.kind, e.line, e.resolution, e.candidate_count, e.arity, "  # noqa: S608
            f"e.receiver, e.receiver_type, e.is_new, e.source FROM scratch.asked a CROSS JOIN {table.rows} e "
            "ON e.rowid = a.target ORDER BY a.file, a.target"
        )

    def _ask_overrides(self, skip: set[str]) -> set[str]:
        """Derive the overrides of every method sharing a moved one's name and arity again; return what files differ.

        What a method overrides is read off its supertypes' members, so it can change without its file writing the
        name. One whose overrides compiler facts supplied keeps them while their targets stay.
        """
        connection, moves = self._connection, self._owed.names
        lookup = SqliteLookup(connection)
        resolver = Resolver(lookup)
        changed: set[str] = set()
        for names in chunks(sorted(moves)):
            stored: dict[str, Counter[tuple[str | None, int]]] = {}
            supplied: set[str] = set()
            rows = connection.execute(
                "SELECT src_id, dst_id, candidate_count, source, dst_name, file_path FROM edges "  # noqa: S608
                f"WHERE dst_name IN ({_marks(names)}) AND kind = ?",
                [*names, EdgeKind.OVERRIDES.value],
            )
            for src_id, dst_id, count, source, name, path in rows:
                stored.setdefault(src_id, Counter())[(dst_id, (count or 0) if self._counted else 0)] += 1
                if (source or TREE_SITTER_SOURCE) != TREE_SITTER_SOURCE:
                    supplied.add(src_id)
                    lost = moves[name].lost
                    if path not in skip and (lost is None or dst_id is None or dst_id in lost):
                        changed.add(path)
            # `+kind` keeps the planner on the name index, as in `SqliteLookup`.
            methods = connection.execute(
                f"SELECT * FROM symbols WHERE name IN ({_marks(names)}) AND +kind = ?",  # noqa: S608
                [*names, SymbolKind.METHOD.value],
            )
            for row in methods:
                if row["file_path"] in skip or row["file_path"] in changed:
                    continue
                method = symbol_from_row(row)
                arities = moves[method.name].arities
                if method.id in supplied or (arities is not None and method.arity not in arities):
                    continue
                self.asked += 1
                derived = Counter(
                    (edge.dst_id, edge.ambiguity() if self._counted else 0)
                    for edge in resolver.derive_overrides([method])
                )
                if derived != stored.get(method.id, Counter()):
                    changed.add(method.file_path)
            lookup.release()
        return changed


__all__ = [
    "DERIVED_KINDS",
    "DeclarationIndex",
    "NameMove",
    "Owed",
    "Reach",
    "chunks",
    "extracted_declarations",
    "moved_names",
    "registrations",
    "reshaped",
    "stored_declarations",
    "supertypes",
]
