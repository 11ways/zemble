"""How the resolver reaches the workspace's declarations.

Resolution needs a handful of lookups over every symbol in the workspace: by id, by
qualified name, by simple name, by container, by file, plus the Hawkeye registration keys
and the resolved supertype map. Materialising all of them costs a full pass over the symbol
table, which is fine for a cold build and absurd for a one-file refresh, so they live behind
a seam with two implementations: :class:`MemoryLookup` builds the dictionaries once from a
symbol list, and :class:`SqliteLookup` answers each question with an indexed query and
caches what it touched.

Both must answer identically; `tests/test_graph_incremental.py` builds the same tree through
each and compares the resulting tables.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import orjson

from zemble.graph.hwk import TAG_MODIFIER
from zemble.graph.java import FileImports
from zemble.graph.model import CALLABLE_KINDS, TYPE_KINDS, Symbol, SymbolKind
from zemble.hwk import (
    ELEMENT_ANNOTATION,
    ELEMENT_TAG_ARGUMENT,
    FUNCTION_ANNOTATION,
    FUNCTION_NAME_ARGUMENT,
    FUNCTION_NAMESPACE_ARGUMENT,
    template_id_path,
)

#: Edge kinds that make up the type hierarchy, as stored in the `kind` column.
HIERARCHY_KINDS = ("extends", "implements")
#: Separates the namespace from the name inside a `FUNCTION_KEY` declaration key. A control
#: character, because neither half may contain one and both may contain a dot.
FUNCTION_KEY_SEPARATOR = "\x1f"


class DeclarationKey(str, Enum):
    """The registration keys a Hawkeye template resolves against.

    This is the vocabulary of the `decl_keys` table: a symbol contributes a row per key it
    carries, and every lookup of one goes through :meth:`SymbolLookup.declarations`. Adding a
    key means adding a member here and a branch in :func:`declaration_keys`, and nowhere else.
    """

    TEMPLATE_TAG = "template_tag"
    TEMPLATE_ID = "template_id"
    ELEMENT_TAG = "element_tag"
    FUNCTION_NAME = "function_name"
    FUNCTION_KEY = "function_key"


def declaration_keys(symbol: Symbol) -> Iterator[tuple[DeclarationKey, str]]:
    """Yield every Hawkeye registration key a symbol declares."""
    if symbol.kind is SymbolKind.TEMPLATE:
        if TAG_MODIFIER in symbol.modifiers:
            yield DeclarationKey.TEMPLATE_TAG, symbol.qualified_name
        if symbol.container_id is None:
            yield DeclarationKey.TEMPLATE_ID, template_id_path(symbol.file_path)
        return
    if symbol.kind is SymbolKind.METHOD and FUNCTION_ANNOTATION in symbol.annotations:
        arguments = symbol.annotation_args.get(FUNCTION_ANNOTATION, {})
        # `name` defaults to the Java method name, `namespace` to the global one.
        name = arguments.get(FUNCTION_NAME_ARGUMENT) or symbol.name
        namespace = arguments.get(FUNCTION_NAMESPACE_ARGUMENT, "")
        yield DeclarationKey.FUNCTION_NAME, name
        yield DeclarationKey.FUNCTION_KEY, f"{namespace}{FUNCTION_KEY_SEPARATOR}{name}"
        return
    if symbol.kind in TYPE_KINDS:
        tag = symbol.annotation_args.get(ELEMENT_ANNOTATION, {}).get(ELEMENT_TAG_ARGUMENT)
        if tag:
            yield DeclarationKey.ELEMENT_TAG, tag


def function_key(namespace: str, name: str) -> str:
    """Return the `FUNCTION_KEY` a namespace and name are registered under."""
    return f"{namespace}{FUNCTION_KEY_SEPARATOR}{name}"


@dataclass
class FileContext:
    """The package and imports a file's names are resolved against."""

    file_path: str
    package: str = ""
    imports: FileImports = field(default_factory=FileImports)


#: Every kind by its stored value: `SymbolKind(value)` goes through `Enum.__call__`, 16 s of a lane rebuild's 51 s
#: of decoding (bspeed-z 2026-11-26). An unknown value still raises, through the constructor.
_KIND_BY_VALUE: dict[str, SymbolKind] = {kind.value: kind for kind in SymbolKind}
#: The kinds a by-name answer serves. Fields and packages are most rows of a popular name (`id`, `server`, `label`)
#: and no by-name question asks for them.
_NAMED_KIND_VALUES: tuple[str, ...] = tuple(sorted(kind.value for kind in TYPE_KINDS | CALLABLE_KINDS))
_TYPE_KIND_VALUES: tuple[str, ...] = tuple(sorted(kind.value for kind in TYPE_KINDS))


@dataclass(frozen=True)
class _Named:
    """The types and the callables of one simple name, each filtered once."""

    types: list[Symbol]
    callables: list[Symbol]

    def __len__(self) -> int:
        """Count the decoded symbols held."""
        return len(self.types) + len(self.callables)


def symbol_from_row(row: sqlite3.Row) -> Symbol:
    """Rebuild a symbol from a database row.

    Four JSON columns per symbol, a hundred thousand symbols: this is the hot loop of every
    build that has to read the whole table, so it decodes with orjson.
    """
    return Symbol(
        id=row["id"],
        kind=_KIND_BY_VALUE.get(row["kind"]) or SymbolKind(row["kind"]),
        name=row["name"],
        qualified_name=row["qualified_name"],
        file_path=row["file_path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        container_id=row["container_id"],
        modifiers=orjson.loads(row["modifiers"]),
        annotations=orjson.loads(row["annotations"]),
        signature=row["signature"],
        is_test=bool(row["is_test"]),
        param_types=orjson.loads(row["param_types"]),
        annotation_args=orjson.loads(row["annotation_args"] or "{}"),
        doc_lines=row["doc_lines"] or 0,
    )


def context_from_row(row: sqlite3.Row) -> FileContext:
    """Rebuild a file's resolution context from its `files` row."""
    raw = json.loads(row["imports"]) if row["imports"] else {}
    return FileContext(
        file_path=row["path"],
        package=row["package"] or "",
        imports=FileImports(
            explicit=raw.get("explicit", {}),
            wildcards=raw.get("wildcards", []),
            static_members=raw.get("static_members", {}),
            static_wildcards=raw.get("static_wildcards", []),
        ),
    )


class SymbolLookup(Protocol):
    """Every question resolution asks about declarations it did not extract itself."""

    def by_id(self, symbol_id: str) -> Symbol | None:
        """Return the symbol with this id, or None."""
        ...

    def by_qualified(self, qualified_name: str) -> list[Symbol]:
        """Return every symbol carrying this exact qualified name."""
        ...

    def types_by_simple(self, name: str) -> list[Symbol]:
        """Return every type declaration with this simple name."""
        ...

    def callables_by_simple(self, name: str) -> list[Symbol]:
        """Return every method or constructor with this simple name."""
        ...

    def members(self, container_id: str) -> list[Symbol]:
        """Return the symbols declared directly inside a container."""
        ...

    def types_in_file(self, file_path: str) -> list[Symbol]:
        """Return the type declarations of one file."""
        ...

    def in_file(self, file_path: str) -> list[Symbol]:
        """Return every declaration of one file."""
        ...

    def declarations(self, key: DeclarationKey, value: str) -> list[Symbol]:
        """Return the symbols registered under one Hawkeye declaration key."""
        ...

    def supertype_ids(self, type_id: str) -> list[str]:
        """Return the already-resolved supertype ids of a type."""
        ...

    def context(self, file_path: str) -> FileContext:
        """Return a file's package and imports."""
        ...

    def release(self) -> None:
        """Let go of cached answers once they pass a budget; a batched build calls this between batches."""
        ...


class MemoryLookup:
    """Answers every lookup from dictionaries built in one pass over the symbol list."""

    def __init__(
        self,
        symbols: list[Symbol],
        contexts: dict[str, FileContext],
        hierarchy: dict[str, list[str]] | None = None,
    ) -> None:
        """Index a whole workspace's symbols, contexts and already-resolved supertypes."""
        self._by_id: dict[str, Symbol] = {}
        self._by_qualified: dict[str, list[Symbol]] = defaultdict(list)
        self._types_by_simple: dict[str, list[Symbol]] = defaultdict(list)
        self._callables_by_simple: dict[str, list[Symbol]] = defaultdict(list)
        self._members: dict[str, list[Symbol]] = defaultdict(list)
        self._types_in_file: dict[str, list[Symbol]] = defaultdict(list)
        self._in_file: dict[str, list[Symbol]] = defaultdict(list)
        self._declarations: dict[tuple[DeclarationKey, str], list[Symbol]] = defaultdict(list)
        self._contexts = contexts
        self._hierarchy = hierarchy or {}
        for symbol in symbols:
            self._by_id[symbol.id] = symbol
            self._in_file[symbol.file_path].append(symbol)
            self._by_qualified[symbol.qualified_name].append(symbol)
            if symbol.kind in TYPE_KINDS:
                self._types_by_simple[symbol.name].append(symbol)
                self._types_in_file[symbol.file_path].append(symbol)
            elif symbol.kind in CALLABLE_KINDS:
                self._callables_by_simple[symbol.name].append(symbol)
            if symbol.container_id is not None:
                self._members[symbol.container_id].append(symbol)
            for key, value in declaration_keys(symbol):
                self._declarations[(key, value)].append(symbol)

    def by_id(self, symbol_id: str) -> Symbol | None:
        """Return the symbol with this id, or None."""
        return self._by_id.get(symbol_id)

    def by_qualified(self, qualified_name: str) -> list[Symbol]:
        """Return every symbol carrying this exact qualified name."""
        return self._by_qualified.get(qualified_name, [])

    def types_by_simple(self, name: str) -> list[Symbol]:
        """Return every type declaration with this simple name."""
        return self._types_by_simple.get(name, [])

    def callables_by_simple(self, name: str) -> list[Symbol]:
        """Return every method or constructor with this simple name."""
        return self._callables_by_simple.get(name, [])

    def members(self, container_id: str) -> list[Symbol]:
        """Return the symbols declared directly inside a container."""
        return self._members.get(container_id, [])

    def types_in_file(self, file_path: str) -> list[Symbol]:
        """Return the type declarations of one file."""
        return self._types_in_file.get(file_path, [])

    def in_file(self, file_path: str) -> list[Symbol]:
        """Return every declaration of one file."""
        return self._in_file.get(file_path, [])

    def declarations(self, key: DeclarationKey, value: str) -> list[Symbol]:
        """Return the symbols registered under one Hawkeye declaration key."""
        return self._declarations.get((key, value), [])

    def supertype_ids(self, type_id: str) -> list[str]:
        """Return the already-resolved supertype ids of a type."""
        return self._hierarchy.get(type_id, [])

    def context(self, file_path: str) -> FileContext:
        """Return a file's package and imports."""
        return self._contexts.get(file_path) or FileContext(file_path)

    def release(self) -> None:
        """Keep everything: this lookup IS its dictionaries, built once for the whole table."""


#: How many decoded symbols a `SqliteLookup` holds before a `release()` lets most go, ~1.3 KiB each. The
#: batches of one build ask for the same popular names (`get`, `of`, `build`) over and over, and
#: forgetting them after every batch cost the zenit workspace a third more CPU.
HELD_SYMBOLS = 50_000
#: How many of those a release keeps (never more than HELD_SYMBOLS): the entries asked for most since the previous one.
KEPT_SYMBOLS = 25_000


class SqliteLookup:
    """Answers every lookup with an indexed query, caching what one build touched.

    The database is the truth here, which is only sound because the build inserts a changed
    file's symbols and removes or hides a re-resolved file's supertype edges BEFORE resolution
    runs: of the stored edges only those are read here, so what the tables answer at that point
    is exactly the workspace minus the edges about to be rewritten.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        """Prepare the caches; nothing is read until something is asked."""
        self._connection = connection
        self._held = 0
        self._by_id: dict[str, Symbol | None] = {}
        self._by_qualified: dict[str, list[Symbol]] = {}
        self._by_name: dict[str, _Named] = {}
        self._members: dict[str, list[Symbol]] = {}
        self._in_file: dict[str, list[Symbol]] = {}
        self._types_in_file: dict[str, list[Symbol]] = {}
        self._declarations: dict[tuple[DeclarationKey, str], list[Symbol]] = {}
        self._supertypes: dict[str, list[str]] = {}
        self._contexts: dict[str, FileContext] = {}
        #: The symbol caches a release may keep entries of, and how often each entry was asked for since it.
        self._kept_caches = (
            self._by_id,
            self._by_qualified,
            self._by_name,
            self._members,
            self._in_file,
            self._declarations,
            self._types_in_file,
        )
        self._asked: Counter[tuple[int, object]] = Counter()

    def _select(self, clause: str, *parameters: object) -> list[Symbol]:
        """Run a symbol query and rebuild every row it returned."""
        query = f"SELECT * FROM symbols WHERE {clause}"  # noqa: S608 - clause is a literal
        found = [symbol_from_row(row) for row in self._connection.execute(query, parameters)]
        self._held += len(found)
        return found

    def by_id(self, symbol_id: str) -> Symbol | None:
        """Return the symbol with this id, or None."""
        self._asked[(0, symbol_id)] += 1
        if symbol_id not in self._by_id:
            found = self._select("id = ?", symbol_id)
            self._by_id[symbol_id] = found[0] if found else None
        return self._by_id[symbol_id]

    def by_qualified(self, qualified_name: str) -> list[Symbol]:
        """Return every symbol carrying this exact qualified name."""
        self._asked[(1, qualified_name)] += 1
        found = self._by_qualified.get(qualified_name)
        if found is None:
            found = self._select("qualified_name = ?", qualified_name)
            self._by_qualified[qualified_name] = found
        return found

    def _named(self, name: str) -> _Named:
        """Return the types and callables with this simple name, decoding no symbol of another kind."""
        self._asked[(2, name)] += 1
        found = self._by_name.get(name)
        if found is None:
            # `+kind` keeps the planner on the name index: the kind index would scan every method.
            placeholders = ",".join("?" * len(_NAMED_KIND_VALUES))
            symbols = self._select(f"name = ? AND +kind IN ({placeholders})", name, *_NAMED_KIND_VALUES)
            found = _Named(
                types=[symbol for symbol in symbols if symbol.kind in TYPE_KINDS],
                callables=[symbol for symbol in symbols if symbol.kind in CALLABLE_KINDS],
            )
            self._by_name[name] = found
        return found

    def types_by_simple(self, name: str) -> list[Symbol]:
        """Return every type declaration with this simple name."""
        return self._named(name).types

    def callables_by_simple(self, name: str) -> list[Symbol]:
        """Return every method or constructor with this simple name."""
        # The memory index files a symbol under one of the two, never both, so a type that is
        # also a callable kind cannot happen and the filters stay each other's complement.
        return self._named(name).callables

    def members(self, container_id: str) -> list[Symbol]:
        """Return the symbols declared directly inside a container."""
        self._asked[(3, container_id)] += 1
        found = self._members.get(container_id)
        if found is None:
            found = self._select("container_id = ?", container_id)
            self._members[container_id] = found
        return found

    def types_in_file(self, file_path: str) -> list[Symbol]:
        """Return the type declarations of one file, decoding no other symbol of it: every type name written asks."""
        self._asked[(6, file_path)] += 1
        found = self._types_in_file.get(file_path)
        if found is None:
            placeholders = ",".join("?" * len(_TYPE_KIND_VALUES))
            found = self._select(f"file_path = ? AND +kind IN ({placeholders})", file_path, *_TYPE_KIND_VALUES)
            self._types_in_file[file_path] = found
        return found

    def in_file(self, file_path: str) -> list[Symbol]:
        """Return every declaration of one file."""
        self._asked[(4, file_path)] += 1
        found = self._in_file.get(file_path)
        if found is None:
            found = self._select("file_path = ?", file_path)
            self._in_file[file_path] = found
        return found

    def declarations(self, key: DeclarationKey, value: str) -> list[Symbol]:
        """Return the symbols registered under one Hawkeye declaration key."""
        self._asked[(5, (key, value))] += 1
        found = self._declarations.get((key, value))
        if found is None:
            rows = self._connection.execute(
                "SELECT symbols.* FROM decl_keys JOIN symbols ON symbols.id = decl_keys.symbol_id "
                "WHERE decl_keys.key = ? AND decl_keys.value = ?",
                (key.value, value),
            )
            found = [symbol_from_row(row) for row in rows]
            self._held += len(found)
            self._declarations[(key, value)] = found
        return found

    def supertype_ids(self, type_id: str) -> list[str]:
        """Return the already-resolved supertype ids of a type."""
        found = self._supertypes.get(type_id)
        if found is None:
            rows = self._connection.execute(
                "SELECT DISTINCT dst_id FROM edges WHERE src_id = ? AND kind IN (?, ?) AND dst_id IS NOT NULL",
                (type_id, *HIERARCHY_KINDS),
            )
            found = [row["dst_id"] for row in rows]
            self._supertypes[type_id] = found
        return found

    def context(self, file_path: str) -> FileContext:
        """Return a file's package and imports."""
        found = self._contexts.get(file_path)
        if found is None:
            row = self._connection.execute("SELECT * FROM files WHERE path = ?", (file_path,)).fetchone()
            found = context_from_row(row) if row is not None else FileContext(file_path)
            self._held += 1
            self._contexts[file_path] = found
        return found

    def release(self) -> None:
        """Past :data:`HELD_SYMBOLS`, keep the :data:`KEPT_SYMBOLS` worth asked for most and drop the rest.

        AIDEV-NOTE: dropping everything re-decoded the popular names after every batch: the spam-codes lane
        overlay's whole rebuild (bspeed-z 2026-11-26, one run each) took 208.8 s with it and 195.0 s keeping
        them. Only symbol caches keep entries; supertypes and file contexts go, as they are cheap to read again.
        """
        if self._held <= HELD_SYMBOLS:
            return
        keep: list[set[object]] = [set() for _ in self._kept_caches]
        kept = 0
        for (index, key), _count in self._asked.most_common():
            cache = self._kept_caches[index]
            if key not in cache:
                continue
            value = cache[key]
            rows = len(value) if isinstance(value, (list, _Named)) else 1
            if kept + rows > min(KEPT_SYMBOLS, HELD_SYMBOLS):
                continue
            keep[index].add(key)
            kept += rows
        for cache, keys in zip(self._kept_caches, keep, strict=True):
            for key in [key for key in cache if key not in keys]:
                del cache[key]
        self._supertypes.clear()
        self._contexts.clear()
        self._asked.clear()
        self._held = kept
