from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from logging import getLogger

from semble_grammars import LanguageNotFoundError, UnsupportedPlatformError, get_parser
from tree_sitter import Node, Parser

from zemble.languages.java_source import JavaParser, java_parser

logger = getLogger(__name__)

_RECURSION_DEPTH = 500
_MIN_CHUNK_SIZE = 50

#: Languages with no grammar of their own that are close enough to borrow another one.
#: A Hawkeye `.hwk` template is HTML with `{% ... %}` statements in it: the html grammar
#: gives real element boundaries for the markup and folds the statements into text, which
#: is a better chunking than falling back to lines. The chunk keeps its own language name.
_GRAMMAR_ALIASES = {"hwk": "html"}


@dataclass
class ChunkBoundary:
    """The output of the internal chunking algorithm."""

    start: int
    end: int


@cache
def _cached_get_parser(language: str) -> Parser | JavaParser | None:
    """Gets a parser from tree_sitter, resolving a borrowed grammar where one is declared."""
    if language == "java":
        return java_parser()
    try:
        return get_parser(_GRAMMAR_ALIASES.get(language, language))
    except LanguageNotFoundError:
        logger.warning("Language %s not found, falling back to line chunking", language)
    except UnsupportedPlatformError:
        logger.warning("No bundled grammars for this platform, falling back to line chunking")
    except Exception:
        logger.error("Uncaught exception in _cached_get_parser", exc_info=True)
    return None


def _merge_adjacent_chunks(
    chunks: list[ChunkBoundary],
    desired_length: int,
) -> list[ChunkBoundary]:
    """Merge adjacent chunks up to the desired length."""
    merged = []

    current_start = chunks[0].start
    current_end = chunks[0].end
    current_length = current_end - current_start

    for group in chunks[1:]:
        start, end = group.start, group.end
        length = end - start

        if current_length + length > desired_length:
            merged.append(ChunkBoundary(start=current_start, end=current_end))
            current_start = start
            current_end = end
            current_length = length
            continue

        current_end = end
        current_length += length

    merged.append(ChunkBoundary(start=current_start, end=current_end))

    return merged


def _merge_node_inner(node: Node, desired_length: int, i: int) -> list[ChunkBoundary]:
    """Recursively merge and split nodes."""
    # If there are no child nodes, the only thing we can do is return the current node.
    if not node.children:
        return [ChunkBoundary(node.start_byte, node.end_byte)]

    length = node.end_byte - node.start_byte
    # Prevent recursion issues. A depth of > 500 is unlikely
    if i > _RECURSION_DEPTH:
        logger.warning("Recursion depth exceeded in chunk.")
        return [ChunkBoundary(node.start_byte, node.end_byte)]
    # Prevent recursing into short chunks.
    if length < _MIN_CHUNK_SIZE:
        return [ChunkBoundary(node.start_byte, node.end_byte)]

    groups: list[ChunkBoundary] = []
    children = node.children
    index = 0

    while index < len(children):
        child = children[index]
        start = child.start_byte
        end = child.end_byte
        length = child.end_byte - child.start_byte

        # Increment the pointer, as we accessed a child node.
        index += 1
        # If this single chunk is longer than the desired length
        # we try to split it again.
        if length > desired_length:
            groups.extend(_merge_node_inner(child, desired_length, i + 1))
            continue

        while index < len(children):
            # Extend the current group with or more children, if they fit.
            child = children[index]
            child_length = child.end_byte - child.start_byte

            if length + child_length > desired_length:
                break

            end = child.end_byte
            length += child_length
            index += 1

        groups.append(ChunkBoundary(start, end))

    return groups


def _merge_node(node: Node, desired_length: int) -> list[ChunkBoundary]:
    """Recursively turn nodes into chunks, then merge adjacent chunks."""
    raw_chunks = _merge_node_inner(node, desired_length, 0)
    return _merge_adjacent_chunks(raw_chunks, desired_length)


def chunk_lines(text: str, desired_length: int) -> list[ChunkBoundary]:
    """Chunk source code by line."""
    if not text.strip():
        return []
    lines_as_groups = []
    index = 0
    for line in text.splitlines(keepends=True):
        lines_as_groups.append(ChunkBoundary(start=index, end=index + len(line)))
        index += len(line)

    return _merge_adjacent_chunks(lines_as_groups, desired_length)


def chunk_with_tree(text: str, language: str, desired_length: int) -> tuple[list[ChunkBoundary], Node | None] | None:
    """Chunk source code, also handing back the parse tree the boundaries came from.

    The root node is returned so a caller can describe where each chunk lives without
    parsing the file a second time; it is None only for the empty-source case.
    """
    if not text.strip():
        return [], None

    as_bytes = text.encode("utf-8")
    parser = _cached_get_parser(language)
    if parser is None:
        return None
    root = parser.parse(as_bytes).root_node

    chunks = []
    for chunk_boundary in _merge_node(root, desired_length):
        start_char = len(as_bytes[: chunk_boundary.start].decode("utf-8"))
        end_char = len(as_bytes[: chunk_boundary.end].decode("utf-8"))
        chunks.append(ChunkBoundary(start=start_char, end=end_char))

    return chunks, root


def chunk(text: str, language: str, desired_length: int) -> list[ChunkBoundary] | None:
    """Chunk source code."""
    result = chunk_with_tree(text, language, desired_length)
    return None if result is None else result[0]
