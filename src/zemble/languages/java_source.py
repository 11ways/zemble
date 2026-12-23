"""Reading Java the bundled grammar rejects, and knowing which members a parse has to hold.

tree-sitter-java loses whole methods at a construct it does not know: its recovery swallows what follows, or gives the
type up. Every reader of Java (the graph, the clone units, the chunker) parses through :class:`JavaParser`, which
parses such a file once more from a text the grammar does read. That text has the same length and the same line breaks,
so every offset and line of the tree is one of the file itself; names and tokens are always cut from the file's own
bytes, never from the rewritten ones (`node.text` is the rewritten text: slice the source instead). One construct is
misread without an error: `case Rule.Always()` is a call to the grammar, so a file holding one is rewritten too.

AIDEV-NOTE: why a rewrite and not a newer or a patched grammar (2026-12-23): v0.23.5, which semble-grammars bundles, is
the newest release and the grammar on its main branch is the same; the fixes are pull requests open since 2025-06 (206,
231, 232). A patched grammar is a native library to build for every machine, and no grammar reads `#if`. A file the
grammar reads is never rewritten, so its tree cannot change. `tests/test_java_source.py` fails once the bundled grammar
reads a construct by itself: drop its rule then.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
from logging import getLogger

from semble_grammars import LanguageNotFoundError, UnsupportedPlatformError, get_parser
from tree_sitter import Parser, Tree

logger = getLogger(__name__)

#: One token of the source: its byte offset and its text.
_Token = tuple[int, bytes]
#: A half-open run of tokens, by index.
_Run = tuple[int, int]
#: One rewrite: the byte span and what stands there instead, as long as the span; None blanks it.
_Edit = tuple[int, int, bytes | None]

_TOKEN = re.compile(
    rb"//[^\n]*|/\*.*?(?:\*/|\Z)"
    rb'|"""(?:[^\\]|\\.)*?"""|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\''
    rb"|[A-Za-z_$\x80-\xff][\w$\x80-\xff]*|\d[\w.]*"
    rb"|\.\.\.|->|&&|\|\||[=!<>]=|\S",
    re.DOTALL,
)
_COMMENT_OPENERS = (b"//", b"/*")
#: A qualified record pattern whose components also read as arguments is a call to the grammar, without an error.
_PATTERN_AS_CALL = re.compile(rb"\bcase\s+[\w$]+\s*\.[\w$.\s]*\(")
_NAME = re.compile(rb"[A-Za-z_$\x80-\xff][\w$\x80-\xff]*")
_VISIBLE = re.compile(rb"[^\s]")
_CLOSERS = {b"(": b")", b"{": b"}", b"[": b"]"}
_TYPE_KEYWORDS = frozenset({b"class", b"interface", b"enum", b"record"})
#: Manifold's preprocessor directives: the ones taking a condition, the other branch marks, the ones taking one word.
_CONDITIONAL = frozenset({b"if", b"elif"})
_DIRECTIVES = _CONDITIONAL | {b"else", b"endif", b"define", b"undef", b"error", b"warning"}
_ONE_WORD = frozenset({b"define", b"undef", b"error", b"warning"})
_CONDITION_OPERATORS = frozenset({b"&&", b"||", b"==", b"!=", b"<", b"<=", b">", b">="})
#: What may stand before an operand of a condition: a negation, a number's sign.
_SIGNS = frozenset({b"!", b"-"})


def _tokens(source: bytes) -> list[_Token]:
    """Every token of a source, comments left out."""
    found = ((match.start(), match.group()) for match in _TOKEN.finditer(source))
    return [token for token in found if token[1][:2] not in _COMMENT_OPENERS]


def _is_name(text: bytes) -> bool:
    """Whether a token is an identifier or a word."""
    return _NAME.fullmatch(text) is not None


def _closing(tokens: Sequence[_Token], opening: int) -> int:
    """The index of the bracket closing the one at `opening`, or the last token's when nothing closes it."""
    opener = tokens[opening][1]
    closer = _CLOSERS[opener]
    depth = 0
    for index in range(opening, len(tokens)):
        text = tokens[index][1]
        depth += (text == opener) - (text == closer)
        if depth == 0:
            return index
    return len(tokens) - 1


# ---- the constructs the grammar rejects ----------------------------------


def _annotation_before(tokens: Sequence[_Token], end: int) -> int | None:
    """The index of the `@` of an annotation ending right before token `end`, or None when none does."""
    at = end - 1
    if at > 0 and tokens[at][1] == b")":
        depth = 0
        while at > 0:
            depth += (tokens[at][1] == b")") - (tokens[at][1] == b"(")
            at -= 1
            if depth == 0:
                break
    while at > 1 and _is_name(tokens[at][1]) and tokens[at - 1][1] == b".":
        at -= 2
    return at - 1 if at > 0 and _is_name(tokens[at][1]) and tokens[at - 1][1] == b"@" else None


def _annotated_varargs(tokens: Sequence[_Token]) -> Iterator[_Edit]:
    """`String @NonNull ... names`: the grammar takes an annotation after the dots only, so it is blanked."""
    for index, (start, text) in enumerate(tokens):
        if text != b"...":
            continue
        first = index
        while (found := _annotation_before(tokens, first)) is not None:
            first = found
        if first < index:
            yield tokens[first][0], start, None


def _case_labels(tokens: Sequence[_Token]) -> Iterator[tuple[int, int, int]]:
    """Every `case` label's tokens: its first, its guard's `when` (or its end when it has none), its end."""
    for index, (_, text) in enumerate(tokens):
        if text != b"case":
            continue
        first = at = index + 1
        guard = None
        while at < len(tokens) and tokens[at][1] not in (b"->", b":", b";", b"{", b"}"):
            if guard is None and tokens[at][1] == b"when" and _completes_pattern(tokens, first, at):
                guard = at
            at = _closing(tokens, at) + 1 if tokens[at][1] == b"(" else at + 1
        yield first, at if guard is None else guard, at


def _completes_pattern(tokens: Sequence[_Token], first: int, at: int) -> bool:
    """Whether the tokens `first..at` are a whole pattern: `Type name` or `Type(...)`, so what follows is its guard."""
    if at <= first:
        return False
    if tokens[at - 1][1] == b")":
        return True
    if at - 2 < first or not _is_name(tokens[at - 1][1]):
        return False
    before = tokens[at - 2][1]
    return before in (b">", b"]") or (_is_name(before) and before != b"final")


def _names_spelled_when(tokens: Sequence[_Token]) -> Iterator[_Edit]:
    """`for (Branch when : all)`: `when` is a word only before a guard, so every other one gets a name's spelling."""
    guards = {guard for _, guard, end in _case_labels(tokens) if guard < end}
    for index, (start, text) in enumerate(tokens):
        if text == b"when" and index not in guards:
            yield start, start + len(text), b"wHen"


def _patterns(tokens: Sequence[_Token]) -> Iterator[_Run]:
    """The token runs holding patterns: every case label up to its guard, every record pattern after `instanceof`."""
    for first, guard, _ in _case_labels(tokens):
        yield first, guard
    for index, (_, text) in enumerate(tokens):
        if text != b"instanceof":
            continue
        at = index + 1
        while at < len(tokens) and (_is_name(tokens[at][1]) or tokens[at][1] == b"."):
            at += 1
        if at < len(tokens) and tokens[at][1] == b"(":
            yield index + 1, _closing(tokens, at) + 1


def _dotted(tokens: Sequence[_Token], at: int) -> bool:
    """Whether the name at a token goes on behind a dot."""
    return tokens[at + 1][1] == b"." and _is_name(tokens[at][1]) and _is_name(tokens[at + 2][1])


def _qualified_record_patterns(tokens: Sequence[_Token]) -> Iterator[_Edit]:
    """`case Rule.Cooldown(int turns)`: the grammar takes a plain name there, so the dots become part of one."""
    for first, end in _patterns(tokens):
        at = first
        while at < end:
            dots = []
            while at + 2 < end and _dotted(tokens, at):
                dots.append(tokens[at + 1][0])
                at += 2
            if dots and at + 1 < end and tokens[at + 1][1] == b"(":
                yield from ((dot, dot + 1, b"_") for dot in dots)
            at += 1


def _several_patterns(tokens: Sequence[_Token]) -> Iterator[_Edit]:
    """`case Suspended _, Paced _`: the grammar takes one pattern or many expressions; a type alone reads as those."""
    for first, end, _ in _case_labels(tokens):
        elements: list[list[_Token]] = [[]]
        depth = 0
        for token in tokens[first:end]:
            depth += (token[1] in (b"(", b"<")) - (token[1] in (b")", b">"))
            if token[1] == b"," and depth == 0:
                elements.append([])
            else:
                elements[-1].append(token)
        if len(elements) < 2:
            continue
        for element in elements:
            if len(element) < 2 or element[-1][1] != b"_" or element[-2][1] == b".":
                continue
            named = 1
            while named + 1 < len(element) and element[named][1] == b".":
                named += 2
            yield from ((start, start + len(text), None) for start, text in element[named:])


def _text_blocks(tokens: Sequence[_Token]) -> Iterator[_Edit]:
    """A text block's `//` or `/*` behind an escape: the grammar opens a comment there, so the text is blanked."""
    for start, text in tokens:
        if text.startswith(b'"""') and b"\\" in text:
            yield start + 3, start + len(text) - 3, None


_RULES: tuple[Callable[[Sequence[_Token]], Iterator[_Edit]], ...] = (
    _annotated_varargs,
    _names_spelled_when,
    _qualified_record_patterns,
    _several_patterns,
    _text_blocks,
)


# ---- the preprocessor ----------------------------------------------------


def _condition_end(tokens: Sequence[_Token], at: int) -> int:
    """The index past the condition of an `#if` or `#elif` starting at `at`; what follows may stand on its line."""
    while at < len(tokens):
        while at < len(tokens) and tokens[at][1] in _SIGNS:
            at += 1
        if at < len(tokens) and tokens[at][1] == b"(":
            at = _closing(tokens, at)
        # A symbol takes the dots written into it (`java.version`), never a member call after a space.
        while at + 2 < len(tokens) and tokens[at + 1] == (_width(tokens[at]), b"."):
            at += 2
        at += 1
        if at >= len(tokens) or tokens[at][1] not in _CONDITION_OPERATORS:
            return at
        at += 1
    return at


def _width(token: _Token) -> int:
    """The byte offset right after a token."""
    return token[0] + len(token[1])


def _holds_without_symbols(condition: Sequence[_Token]) -> bool:
    """Whether a condition surely holds where no symbol is defined: one name, negated an odd number of times."""
    names = [text for _, text in condition if text != b"!"]
    return len(names) == 1 and _is_name(names[0]) and len(condition) % 2 == 0


@dataclass
class _OpenChain:
    """An `#if` whose `#endif` is still to come."""

    branches: list[_Run] = field(default_factory=list)
    start: int = 0
    #: Whether the branch being read is the one a compile without any symbol takes, and whether one was already.
    plain: bool = False
    decided: bool = False

    def open(self, start: int, *, plain: bool) -> None:
        """Start a branch at a token."""
        self.start = start
        self.plain = plain and not self.decided
        self.decided |= plain

    def close(self, end: int) -> None:
        """End the branch before a token, keeping it when it holds code."""
        if self.start < end:
            self.branches.insert(0 if self.plain else len(self.branches), (self.start, end))


@dataclass
class _Preprocessor:
    """The preprocessor directives of a source and the branches between them, all as token runs."""

    directives: list[_Run] = field(default_factory=list)
    #: The branches of each `#if` that hold code, the one a compile without any symbol takes first (the JVM's here).
    chains: list[list[_Run]] = field(default_factory=list)

    @classmethod
    def of(cls, tokens: Sequence[_Token]) -> _Preprocessor:
        """Read the directives; one that opens or closes nothing is a directive all the same."""
        found = cls()
        opened: list[_OpenChain] = []
        at = 0
        while at + 1 < len(tokens):
            word = tokens[at + 1][1]
            if tokens[at][1] != b"#" or word not in _DIRECTIVES:
                at += 1
                continue
            end = _condition_end(tokens, at + 2) if word in _CONDITIONAL else at + 2 + (word in _ONE_WORD)
            found.directives.append((at, end))
            if word == b"if":
                opened.append(_OpenChain())
            elif opened and word not in _ONE_WORD:
                opened[-1].close(at)
            if opened and word not in _ONE_WORD:
                opened[-1].open(end, plain=word == b"else" or _holds_without_symbols(tokens[at + 2 : end]))
            if opened and word == b"endif":
                found.chains.append(opened.pop().branches)
            at = end
        return found

    def code(self, tokens: Sequence[_Token]) -> list[_Token]:
        """The tokens without the directives, every branch kept."""
        if not self.directives:
            return list(tokens)
        dropped = {index for first, end in self.directives for index in range(first, end)}
        return [token for index, token in enumerate(tokens) if index not in dropped]


class _Rewrite:
    """The texts one rejected source is parsed from instead."""

    def __init__(self, source: bytes) -> None:
        """Collect the edits every rule makes, the directives blanked with them."""
        self.source = source
        self.tokens = _tokens(source)
        self.preprocessor = _Preprocessor.of(self.tokens)
        self.edits = [edit for rule in _RULES for edit in rule(self.tokens)]
        self.edits.extend(self._blanked(run) for run in self.preprocessor.directives)

    def _blanked(self, run: _Run) -> _Edit:
        """The edit blanking a run of tokens."""
        first, end = run
        return self.tokens[first][0], _width(self.tokens[end - 1]), None

    def text(self, dropped: Sequence[_Run] = ()) -> bytes:
        """The source with every edit made and the dropped branches blanked, line breaks kept."""
        text = bytearray(self.source)
        for start, end, instead in (*self.edits, *map(self._blanked, dropped)):
            text[start:end] = _VISIBLE.sub(b" ", text[start:end]) if instead is None else instead
        return bytes(text)


# ---- parsing -------------------------------------------------------------


def _damage(tree: Tree) -> int:
    """How much of a source its tree could not read: the bytes of every error, and one for every token made up."""
    damage = 0
    pending = [tree.root_node]
    while pending:
        node = pending.pop()
        if node.is_missing:
            damage += 1
        elif node.is_error:
            damage += max(node.end_byte - node.start_byte, 1)
        elif node.has_error:
            pending.extend(node.children)
    return damage


class JavaParser:
    """The bundled Java grammar, parsing what it rejects once more from a rewritten text of the same length."""

    def __init__(self, grammar: Parser) -> None:
        """Wrap the grammar's own parser."""
        self.grammar = grammar

    def parse(self, source: bytes) -> Tree:
        """Parse a source; the tree with the least it could not read is the answer.

        Both branches of an `#if` are read where the text around them allows it (two declarations, two statements).
        Where they are two ways of writing one thing (a type's header, an argument), only the one a compile without
        any symbol takes is kept, which is what the compiler facts describe too.

        AIDEV-NOTE: every `#if` read by its first branch alone is parsed before any is tried by itself: where that reads
        no better, no `#if` is what the grammar stumbles on, and a try for each would parse a file of 400 of them 800
        times.
        """
        best = self.grammar.parse(source)
        # A pattern read as a call damages nothing `_damage` sees; counted, it loses to any text read without an error.
        damage = _damage(best) + (_PATTERN_AS_CALL.search(source) is not None)
        if damage == 0:
            return best
        rewrite = _Rewrite(source)
        if not rewrite.edits:
            return best
        dropped: list[_Run] = []

        def reads_better_without(branches: list[_Run]) -> bool:
            nonlocal best, damage
            tree = self.grammar.parse(rewrite.text([*dropped, *branches]))
            left = _damage(tree)
            if left >= damage:
                return False
            best, damage = tree, left
            dropped.extend(branches)
            return True

        reads_better_without([])
        chains = [branches for branches in rewrite.preprocessor.chains if len(branches) > 1]
        if damage == 0 or not chains:
            return best
        reachable = _damage(self.grammar.parse(rewrite.text([run for _, *others in chains for run in others])))
        for branches in chains:
            for kept in branches:
                if damage <= reachable or reads_better_without([branch for branch in branches if branch != kept]):
                    break
        return best


@cache
def java_parser() -> JavaParser | None:
    """Return the Java parser every reader shares, or None when the grammar is unavailable."""
    try:
        return JavaParser(get_parser("java"))
    except (LanguageNotFoundError, UnsupportedPlatformError):
        logger.warning("No bundled tree-sitter Java grammar on this platform; Java is not parsed")
    except Exception:
        logger.error("Uncaught exception while loading the Java grammar", exc_info=True)
    return None


# ---- what a parse has to hold --------------------------------------------


@dataclass(frozen=True, slots=True)
class DeclaredBody:
    """One member with a body as the source's braces show it, all as byte offsets."""

    #: The member's name behind its types': `Outer.Inner.member`.
    name: str
    #: Where the declaration starts, its annotations included.
    start: int
    #: The body, braces included; an initializer is its own body, as the clone units have it.
    body_start: int
    body_end: int


def declared_bodies(source: bytes) -> list[DeclaredBody] | None:
    """Every method, constructor and initializer with a body, read off the braces alone, independent of the grammar.

    Members of anonymous and local classes are left out, as the clone units leave them out.

    :param source: The file's bytes.
    :return: The members in source order, or None when the braces do not pair and nothing can be said.
    """
    tokens = _tokens(source)
    if b"#" in source:
        tokens = _Preprocessor.of(tokens).code(tokens)
    scan = _BodyScan(tokens)
    if scan.partner is None:
        return None
    scan.members(0, len(tokens), "", in_type=False)
    return scan.found


class _BodyScan:
    """Reads type bodies member by member, stepping over every body, argument list and initial value whole."""

    def __init__(self, tokens: list[_Token]) -> None:
        """Pair every bracket of the source."""
        self.tokens = tokens
        self.found: list[DeclaredBody] = []
        self.partner: dict[int, int] | None = self._pairs()

    def _pairs(self) -> dict[int, int] | None:
        """The closing bracket of every opening one, or None when they do not pair."""
        partner: dict[int, int] = {}
        opened: list[int] = []
        closers = frozenset(_CLOSERS.values())
        for index, (_, text) in enumerate(self.tokens):
            if text in _CLOSERS:
                opened.append(index)
            elif text in closers:
                if not opened or _CLOSERS[self.tokens[opened[-1]][1]] != text:
                    return None
                partner[opened.pop()] = index
        return None if opened else partner

    def _past(self, at: int) -> int:
        """The index after a token, or after the whole bracket it opens."""
        assert self.partner is not None
        return self.partner.get(at, at) + 1

    def members(self, at: int, end: int, owner: str, *, in_type: bool = True) -> None:
        """Read the declarations between two tokens, each from its first token to its body or its semicolon."""
        first = at
        while at < end:
            text = self.tokens[at][1]
            if text == b"=":
                while at < end and self.tokens[at][1] != b";":
                    at = self._past(at)
            elif text == b"{" and self.tokens[at - 1][1] != b"default":
                self._declaration(first, at, owner, in_type=in_type)
                at = first = self._past(at)
                continue
            if at < end and self.tokens[at][1] == b";":
                at = first = at + 1
                continue
            at = self._past(at)

    def _enum(self, at: int, end: int, owner: str) -> None:
        """Read an enum's constants up to their semicolon, a constant's body as members of the enum, then the rest."""
        while at < end and self.tokens[at][1] != b";":
            if self.tokens[at][1] == b"{":
                self.members(at + 1, self._past(at) - 1, owner)
            at = self._past(at)
        self.members(at + 1, end, owner)

    def _header(self, first: int, brace: int) -> list[int]:
        """The tokens of a declaration before its body, without its annotations and what stands inside its brackets."""
        header = []
        at = first
        while at < brace:
            if self.tokens[at][1] == b"@" and self.tokens[at + 1][1] != b"interface":
                at += 2
                while at + 1 < brace and self.tokens[at][1] == b".":
                    at += 2
                if self.tokens[at][1] == b"(":
                    at = self._past(at)
                continue
            header.append(at)
            at = self._past(at)
        return header

    def _declaration(self, first: int, brace: int, owner: str, *, in_type: bool) -> None:
        """Record what one `{` opens: a type's members, a callable's body or an initializer."""
        end = self._past(brace) - 1
        header = self._header(first, brace)
        texts = [self.tokens[index][1] for index in header]
        prefix = f"{owner}." if owner else ""
        for position, text in enumerate(texts[:-1]):
            # `record` is a word only before a name: `Row record(...)` is a method.
            if text in _TYPE_KEYWORDS and _is_name(texts[position + 1]):
                inner = prefix + texts[position + 1].decode("utf-8", "replace")
                if text == b"enum":
                    self._enum(brace + 1, end, inner)
                else:
                    self.members(brace + 1, end, inner)
                return
        if b"(" in texts[1:]:
            name = texts[texts.index(b"(") - 1]
        elif not in_type:
            return  # a module's directives, or a file that is no Java
        elif not texts or texts == [b"static"]:
            name = None
        else:
            name = texts[-1]  # a record's compact constructor
        start = self.tokens[header[0] if name is None and header else brace][0]
        shown = "<initializer>" if name is None else name.decode("utf-8", "replace")
        self.found.append(DeclaredBody(prefix + shown, self.tokens[first][0], start, _width(self.tokens[end])))


__all__ = ["DeclaredBody", "JavaParser", "declared_bodies", "java_parser"]
