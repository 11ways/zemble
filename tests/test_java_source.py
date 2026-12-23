"""Java the bundled grammar rejects, read whole by the graph, the clone units and the chunker."""

from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from semble_grammars import get_parser

from zemble.chunking import chunk_source
from zemble.chunking.capsule import FileContext, capsule
from zemble.chunking.core import chunk_with_tree
from zemble.dedup.units import extract_units
from zemble.graph.java import extract_java_file
from zemble.graph.model import EdgeKind, SymbolKind
from zemble.languages.java_source import JavaParser, declared_bodies


@dataclass(frozen=True)
class _Rejected:
    """A source holding one construct the grammar rejects, and what its readers must find in it."""

    source: str
    #: Every method with a body: its name, first line and last.
    methods: tuple[tuple[str, int, int], ...]
    #: Edges written in or behind the construct: kind, name, line and the declared type of a call's receiver.
    edges: tuple[tuple[EdgeKind, str, int, str | None], ...] = ()


_REJECTED = {
    "an annotation before varargs": _Rejected(
        """class Names {
    static void require(@NonNull Grant grant,
            @NonNull String @NonNull ... names) {
        if (!grant.covers(names)) throw new Refused(grant.id(), names);
    }
    void after() { run(); }
}
""",
        (("require", 2, 5), ("after", 6, 6)),
        ((EdgeKind.CALLS, "covers", 4, "Grant"),),
    ),
    "annotations on an array's varargs": _Rejected(
        """class Parts {
    static byte @NonNull [] joined(byte @NonNull [] @NonNull ... parts) {
        Output out = new Output(Arrays.stream(parts).mapToInt(part -> part.length).sum());
        for (byte[] part : parts) out.write(part);
        return out.bytes();
    }
    void after() { run(); }
}
""",
        (("joined", 2, 6), ("after", 7, 7)),
        ((EdgeKind.CALLS, "write", 4, "Output"),),
    ),
    "when as a loop's variable beside a guard": _Rejected(
        """class Branches {
    int count(Match match) {
        for (Branch when : match.branches()) {
            for (Unit child : when.body()) {
                walk(child);
            }
        }
        return switch (match) {
            case Exact exact when exact.size() > 1 -> 1;
            case Loose when when when.any() -> 2;
            default -> 0;
        };
    }
    void after() { run(); }
}
""",
        (("count", 2, 13), ("after", 14, 14)),
        ((EdgeKind.CALLS, "body", 4, "Branch"), (EdgeKind.CALLS, "any", 10, "Loose")),
    ),
    "when as a pattern's name": _Rejected(
        """class Shapes {
    void shape(Object step) {
        if (step instanceof Steps<?> when && !when.isEmpty()) put(when);
    }
    void after() { run(); }
}
""",
        (("shape", 2, 4), ("after", 5, 5)),
        ((EdgeKind.CALLS, "isEmpty", 3, "Steps"),),
    ),
    "record patterns of nested records": _Rejected(
        """class Rules {
    boolean holds(Object rule) {
        if (rule instanceof Spot.Cell(UUID map, Grid cell) && cell.free()) return true;
        return switch (rule) {
            case Rule.Cooldown(int turns) -> turns > 1;
            case Pair(Rule.Once(var first), Rule.Always()) when first.holds(2) -> true;
            default -> false;
        };
    }
    void after() { run(); }
}
""",
        (("holds", 2, 9), ("after", 10, 10)),
        (
            (EdgeKind.REFERENCES_TYPE, "Spot.Cell", 3, None),
            (EdgeKind.CALLS, "free", 3, "Grid"),
            (EdgeKind.REFERENCES_TYPE, "Rule.Cooldown", 5, None),
            (EdgeKind.REFERENCES_TYPE, "Pair", 6, None),
            (EdgeKind.REFERENCES_TYPE, "Rule.Once", 6, None),
            (EdgeKind.REFERENCES_TYPE, "Rule.Always", 6, None),
        ),
    ),
    "a record pattern that reads as a call": _Rejected(
        """class Targets {
    void write(Target target) {
        switch (target) {
            case Target.Nothing() -> clear();
            case Target.Entries(List<Entry> entries) -> entries.forEach(this::add);
        }
    }
    void after() { run(); }
}
""",
        (("write", 2, 7), ("after", 8, 8)),
        (
            (EdgeKind.REFERENCES_TYPE, "Target.Nothing", 4, None),
            (EdgeKind.REFERENCES_TYPE, "Target.Entries", 5, None),
            (EdgeKind.CALLS, "forEach", 5, "List"),
        ),
    ),
    "several patterns in one label": _Rejected(
        """class States {
    int code(Status status) {
        return switch (status) {
            case Status.Paced _, Status.Busy<?> _, Idle _ -> 1;
            case Status.Done done -> done.code();
        };
    }
    void after() { run(); }
}
""",
        (("code", 2, 7), ("after", 8, 8)),
        (
            (EdgeKind.REFERENCES_TYPE, "Status.Paced", 4, None),
            (EdgeKind.REFERENCES_TYPE, "Status.Busy", 4, None),
            (EdgeKind.REFERENCES_TYPE, "Idle", 4, None),
            (EdgeKind.CALLS, "code", 5, "Status.Done"),
        ),
    ),
    "a comment opener in a text block": _Rejected(
        '''class Pages {
    String page() {
        return """
            first \\n /* second
            """;
    }
    /* a comment of its own */
    void after() { run(); }
}
''',
        (("page", 2, 6), ("after", 8, 8)),
    ),
    "#if around imports, members and statements": _Rejected(
        """package app;
#if IS_TEAVM
import app.Browser;
#else
import app.Server;
#endif
class Seam {
    #if !IS_TEAVM
    void register() {
        run();
    }
    #endif
    int size() {
        #if IS_TEAVM
        return Browser.size();
        #else
        return Server.size();
        #endif
    }
    #if java.version >= 17 && LEVEL > -1
    void modern() { run(); }
    #endif
}
""",
        (("register", 9, 11), ("size", 13, 19), ("modern", 21, 21)),
        ((EdgeKind.CALLS, "size", 15, "Browser"), (EdgeKind.CALLS, "size", 17, "Server")),
    ),
    # One thing said twice cannot be read twice: the branch a compile without any symbol takes is the one read.
    "#if between two headers and inside an argument": _Rejected(
        """abstract class Element
        #if IS_TEAVM
        extends BrowserElement
        #else
        extends ServerElement implements Html
        #endif {
    static final Seam<Clock> CLOCK = Seam.of(Clock.class,
        #if IS_TEAVM BrowserClock.INSTANCE #elif (JVM && !OLD) NewClock.INSTANCE #else JvmClock.INSTANCE #endif);
    void after() { run(); }
}
""",
        (("after", 9, 9),),
        (
            (EdgeKind.EXTENDS, "ServerElement", 5, None),
            (EdgeKind.IMPLEMENTS, "Html", 5, None),
            (EdgeKind.CALLS, "of", 7, "Seam"),
            (EdgeKind.REFERENCES_TYPE, "JvmClock", 8, None),
        ),
    ),
}


@pytest.mark.parametrize("construct", _REJECTED)
def test_a_construct_the_grammar_rejects_is_read_whole(construct: str) -> None:
    """The graph and the clone units hold every method where the file has it, and the graph what the construct says."""
    row = _REJECTED[construct]
    data = row.source.encode()
    raw = get_parser("java").parse(data).root_node
    assert raw.has_error or "(switch_label (method_invocation" in str(raw), (
        "the grammar reads this by itself now: drop its rule from zemble.languages.java_source"
    )
    extraction = extract_java_file(data, "src/main/java/A.java")
    callables = [s for s in extraction.symbols if s.kind in (SymbolKind.METHOD, SymbolKind.CONSTRUCTOR)]
    assert tuple((s.name, s.start_line, s.end_line) for s in callables) == row.methods, "the graph's methods"
    units = extract_units(data, "src/main/java/A.java", min_tokens=1, windows=False)
    found = tuple((unit.name.split(".")[-1], unit.start_line, unit.end_line) for unit in units)
    assert found == row.methods, "the clone units"
    edges = {(edge.kind, edge.dst_name, edge.line, edge.receiver_type) for edge in extraction.edges}
    assert set(row.edges) <= edges, "what the construct refers to and calls"
    invented = {name for kind, name, *_ in edges if kind is EdgeKind.CALLS} & {
        "Cell",
        "Cooldown",
        "Nothing",
        "IS_TEAVM",
    }
    assert not invented, "and nothing the recovery used to make up"


def test_the_text_the_grammar_gets_instead_shows_nowhere() -> None:
    """Signatures, capsules and chunks are cut from the file's own text."""
    varargs = _REJECTED["an annotation before varargs"].source.replace("...", "@Size(min = 1) ...")
    names = extract_java_file(varargs.encode(), "A.java")
    signature = next(symbol.signature for symbol in names.symbols if symbol.name == "require")
    assert signature == "void require(@NonNull Grant grant, @NonNull String @NonNull @Size(min = 1) ... names)", (
        "the graph"
    )

    source = "class Gate {\n    @Ask boolean open(Moment when) { return when.now(); }\n" + varargs.partition("\n")[2]
    assert get_parser("java").parse(source.encode()).root_node.has_error, "setup: the file is a rejected one"
    chunks = chunk_source(source, "src/main/java/Gate.java", "java")
    assert "".join(chunk.content for chunk in chunks) == source.rstrip("\n"), "the chunks' text"
    parsed = chunk_with_tree(source, "java", 750)
    assert parsed is not None, "setup: Java is parsed"
    context = FileContext(file_path="Gate.java", source=source, language="java", root=parsed[1])
    said = capsule(replace(chunks[0], start_line=2), context)
    assert said.endswith("class Gate | @Ask | boolean open(Moment when)"), f"the capsule: {said}"


def test_an_error_no_directive_makes_is_not_sought_in_each_of_them() -> None:
    """A file of many `#if` with a mistake elsewhere is parsed a few times, not once for every branch of each."""

    class Counting:
        parses = 0

        def parse(self, source: bytes) -> object:
            self.parses += 1
            return get_parser("java").parse(source)

    grammar = Counting()
    member = "    int a() {\n    #if IS_TEAVM\n        return 1;\n    #else\n        return 2;\n    #endif\n    }\n"
    source = "class Many {\n" + member * 50 + "    int broken( { }\n}\n"
    tree = JavaParser(grammar).parse(source.encode())
    assert tree.root_node.has_error, "setup: the mistake stays one"
    assert grammar.parses <= 3, "the file as it is, with every branch, and with the first of each"


def test_the_members_a_source_declares_are_read_off_its_braces(graph_fixture_root: Path) -> None:
    """The brace scan, which tells what a broken parse lost, finds exactly what the grammar finds in sound files."""

    def spans(path: Path) -> tuple[set, set]:
        source = path.read_bytes()
        found = declared_bodies(source)
        assert found is not None, f"{path.name}: its braces pair"
        units = extract_units(source, path.name, min_tokens=1, windows=False)
        lines = {(b.name, source.count(b"\n", 0, b.start) + 1, source.count(b"\n", 0, b.body_end) + 1) for b in found}
        return lines, {(unit.name, unit.start_line, unit.end_line) for unit in units}

    # 1. Every Java fixture of the suite: records, enums with bodies, annotation types, nested, local, anonymous types.
    sources = sorted(graph_fixture_root.rglob("*.java")) + sorted(
        Path(__file__).parent.rglob("fixtures/dedup*/**/*.java")
    )
    assert len(sources) > 20, "setup: the fixtures are found"
    for path in sources:
        scanned, read = spans(path)
        assert scanned == read, path.name

    # 2. The shapes a brace scan can mistake for a member, or a member for something else.
    odd = """@Tags({"a", "b"}) enum Kind {
    @Old A(1) { int cost() { return 1; } }, B { }, C;
    static { boot(); }
    { ready(); }
    int[] sizes = { 1, 2 };
    Runnable task = () -> { run(); };
    Kind(int... from) { this(); }
    @interface Mark { String[] value() default { "x" }; class Inside { void deep() { } } }
    record Row(int a) { Row { check(a); } static <T extends Row> T of(T row) throws IOException { return row; } }
    char brace() { char c = '{'; String s = "}"; /* { */ return c; } // }
}
"""
    found = declared_bodies(odd.encode())
    assert found is not None and [body.name for body in found] == [
        "Kind.cost",
        "Kind.<initializer>",
        "Kind.<initializer>",
        "Kind.Kind",
        "Kind.Mark.Inside.deep",
        "Kind.Row.Row",
        "Kind.Row.of",
        "Kind.brace",
    ], "step 2: each member once, under its type"
    names = [unit.name for unit in extract_units(odd.encode(), "Kind.java", min_tokens=1, windows=False)]
    assert names == [body.name for body in found], "step 2: and the clone units agree"

    # 3. Braces that do not pair say nothing, rather than something wrong.
    assert declared_bodies(b"class A { void a() { ( } }") is None, "step 3"
