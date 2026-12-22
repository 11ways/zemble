"""Behaviour journeys proving an incremental refresh lands where a full rebuild would.

An incremental build reads a fraction of the workspace: only the changed files' symbols, only
the names their edges write, only the facts files whose coverage it is re-resolving. Every one
of those narrowings is a chance to leave a stale edge behind, and none of them is visible in a
count. So each step here applies one edit, refreshes, and compares the whole `symbols` and
`edges` tables against a from-scratch build of the very same tree.

The journey runs twice, once through each :class:`SymbolLookup`: the two must be
indistinguishable, since which one a build picks is a cost decision and nothing else.
"""

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pytest

from zemble.graph.dependents import NameMove, Owed
from zemble.graph.java import extract_java_file
from zemble.graph.store import GraphStats, build_graph, connect

CIRCLE = "src/main/java/com/example/core/Circle.java"
HELPERS = "src/main/java/com/example/util/Helpers.java"
TRAVERSAL = "src/main/java/com/example/core/Traversal.java"
CALLER = "src/main/java/com/example/app/Caller.java"

TEMPLATE = "src/common/templates/widget-display/markdown.hwk"
CARD = "src/common/templates/components/card.hwk"
PANEL = "src/common/templates/components/panel.hwk"
GENERATED_ROOT = "build/generated-sources/hawkeye/common/java/be/elevenways/hawkeye/generated"
TPL = f"{GENERATED_ROOT}/zenitwidget/Tpl_WidgetDisplayMarkdown.java"
SERIALIZERS = f"{GENERATED_ROOT}/zenitwidget/HawkeyeClassSerializers.java"
TAG_IMPL = f"{GENERATED_ROOT}/tags/demo/DemoCardImpl.java"
PANEL_IMPL = f"{GENERATED_ROOT}/tags/demo/DemoPanelImpl.java"
FACTS = ".zemble/facts/javac.jsonl"

RENDER_ROOT = (
    "be.elevenways.hawkeye.generated.zenitwidget.Tpl_WidgetDisplayMarkdown"
    "#renderRoot(be.elevenways.hawkeye.common.render.RenderContext)"
)
TAG_RENDER = "be.elevenways.hawkeye.generated.tags.demo.DemoCardImpl#render()"
RENDER = "com.example.ui.WidgetFunctions#render(java.lang.String)"
LOCALIZED_CONFIG = "com.example.ui.WidgetFunctions#localizedConfig(java.lang.Object,java.lang.String)"
FUNCTIONS = "src/common/java/com/example/ui/WidgetFunctions.java"


@pytest.fixture(params=[1, 1_000_000], ids=["file-by-file", "one-batch"])
def either_batching(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Run every build of a journey one file per batch forgetting every lookup between them, or as one batch."""
    monkeypatch.setattr("zemble.graph.store._BATCH_FILES", request.param)
    if request.param == 1:
        monkeypatch.setattr("zemble.graph.lookup.HELD_SYMBOLS", 0)
        monkeypatch.setattr("zemble.graph.facts.HELD_SYMBOLS", 0)
    return request.param


#: The derived tables a refresh must leave exactly as a full rebuild writes them; the files
#: table only by its measurements, since its stamps differ between the two trees.
_TABLES = {
    "symbols": "SELECT * FROM symbols",
    "edges": "SELECT * FROM edges",
    "decl_keys": "SELECT * FROM decl_keys",
    "symbol_metrics": "SELECT * FROM symbol_metrics",
    "files": "SELECT path, lines, comment_lines FROM files",
}


def _tables(root: Path) -> dict[str, Counter]:
    """Return the graph's derived tables as multisets, which is what identity means here.

    Row ORDER carries no meaning - an incremental build reinserts a file's rows at the end of
    the table - so the tables are compared as bags of rows and nothing else.
    """
    connection = connect(str(root))
    try:
        return {table: Counter(tuple(row) for row in connection.execute(query)) for table, query in _TABLES.items()}
    finally:
        connection.close()


def _measured(root: Path, relative: str) -> dict[str, tuple]:
    """The measurement rows a graph holds for one file's callables, by symbol id."""
    connection = connect(str(root))
    try:
        rows = connection.execute("SELECT * FROM symbol_metrics WHERE symbol_id LIKE ?", (f"{relative}#%",)).fetchall()
        return {row["symbol_id"]: tuple(row) for row in rows}
    finally:
        connection.close()


def _assert_matches_full_rebuild(workspace: Path, scratch: Path, step: str) -> None:
    """Build the same tree from nothing elsewhere and demand the same tables."""
    fresh = scratch / f"fresh-{step.replace(' ', '-')}"
    shutil.copytree(workspace, fresh)
    build_graph(str(fresh))
    incremental, rebuilt = _tables(workspace), _tables(fresh)
    for table in incremental:
        missing = rebuilt[table] - incremental[table]
        extra = incremental[table] - rebuilt[table]
        assert not missing, f"{step}: the refresh is missing {len(missing)} {table} row(s): {list(missing)[:3]}"
        assert not extra, f"{step}: the refresh kept {len(extra)} stale {table} row(s): {list(extra)[:3]}"


def _write(workspace: Path, relative: str, text: str) -> Path:
    """Write a workspace file and hand back its path."""
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_java_edit_journey_matches_a_full_rebuild(
    graph_fixture_root: Path, graph_cache: Path, tmp_path: Path, either_batching: int
) -> None:
    """A rename, a package move, a deletion and a new caller each refresh to the full answer."""
    workspace = tmp_path / "ws"
    shutil.copytree(graph_fixture_root, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 0 first build")

    # 1. Renaming a method moves the name-to-declaration map, so its callers re-resolve.
    circle = workspace / CIRCLE
    circle.write_text(circle.read_text(encoding="utf-8").replace("scale", "resize"), encoding="utf-8")
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 1 rename")
    resized = _measured(workspace, CIRCLE)
    assert any(".resize(" in symbol_id for symbol_id in resized), "step 1: the renamed method is measured"
    assert not any(".scale(" in symbol_id for symbol_id in resized), "step 1: the old name's rows are replaced"

    # 2. Moving a class to another package: every importer's scope answer changes.
    helpers = (workspace / HELPERS).read_text(encoding="utf-8")
    (workspace / HELPERS).unlink()
    moved = "src/main/java/com/example/extra/Helpers.java"
    _write(workspace, moved, helpers.replace("package com.example.util;", "package com.example.extra;"))
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 2 move")

    # 3. Deleting a file takes its symbols and edges with it, named through the change set.
    (workspace / TRAVERSAL).unlink()
    build_graph(str(workspace), changed_paths=[workspace / TRAVERSAL])
    _assert_matches_full_rebuild(workspace, scratch, "step 3 delete")
    assert _measured(workspace, TRAVERSAL) == {}, "step 3: a deleted file's measurements go with it"

    # 4. A new file appears, and only the watcher's word says so.
    caller = _write(
        workspace,
        CALLER,
        "package com.example.app;\n\n"
        "import com.example.extra.Helpers;\n\n"
        "public class Caller {\n"
        "    public double twice(double value) {\n"
        "        return Helpers.twice(value);\n"
        "    }\n"
        "}\n",
    )
    build_graph(str(workspace), changed_paths=[caller])
    _assert_matches_full_rebuild(workspace, scratch, "step 4 add")

    # 5. Undoing the rename puts the workspace back, and the graph with it.
    circle.write_text(circle.read_text(encoding="utf-8").replace("resize", "scale"), encoding="utf-8")
    build_graph(str(workspace), changed_paths=[circle])
    _assert_matches_full_rebuild(workspace, scratch, "step 5 undo")

    # 6. An overload no call site can pick (another arity) moves the name, yet only its own file re-resolves.
    extra = workspace / moved
    one = "    public static double twice(double value) {\n"
    two = "    public static double twice(double value, double times) {\n        return value * times;\n    }\n\n"
    extra.write_text(extra.read_text(encoding="utf-8").replace(one, two + one), encoding="utf-8")
    stats = build_graph(str(workspace), changed_paths=[extra])
    _assert_matches_full_rebuild(workspace, scratch, "step 6 other-arity overload")
    assert stats.reresolved_files == 1, "step 6: a one-argument call cannot reach a two-argument overload"

    # 7. An overload of the arity its callers write is asked about at every one of them, and re-resolves the two that
    #    were sure. The two that already guessed between two methods of that name only count a third, where they are.
    three = "    public static int twice(int value) {\n        return value * 2;\n    }\n\n"
    extra.write_text(extra.read_text(encoding="utf-8").replace(one, three + one), encoding="utf-8")
    stats = build_graph(str(workspace), changed_paths=[extra])
    _assert_matches_full_rebuild(workspace, scratch, "step 7 same-arity overload")
    assert stats.asked_edges == 4, "step 7: the calls of twice(x) in the four files the overload can reach"
    assert stats.reresolved_files == 3, "step 7: the overload's file and the two callers that changed their answer"

    # 8. A field of the name is reached by no call: only the field's own file re-resolves.
    field = "    public static final double twice = 2;\n\n"
    extra.write_text(extra.read_text(encoding="utf-8").replace(one, field + one), encoding="utf-8")
    stats = build_graph(str(workspace), changed_paths=[extra])
    _assert_matches_full_rebuild(workspace, scratch, "step 8 same-named field")
    assert stats.reresolved_files == 1, "step 8: a call never resolves to a field"


def _edge_rowids(root: Path) -> dict[str, list[int]]:
    """The rowids of the edge rows a graph stores for each file."""
    connection = connect(str(root))
    try:
        found: dict[str, list[int]] = {}
        query = "SELECT f.text, e.rowid FROM edge_rows e JOIN refs f ON f.key = e.file ORDER BY e.rowid"
        for path, rowid in connection.execute(query):
            found.setdefault(path, []).append(rowid)
        return found
    finally:
        connection.close()


def test_a_dependent_file_keeps_the_rows_it_had(
    graph_fixture_root: Path, graph_cache: Path, tmp_path: Path, either_batching: int
) -> None:
    """A file re-resolved because a name it wrote moved is rewritten where it differs, not deleted and inserted."""
    workspace = tmp_path / "ws"
    shutil.copytree(graph_fixture_root, workspace)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    build_graph(str(workspace))
    before = _edge_rowids(workspace)

    # An overload of the arity its callers write re-resolves every one of them.
    helpers = workspace / HELPERS
    one = "    public static double twice(double value) {\n"
    three = "    public static int twice(int value) {\n        return value * 2;\n    }\n\n"
    helpers.write_text(helpers.read_text(encoding="utf-8").replace(one, three + one), encoding="utf-8")
    stats = build_graph(str(workspace), changed_paths=[helpers])
    _assert_matches_full_rebuild(workspace, scratch, "an overload its callers reach")
    assert stats.reresolved_files == 5, "the overload's file and the four files calling twice(x)"
    assert stats.kept_files == 3, "three callers kept their edge count"
    assert 0 < stats.rewritten_edges < sum(len(rows) for rows in before.values()), "only rows that differ are written"

    after = _edge_rowids(workspace)
    dependents = {path for path in before if path != HELPERS}
    resized = {path for path in dependents if len(after[path]) != len(before[path])}
    assert resized, "a caller that lost a derived edge is stored again whole"
    for path in sorted(dependents - resized):
        assert after[path] == before[path], f"{path} kept its edge count, so it keeps its rows"
    assert not {rowid for path in resized for rowid in after[path]} & {
        rowid for path in dependents - resized for rowid in after[path]
    }, "a file stored again takes no row a kept file holds"


def test_a_moved_name_reaches_only_the_edges_its_move_can_change() -> None:
    """Arity narrows Java calls alone; compiler facts keep a mapping that stayed; an older debt reaches every edge."""
    method = NameMove(lost=frozenset({"A#m(int)"}), arities=frozenset({1}))
    reach = method.reaches
    assert reach(dst_id="A#m(int)", arity=2, source="tree-sitter", java=True), "a lost target always re-resolves"
    assert not reach(dst_id="B#m(int,int)", arity=2, source="tree-sitter", java=True), "another arity cannot pick it"
    assert reach(dst_id=None, arity=1, source="tree-sitter", java=True), "the moved arity can"
    assert reach(dst_id="B#m(int,int)", arity=2, source=None, java=True) is False, "a NULL source is zemble's own"
    assert reach(dst_id="B#m()", arity=0, source="tree-sitter", java=False), "an explicit import ignores arity"
    assert not reach(dst_id="B#m(int)", arity=1, source="zemble-javac-facts", java=True), "a mapped fact stays"
    assert reach(dst_id=None, arity=1, source="zemble-javac-facts", java=True), "an unmapped fact may now map"
    constructor = NameMove(lost=frozenset(), arities=None)
    assert constructor.reaches(dst_id="Foo", arity=0, source="zemble-javac-facts", java=True), (
        "a type may lose its ctor"
    )
    assert NameMove.UNKNOWN.reaches(dst_id="B#m()", arity=0, source="zemble-javac-facts", java=True)
    assert Owed.from_json(json.dumps({"names": ["m"], "files": []})).names == {"m": NameMove.UNKNOWN}
    owed = Owed({"m": method, "n": constructor}, {"F.java"})
    assert Owed.from_json(owed.to_json()) == owed, "a recorded debt reads back as it was"
    assert (method | NameMove.UNKNOWN) == NameMove.UNKNOWN, "an unknown move absorbs a known one"


#: A world where one edit after another changes what an untouched file means, and nothing else in that file.
REACHED = {
    "base/Root.java": """package base;

public class Root {
    public int size() { return 0; }
}
""",
    "base/Other.java": """package base;

public class Other {
    public int size(int a) { return a; }
}
""",
    "base/Mid.java": """package base;

public class Mid extends Root {
}
""",
    "base/Leaf.java": """package base;

public class Leaf extends Mid {
    public int total() { return size(); }
}
""",
    "base/Heir.java": """package base;

public class Heir extends Root {
    public int depth() { return 1; }
}
""",
    "base/Palette.java": """package base;

public enum Palette {
    BLUE;
    public String tag() { return name(); }
}
""",
    "use/Reader.java": """package use;

import base.Leaf;

public class Reader {
    int read(Leaf leaf) { return leaf.size(); }
}
""",
    "use/Dotted.java": """package use;

import base.Palette;

public class Dotted {
    String tag() { return Palette.RED.tag(); }
    Object row() { return new Palette.Row(); }
}
""",
    "use/Statics.java": """package use;

import static base.Tools.*;

public class Statics {
    int twice() { return twice(2); }
}
""",
    "use/Bystander.java": """package use;

public class Bystander {
    int own() { return get(); }
    int get() { return 1; }
}
""",
    "base/Shape.java": """package base;

public interface Shape {
    int sides();
}
""",
    # An anonymous class of an interface is stored as implementing it, whichever word its source has.
    "use/Drawn.java": """package use;

import base.Shape;

public class Drawn {
    Shape square() {
        return new Shape() {
            public int sides() { return 4; }
        };
    }
}
""",
    "py/shop.py": "class Basket:\n    def total(self):\n        return 1\n",
    "py/till.py": """from py.shop import Purse as P


def pay(purse: P):
    return P().total()
""",
    # Its first mention of its subject is a type, the calls come later: an exercise edge names the first.
    "src/test/java/test/OtherTest.java": """package test;

import base.Other;

public class OtherTest {
    int zero() { return zero(1); }
    int zero(int a) { return a; }
    void takes(Other other) { }
    int asks() { return new Other().size(1); }
}
""",
    "src/test/java/test/WidgetTest.java": """package test;

public class WidgetTest {
    void nothing() { }
}
""",
}

#: Calls a member of `base.Root` through `Leaf` and `Mid`, writing the name of neither `Mid` nor `Root`.
REACHED_BELOW = """package use;

public class Below extends base.Leaf {
    int run() { return this.size(); }
}
"""


def test_every_way_an_edit_reaches_an_untouched_file_matches_a_full_rebuild(
    graph_cache: Path, tmp_path: Path, either_batching: int
) -> None:
    """Supertypes, dotted names, constants, static owners, overrides, tests and packages land where a rebuild does."""
    workspace, scratch = tmp_path / "ws", tmp_path / "scratch"
    scratch.mkdir()
    for relative, text in REACHED.items():
        _write(workspace, relative, text)
    build_graph(str(workspace))

    def edit(step: str, relative: str, text: str) -> tuple[set[str], GraphStats]:
        """Write one file, refresh, demand a rebuild's tables, and name the untouched files whose edges changed."""
        before = _edges_by_file(workspace)
        stats = build_graph(str(workspace), changed_paths=[_write(workspace, relative, text)])
        _assert_matches_full_rebuild(workspace, scratch, step)
        after = _edges_by_file(workspace)
        return {path for path in before | after if before.get(path) != after.get(path)} - {relative}, stats

    # 1. A supertype changes two levels above the receiver of a call: no name moved, yet the call loses its target.
    changed, _ = edit("step 1 reshaped", "base/Mid.java", REACHED["base/Mid.java"].replace("Root", "Other"))
    assert {"use/Reader.java", "base/Leaf.java"} <= changed, "step 1: the receiver's file and the heir's own call"
    changed, _ = edit("step 1b reshaped back", "base/Mid.java", REACHED["base/Mid.java"])
    assert {"use/Reader.java", "base/Leaf.java"} <= changed, "step 1b: and they find it again"

    # 2. A constant and a nested type appear, written only behind a dot.
    palette = REACHED["base/Palette.java"].replace("BLUE;", "BLUE, RED;\n    public static class Row { }")
    changed, _ = edit("step 2 dotted", "base/Palette.java", palette)
    assert changed == {"use/Dotted.java"}, "step 2: the file writing Palette.RED and Palette.Row"

    # 3. The owner of a wildcard static import appears: the bare call that meant it never writes its name.
    tools = "package base;\n\npublic class Tools {\n    public static int twice(int a) { return a * 2; }\n}\n"
    changed, _ = edit("step 3 static owner", "base/Tools.java", tools)
    assert changed == {"use/Statics.java"}, "step 3: the bare call finds it"

    # 4. A supertype gains a method an heir already declares: the heir overrides it without writing anything new.
    root = REACHED["base/Root.java"].replace("}\n}\n", "}\n    public int depth() { return 0; }\n}\n")
    changed, _ = edit("step 4 override", "base/Root.java", root)
    assert changed == {"base/Heir.java"}, "step 4: an OVERRIDES edge the heir's file did not have"

    # 5. The subject a test is named after appears; the test's file never writes it.
    changed, _ = edit("step 5 subject", "base/Widget.java", "package base;\n\npublic class Widget {\n}\n")
    assert changed == {"src/test/java/test/WidgetTest.java"}, "step 5: the test type gains its subject"

    # 6. A file joins a package named like a method everybody calls, and a method of that name comes up elsewhere: the
    #    call that means its own class's method is asked again and stays, so its file is not resolved.
    changed, stats = edit("step 6 package", "base/get/Thing.java", "package base.get;\n\nclass Thing {\n}\n")
    assert (changed, stats.reresolved_files, stats.asked_edges) == (set(), 1, 0), "step 6: nothing calls a package"
    changed, stats = edit(
        "step 6b method", "base/Getter.java", "package base;\n\nclass Getter {\n    int get() { return 2; }\n}\n"
    )
    assert (changed, stats.reresolved_files) == (set(), 1), "step 6b: a call that keeps its answer resolves no file"
    assert stats.asked_edges > 0, "step 6b: because it was asked"

    # 7. A test's call loses its target, so its file is resolved from its stored rows: they are read in the order its
    #    source gave them, and what it exercises still names the line that mentions it first.
    other = REACHED["base/Other.java"].replace("size(int a) { return a; }", "size(int a, int b) { return a; }")
    changed, _ = edit("step 7 exercise order", "base/Other.java", other)
    assert "src/test/java/test/OtherTest.java" in changed, "step 7: the call no longer finds size(int)"

    # 8. An interface becomes a class: what was stored as implementing it extends it, which only the source can say.
    shape = REACHED["base/Shape.java"].replace("interface", "abstract class").replace("int sides", "abstract int sides")
    changed, _ = edit("step 8 interface to class", "base/Shape.java", shape)
    assert changed == {"use/Drawn.java"}, "step 8: the anonymous class extends it now"

    # 8b. The middle of a hierarchy is deleted: a file two levels below loses a member it called through it, though no
    #     name it writes moved and its own supertype is still there.
    mid = workspace / "base/Mid.java"
    below = _write(workspace, "use/Below.java", REACHED_BELOW)
    build_graph(str(workspace), changed_paths=[below])
    before = _edges_by_file(workspace)["use/Below.java"]
    mid.unlink()
    build_graph(str(workspace), changed_paths=[mid])
    _assert_matches_full_rebuild(workspace, scratch, "step 8b deleted middle")
    assert _edges_by_file(workspace)["use/Below.java"] != before, "step 8b: its call no longer reaches Root"

    # 9. A type appears that a file knows under another name only.
    purse = REACHED["py/shop.py"] + "\n\nclass Purse:\n    def total(self):\n        return 2\n"
    changed, _ = edit("step 9 alias", "py/shop.py", purse)
    assert changed == {"py/till.py"}, "step 9: the file that imports it under an alias"

    # 10. Another repository's template takes a path two others share: a page naming none of the three counts it too.
    #     Only a template's registration says so, no name the page writes.
    page = '{% extend "else:layout/base" %}\n<p>page</p>\n'
    for repository in ("one", "two"):
        base = _write(workspace, f"{repository}/src/common/templates/layout/base.hwk", "<main>base</main>\n")
        build_graph(str(workspace), changed_paths=[base])
    _write(workspace, "three/src/common/templates/page.hwk", page)
    build_graph(str(workspace))
    _, stats = edit("step 10 third template", "four/src/common/templates/layout/base.hwk", "<main>base</main>\n")
    assert stats.reresolved_files == 2, "step 10: the new template and the page that writes its path"


def _edges_by_file(root: Path) -> dict[str, Counter]:
    """What a graph holds for each file, candidate counts aside: a count names no destination."""
    connection = connect(str(root))
    try:
        found: dict[str, Counter] = {}
        for row in connection.execute("SELECT file_path, src_id, dst_id, dst_name, kind, resolution FROM edges"):
            found.setdefault(row["file_path"], Counter())[tuple(row)] += 1
        return found
    finally:
        connection.close()


def _sha(workspace: Path, relative: str) -> str:
    """Hex sha256 of a workspace file's current content."""
    return hashlib.sha256((workspace / relative).read_bytes()).hexdigest()


def _facts_lines(workspace: Path) -> list[dict]:
    """The facts a javac emitter would write about the fixture's generated classes."""
    return [
        {
            "zemble_facts": 1,
            "tool": "zemble-javac-facts",
            "tool_version": "0.1.0",
            "generated_at": "2026-08-20T09:00:00Z",
            "language": "java",
            "root": "../..",
        },
        {"t": "file", "path": TPL, "sha256": _sha(workspace, TPL)},
        {"t": "call", "from": RENDER_ROOT, "to": RENDER, "path": TPL, "line": 74},
        {"t": "file", "path": TAG_IMPL, "sha256": _sha(workspace, TAG_IMPL)},
        {"t": "call", "from": TAG_RENDER, "to": RENDER, "path": TAG_IMPL, "line": 11},
    ]


def _write_facts(workspace: Path, lines: list[dict]) -> Path:
    """Write the workspace's facts file."""
    return _write(workspace, FACTS, "\n".join(json.dumps(line) for line in lines) + "\n")


@pytest.fixture
def generated_workspace(tmp_path: Path, graph_cache: Path) -> Path:  # noqa: ARG001
    """A writable copy of the generated-source fixture, stamped so its facts apply."""
    workspace = tmp_path / "ws"
    shutil.copytree(Path(__file__).parent / "fixtures" / "generated", workspace)
    for relative in (TEMPLATE, CARD, PANEL):
        os.utime(workspace / relative, (1_000_000, 1_000_000))
    for relative in (TPL, SERIALIZERS, TAG_IMPL, PANEL_IMPL):
        os.utime(workspace / relative, (2_000_000, 2_000_000))
    return workspace


def test_template_and_facts_journey_matches_a_full_rebuild(
    generated_workspace: Path, tmp_path: Path, either_batching: int
) -> None:
    """Touching a template, editing one, and rewriting the facts all refresh to the full answer."""
    workspace = generated_workspace
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 0 no facts")

    # 1. A facts file appears: its generated classes' calls land on the templates.
    _write_facts(workspace, _facts_lines(workspace))
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 1 facts appear")

    # 2. Touching the template past its generated class makes those facts stale, with no facts
    #    file moving at all: the verdict is two stats, and it must still be noticed.
    os.utime(workspace / TEMPLATE, (3_000_000, 3_000_000))
    build_graph(str(workspace), changed_paths=[workspace / TEMPLATE])
    _assert_matches_full_rebuild(workspace, scratch, "step 2 template newer")

    # 3. Recompiling puts the generated class back in front, and the facts apply again.
    os.utime(workspace / TPL, (4_000_000, 4_000_000))
    build_graph(str(workspace), changed_paths=[workspace / TPL])
    _assert_matches_full_rebuild(workspace, scratch, "step 3 regenerated")

    # 4. Editing a template's markup changes its own symbols and the edges that reach it.
    card = workspace / CARD
    card.write_text(card.read_text(encoding="utf-8").replace("</div>", "<span>extra</span></div>", 1), encoding="utf-8")
    build_graph(str(workspace), changed_paths=[card])
    _assert_matches_full_rebuild(workspace, scratch, "step 4 template edit")

    # 5. Rewriting the facts file with one fact fewer takes exactly that edge away.
    _write_facts(workspace, _facts_lines(workspace)[:3])
    build_graph(str(workspace), changed_paths=[workspace / FACTS])
    _assert_matches_full_rebuild(workspace, scratch, "step 5 facts shrink")

    # 6. Deleting the facts file hands every template back to the extractor.
    (workspace / FACTS).unlink()
    build_graph(str(workspace), changed_paths=[workspace / FACTS])
    _assert_matches_full_rebuild(workspace, scratch, "step 6 facts gone")


def test_a_facts_file_mapped_in_two_rounds_is_read_again(
    generated_workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A facts file mapped for one source and released is parsed again when a later round asks more of it.

    Round one maps the second facts file for the Java source being edited only; the first facts
    file moved and now also covers the markdown template, so round two asks the second file for
    its own generated class of that template too. Its facts were dropped after round one.
    """
    from zemble.graph import facts

    workspace = generated_workspace
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    header = _facts_lines(workspace)[0]
    first = ".zemble/facts/first.jsonl"
    second = ".zemble/facts/second.jsonl"

    def second_lines() -> list[dict]:
        return [
            header,
            {"t": "file", "path": FUNCTIONS, "sha256": _sha(workspace, FUNCTIONS)},
            {"t": "call", "from": RENDER, "to": "java.lang.String#valueOf(java.lang.Object)", "line": 10},
            {"t": "file", "path": TPL, "sha256": _sha(workspace, TPL)},
            {"t": "call", "from": RENDER_ROOT, "to": LOCALIZED_CONFIG, "path": TPL, "line": 74},
        ]

    tag_facts = [
        {"t": "file", "path": TAG_IMPL, "sha256": _sha(workspace, TAG_IMPL)},
        {"t": "call", "from": TAG_RENDER, "to": RENDER, "path": TAG_IMPL, "line": 11},
    ]
    _write(workspace, first, "\n".join(json.dumps(line) for line in [header, *tag_facts]) + "\n")
    _write(workspace, second, "\n".join(json.dumps(line) for line in second_lines()) + "\n")
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 1 two facts files")
    connection = connect(str(workspace))
    sources = {
        row["source"] for row in connection.execute("SELECT source FROM edges WHERE file_path = ?", (FUNCTIONS,))
    }
    connection.close()
    assert "zemble-javac-facts" in sources, "step 1: the facts own the Java source's edges"
    extracted = extract_java_file((workspace / FUNCTIONS).read_bytes(), FUNCTIONS).metrics
    assert (
        _measured(workspace, FUNCTIONS)
        == {
            symbol_id: (symbol_id, metric.lines, metric.statements, metric.complexity, metric.nesting)
            for symbol_id, metric in extracted.items()
        }
        != {}
    ), "step 1: facts replace edges, never the tree-sitter measurements"

    # 2. The Java source changes and the first facts file starts covering the markdown template.
    # A refill hashes no source: the read that released the file decided their freshness (bspeed-z 2026-11-26: 37.6 s
    # of a lane overlay's whole rebuild was spent hashing every source again on each refill).
    refills: list[str] = []
    refilling: list[int] = []
    hashed_in_refill: list[str] = []
    # Per refill: the fact lines it decoded (header and `file` lines aside) and the facts it kept for its sources.
    decoded_in_refill: list[int] = []
    kept_in_refill: list[int] = []
    refill = facts._refill
    sha = facts.file_sha256
    real_orjson = facts.orjson

    class CountingOrjson:
        JSONDecodeError = real_orjson.JSONDecodeError

        @staticmethod
        def loads(raw):  # noqa: ANN001, ANN205
            payload = real_orjson.loads(raw)
            if refilling and isinstance(payload, dict) and payload.get("t") not in ("file", None):
                decoded_in_refill[-1] += 1
            return payload

    def counted_sha(path: Path) -> str | None:
        if refilling:
            hashed_in_refill.append(str(path))
        return sha(path)

    def counted_refill(overlay, loaded, chosen) -> bool:  # noqa: ANN001
        refills.append(loaded.relative_path)
        refilling.append(1)
        decoded_in_refill.append(0)
        try:
            return refill(overlay, loaded, chosen)
        finally:
            refilling.pop()
            kept_in_refill.append(sum(len(source.facts) for source in chosen))

    monkeypatch.setattr(facts, "file_sha256", counted_sha)
    monkeypatch.setattr(facts, "_refill", counted_refill)
    monkeypatch.setattr(facts, "orjson", CountingOrjson)
    functions = workspace / FUNCTIONS
    functions.write_text(functions.read_text(encoding="utf-8") + "// edited\n", encoding="utf-8")
    template_facts = _facts_lines(workspace)[1:3]
    _write(workspace, first, "\n".join(json.dumps(line) for line in [header, *tag_facts, *template_facts]) + "\n")
    build_graph(str(workspace), changed_paths=[functions, workspace / first])
    # The first file is read once by planning, to learn which sources it changed, and its facts
    # for those are read again to map them; the second is read again for round two.
    assert refills == [first, second], "step 2: each facts file was parsed again for what it had to map"
    assert hashed_in_refill == [], "step 2: THE ASSERTION -- a refill hashes no source"
    # A refill decodes only the lines of the sources it was asked for (bspeed-z 2026-11-26: 195 refills of a lane
    # rebuild decoded every line of their files, 39 s of 660, for the few sources each one maps).
    assert decoded_in_refill == kept_in_refill, (
        f"step 2: THE ASSERTION -- a refill decodes the facts it keeps ({kept_in_refill}), not {decoded_in_refill}"
    )
    _assert_matches_full_rebuild(workspace, scratch, "step 2 second round")


def test_a_rewritten_facts_file_re_resolves_only_the_sources_it_changed(
    generated_workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compile rewrites its whole facts file; only the sources whose block changed are re-resolved."""
    from zemble.graph import store

    workspace = generated_workspace
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    header, *template_blocks = _facts_lines(workspace)
    functions_block = [
        {"t": "file", "path": FUNCTIONS, "sha256": _sha(workspace, FUNCTIONS)},
        {"t": "call", "from": RENDER, "to": "java.lang.String#valueOf(java.lang.Object)", "line": 10},
    ]
    tpl_block, tag_block = template_blocks[:2], template_blocks[2:]
    _write_facts(workspace, [header, *functions_block, *tpl_block, *tag_block])
    build_graph(str(workspace))
    _assert_matches_full_rebuild(workspace, scratch, "step 0 facts")

    resolved: list[list[str]] = []
    unstage = store._unstage
    monkeypatch.setattr(
        store,
        "_unstage",
        lambda connection, paths, **kw: resolved.append(list(paths)) or unstage(connection, paths, **kw),
    )

    def refresh() -> list[str]:
        """Refresh after the facts file moved and return the files that build re-resolved."""
        resolved.clear()
        build_graph(str(workspace), changed_paths=[workspace / FACTS])
        [paths] = resolved
        return paths

    # 1. The plugin merges blocks in a new order and a new header: nothing anyone said changed.
    _write_facts(
        workspace, [{**header, "generated_at": "2026-08-21T09:00:00Z"}, *tag_block, *functions_block, *tpl_block]
    )
    assert refresh() == [], "step 1: a reordered facts file re-resolves nothing"
    _assert_matches_full_rebuild(workspace, scratch, "step 1 reordered")

    # 2. One generated class now calls something else: its template alone is re-resolved.
    tag_changed = [tag_block[0], {**tag_block[1], "to": LOCALIZED_CONFIG}]
    _write_facts(workspace, [header, *tag_changed, *functions_block, *tpl_block])
    assert refresh() == [CARD], "step 2: only the changed source's template is re-resolved"
    _assert_matches_full_rebuild(workspace, scratch, "step 2 one block changed")

    # 3. A source leaves the facts file: its extracted edges come back, and nothing else moves.
    _write_facts(workspace, [header, *tag_changed, *tpl_block])
    assert refresh() == [FUNCTIONS], "step 3: only the dropped source is re-resolved"
    _assert_matches_full_rebuild(workspace, scratch, "step 3 source dropped")
