from dataclasses import replace
from pathlib import Path

import pytest

from zemble.index.file_walker import walk_entries, walk_files


def _touch(path: Path, content: str = "x = 1\n") -> None:
    """Create path (and any missing parents) and write content to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


@pytest.mark.parametrize(
    ("files", "gitignore", "zembleignore", "expected"),
    [
        # Default-ignored dirs (.venv, node_modules, .cache) are always skipped.
        (
            ["src/a.py", ".venv/lib/b.py", "node_modules/pkg/c.py", ".cache/uv/d.py"],
            None,
            None,
            {"src/a.py"},
        ),
        # Root .gitignore excludes both directories and files.
        (
            ["src/keep.py", "local/ignored.py", "generated.py"],
            "local/\ngenerated.py\n# comment",
            None,
            {"src/keep.py"},
        ),
        # Negation (`!`) patterns re-include previously ignored files.
        (
            ["out/a.py", "out/keep.py"],
            "out/*\n!out/keep.py\n",
            None,
            {"out/keep.py"},
        ),
        # Allow-list style gitignore (`*` + `!*/` + `!*.py`) must not prune subdirs.
        (
            ["main.py", "internal/pkg/foo.py", "internal/pkg/bar.py"],
            "*\n!*/\n!*.py\n",
            None,
            {"main.py", "internal/pkg/foo.py", "internal/pkg/bar.py"},
        ),
        # Ignored-parent negation: out/* prunes out/deep/, so out/deep/keep.py must not leak.
        (
            ["out/deep/keep.py"],
            "out/*\n!out/deep/keep.py\n",
            None,
            set(),
        ),
        # Ignored-parent negation: out/* prunes out/deep/, so out/deep/keep.py must not leak.
        (
            ["out/deep/keep.py"],
            None,
            "out/*\n!out/deep/keep.py\n",
            set(),
        ),
        # Explicit file negation bypasses extension filter: !special.kjs is yielded even if .kjs is not in extensions.
        (
            ["special.kjs", "other.kjs", "main.py"],
            None,
            "*.kjs\n!special.kjs\n",
            {"main.py", "special.kjs"},
        ),
        # A re-included dotfile name (.gitignore) has no extension: the `!` is not part of the name.
        (
            [".gitignore", ".zembleignore", ".zemble/home.toml", ".zemble/cache.bin", "main.py"],
            "*\n!.gitignore\n!.zembleignore\n!.zemble/\n.zemble/*\n!.zemble/home.toml\n!main.py\n",
            None,
            {".zemble/home.toml", "main.py"},
        ),
        # Glob negation without suffix does NOT bypass extension filter.
        (
            [".github/workflows/ci.yaml", "src/main.py"],
            None,
            "!.github/*\n",
            {"src/main.py"},
        ),
        # Directory negation does NOT bypass extension filter: files inside vendor/ still need a matching extension.
        (
            ["vendor/special.kjs", "vendor/main.py"],
            None,
            "*\n!vendor/\n",
            {"vendor/main.py"},
        ),
    ],
)
def test_walk_files_filtering(
    tmp_path: Path, files: list[str], gitignore: str | None, zembleignore: str | None, expected: set[str]
) -> None:
    """Directory defaults, gitignore patterns, and negations filter the yielded files."""
    for rel in files:
        _touch(tmp_path / rel)
    if gitignore is not None:
        (tmp_path / ".gitignore").write_text(gitignore)
    if zembleignore is not None:
        (tmp_path / ".zembleignore").write_text(zembleignore)

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, [".py"])}
    assert found == expected


def test_walk_files_prunes_ignored_dirs(tmp_path: Path) -> None:
    """Ignored directories are pruned so os.walk never descends into them."""
    _touch(tmp_path / "src" / "a.py")
    _touch(tmp_path / "node_modules" / "deep" / "deeper" / "b.js")

    visited = list(walk_files(tmp_path, [".py", ".js"]))
    assert not any("node_modules" in str(v) for v in visited), visited


def _reference_walk(root: Path, extensions: list[str], ignore: list[str] | None = None) -> list[Path]:  # noqa: C901
    """The pre-scandir walker, kept verbatim as the oracle for the fast one."""
    from pathspec import GitIgnoreSpec

    from zemble.index.file_walker import _DEFAULT_IGNORED_DIRS, _load_ignore_for_dir

    def is_ignored(path: Path, specs: list[tuple[Path, GitIgnoreSpec]]) -> tuple[bool, bool]:
        is_dir = path.is_dir()
        ignored = False
        found = False
        for base, spec in specs:
            try:
                relative = path.relative_to(base)
            except ValueError:
                continue
            relative_str = relative.as_posix() + ("/" if is_dir else "")
            for pattern in spec.patterns:
                if pattern.include is None:
                    continue
                if pattern.match_file(relative_str) is not None:
                    ignored = pattern.include
                    raw = pattern.pattern
                    found = not ignored and isinstance(raw, str) and bool(Path(raw.rstrip("/")).suffix)
        return ignored, found

    def walk(directory: Path, specs: list[tuple[Path, GitIgnoreSpec]]) -> list[Path]:
        loaded = _load_ignore_for_dir(str(directory))
        if loaded is not None:
            specs = [*specs, (directory, loaded[0])]
        out: list[Path] = []
        for item in sorted(directory.iterdir()):
            if item.is_symlink():
                continue
            ignored, found = is_ignored(item, specs)
            if ignored:
                continue
            if item.is_dir():
                out.extend(walk(item, specs))
            elif item.is_file() and (found or item.suffix.lower() in set(extensions)):
                out.append(item)
        return out

    base = GitIgnoreSpec.from_lines(sorted(_DEFAULT_IGNORED_DIRS) + list(ignore or []), backend="simple")
    return walk(root, [(root, base)])


def test_walk_matches_the_reference_walker(tmp_path: Path) -> None:
    """The scandir walker yields exactly the files, in the order, the path-based one did."""
    # 1. A tree with nested ignore files, negations, default-ignored dirs and a symlink.
    for rel in [
        "src/main.py",
        "src/nested/deep/keep.py",
        "src/nested/deep/skip.py",
        "src/nested/vendor/lib.py",
        "docs/readme.md",
        "build/out.py",
        "node_modules/pkg/index.js",
        "tools/special.kjs",
        "tools/other.kjs",
        "tools/run.py",
    ]:
        _touch(tmp_path / rel)
    (tmp_path / ".gitignore").write_text("*.md\ndocs/\n")
    (tmp_path / "src" / "nested" / ".gitignore").write_text("deep/skip.py\nvendor/\n")
    (tmp_path / "tools" / ".zembleignore").write_text("*.kjs\n!special.kjs\n")
    (tmp_path / "linked.py").symlink_to(tmp_path / "src" / "main.py")

    # 2. Both walkers must agree exactly, order included: the chunk order depends on it.
    fast = list(walk_files(tmp_path, [".py", ".md"]))
    reference = _reference_walk(tmp_path, [".py", ".md"])
    assert fast == reference, "the walkers disagree about which files exist or in what order"
    assert {p.name for p in fast} == {"main.py", "keep.py", "special.kjs", "run.py"}

    # 3. The relative paths handed out alongside are the ones a manual relative_to would give.
    entries = list(walk_entries(tmp_path, [".py", ".md"]))
    assert [entry.relative_path for entry in entries] == [str(p.relative_to(tmp_path)) for p in reference]


def test_walk_files_skips_symlinks(tmp_path: Path) -> None:
    """Symlinked files and directories are skipped; real paths are still walked."""
    # Real directory with a file
    real_dir = tmp_path / "real_pkg" / "src"
    _touch(real_dir / "mod.py")

    # A symlink to that directory from another location
    link_parent = tmp_path / "wrapper" / "src"
    link_parent.mkdir(parents=True)
    (link_parent / "linked").symlink_to(real_dir)

    # A symlink to a single file
    _touch(tmp_path / "original.py")
    (tmp_path / "link_to_original.py").symlink_to(tmp_path / "original.py")

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, [".py"])}

    # Real paths are present
    assert "real_pkg/src/mod.py" in found
    assert "original.py" in found

    # Symlink-based paths are absent
    assert "wrapper/src/linked/mod.py" not in found
    assert "link_to_original.py" not in found


def test_a_lane_parked_inside_its_base_is_its_own_root_never_the_bases(tmp_path: Path) -> None:
    """A lane parked in its base, worktrees and the lane's own files alike, is skipped by every walk of the base."""
    import subprocess

    from tests.conftest import git
    from zemble.daemon.watch import IgnoreRules
    from zemble.graph.facts import discover_facts_files, matches_facts_glob
    from zemble.index.file_walker import ignored_prefix

    workspace = (tmp_path / "ws").resolve()
    _touch(workspace / "alpha/src/a.py")
    _touch(workspace / "alpha/build/zemble/facts-compileJava.jsonl", "{}\n")
    _touch(workspace / "tools/helper.py")
    subprocess.run(["git", "init", "-q", "-b", "main", str(workspace / "alpha")], check=True)
    git(workspace / "alpha", "add", "src")
    git(workspace / "alpha", "commit", "-q", "-m", "initial")
    lane = workspace / "lanes" / "one"
    git(workspace / "alpha", "worktree", "add", "-q", "--detach", str(lane / "alpha"))
    _touch(lane / "alpha/src/lane_only.py")
    _touch(lane / "alpha/build/zemble/facts-compileJava.jsonl", "{}\n")
    # The lane's own files: a copy of the base's root files and its run state.
    _touch(lane / "tools/helper.py")
    _touch(lane / ".run/state.py")
    # A folder of main checkouts is no lane: nothing in it is a linked worktree.
    subprocess.run(["git", "init", "-q", "-b", "main", str(workspace / "apps/beta")], check=True)
    _touch(workspace / "apps/beta/b.py")
    git(workspace / "apps/beta", "add", "b.py")
    git(workspace / "apps/beta", "commit", "-q", "-m", "initial")
    # A lane holding only an `apps/<name>` checkout is a lane too.
    git(workspace / "apps/beta", "worktree", "add", "-q", "--detach", str(workspace / "lanes/two/apps/beta"))
    _touch(workspace / "lanes/two/tools/helper.py")

    walked = {path.relative_to(workspace).as_posix() for path in walk_files(workspace, [".py"])}
    assert walked == {"alpha/src/a.py", "apps/beta/b.py", "tools/helper.py"}, "the base's walk leaves its lane out"
    assert ignored_prefix(workspace, "lanes/one/alpha/src/lane_only.py") == "lanes/one", "a named path too"
    assert ignored_prefix(workspace, "lanes/one/tools/helper.py") == "lanes/one", "and the lane's own files"
    assert ignored_prefix(workspace, "lanes/two/tools/helper.py") == "lanes/two", "whatever depth its checkouts sit at"
    assert ignored_prefix(workspace, "alpha/src/a.py") is None, "the base's own checkout is walked"
    assert ignored_prefix(workspace, "apps/beta/b.py") is None, "and a folder of its checkouts"
    rules = IgnoreRules(workspace, [".py"], always=lambda path: matches_facts_glob(workspace, path))
    assert not rules.matches(lane / "alpha/src/lane_only.py"), "the base's watcher ignores a lane's edit"
    assert not rules.matches(lane / "tools/helper.py"), "and a rewrite of the lane's own files"
    assert not rules.matches(lane / "alpha/build/zemble/facts-compileJava.jsonl"), "and a lane's facts file"
    assert rules.matches(workspace / "alpha/src/a.py"), "but not its own"
    facts = [path.relative_to(workspace).as_posix() for path in discover_facts_files(workspace)]
    assert facts == ["alpha/build/zemble/facts-compileJava.jsonl"], "the facts walk leaves the lane out"

    own = {path.relative_to(lane).as_posix() for path in walk_files(lane, [".py"])}
    assert own == {"alpha/src/a.py", "alpha/src/lane_only.py", "tools/helper.py", ".run/state.py"}, (
        "the lane walked as its own root holds its files"
    )
    (workspace / ".gitignore").write_text("*\n!tools/\n!tools/*.py\n", encoding="utf-8")
    (workspace / ".zembleignore").write_text("!/[a-z]*/\n", encoding="utf-8")
    mirrored = {path.relative_path for path in walk_entries(lane, [".py"], mirrored_root=workspace)}
    assert mirrored == {"alpha/src/a.py", "alpha/src/lane_only.py", "tools/helper.py"}, (
        "walked as a copy of the base root, the base root's ignore files keep its run state out"
    )


def test_the_watcher_judges_a_lane_once_and_a_directory_once_per_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lane's churn costs the base's watcher one lane verdict, and a burst in one base directory one look."""
    import subprocess

    import zemble.daemon.watch as watch
    from tests.conftest import git

    workspace = (tmp_path / "ws").resolve()
    _touch(workspace / "alpha/src/a.py")
    subprocess.run(["git", "init", "-q", "-b", "main", str(workspace / "alpha")], check=True)
    git(workspace / "alpha", "add", "src")
    git(workspace / "alpha", "commit", "-q", "-m", "initial")
    lane = workspace / "lanes" / "one"
    git(workspace / "alpha", "worktree", "add", "-q", "--detach", str(lane / "alpha"))
    looks: list[str] = []
    real = watch.duplicate_tree_prefix

    def counted(root: Path, relative: str) -> str | None:
        looks.append(relative)
        return real(root, relative)

    monkeypatch.setattr(watch, "duplicate_tree_prefix", counted)
    rules = watch.WatchSpec(workspace, (".py",), facts=True).rules()
    # 1. Twenty edits, build output and a facts file written in the lane: one verdict on the lane.
    for index in range(20):
        assert not rules.matches(lane / f"alpha/src/gen{index}.py"), "step 1: a lane's edit is not the base's"
    assert not rules.matches(lane / "alpha/build/classes/A.class"), "step 1: nor its build output"
    assert not rules.matches(lane / "alpha/build/zemble/facts-compileJava.jsonl"), "step 1: nor its facts file"
    assert looks == ["lanes/one/alpha/src/gen0.py"], "step 1: THE ASSERTION -- the lane is judged once"
    # 2. A burst of writes in one directory of the base: one look, and the base's facts file is its own.
    looks.clear()
    for index in range(20):
        assert not rules.matches(workspace / f"alpha/build/run{index}.log"), "step 2: build output no rule wants"
    assert looks == ["alpha/build/run0.log"], "step 2: THE ASSERTION -- one look for the directory's burst"
    _touch(workspace / "alpha/build/zemble/facts-compileJava.jsonl", "{}\n")
    assert rules.matches(workspace / "alpha/build/zemble/facts-compileJava.jsonl"), "step 2: the base's facts file"
    assert rules.matches(workspace / "alpha/src/a.py"), "step 2: and the base's edit"
    # 3. A verdict past its time is judged again.
    monkeypatch.setattr(watch, "LANE_VERDICT_SECONDS", 0.0)
    looks.clear()
    assert not rules.matches(lane / "alpha/src/again.py"), "step 3: the lane still is one"
    assert looks == ["lanes/one/alpha/src/again.py"], "step 3: an old verdict is judged again"


def test_the_last_matching_ignore_pattern_decides_and_no_other_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base root's `*` matches every path of its lanes: read forwards, each ran through all the patterns after it."""
    from zemble.index import file_walker

    (tmp_path / ".gitignore").write_text("*\n!/src/\n!/src/**\n*.log\n!keep.log\n", encoding="utf-8")
    specs = file_walker._root_specs(tmp_path, mirrored_root=tmp_path)
    prepared = specs[-1].patterns
    asked: list[object] = []

    class Counted:
        def __init__(self, pattern: object) -> None:
            self.pattern = pattern

        def match_file(self, path: str) -> object:
            asked.append(self.pattern)
            return self.pattern.match_file(path)

    counted = tuple(replace(one, pattern=Counted(one.pattern)) for one in prepared)
    specs[-1] = replace(specs[-1], patterns=counted)
    tracked = file_walker.TrackedSource(tmp_path)
    expected = {"src/a.py": False, "src/deep/b.py": False, "src/x.log": True, "src/keep.log": False, "other/c.py": True}
    for path, ignored in expected.items():
        forwards = [one.include for one in prepared if one.pattern.match_file(path) is not None]
        asked.clear()
        decided = file_walker._deciding(path, False, specs, tracked)
        assert decided is not None and decided.include is ignored is forwards[-1], path
        matching = [index for index, one in enumerate(prepared) if one.pattern.match_file(path) is not None]
        assert len(asked) == len(prepared) - matching[-1], f"{path}: nothing before the deciding pattern is asked"


def test_what_git_tracks_below_a_source_root_is_code_whatever_its_package_is_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package `build` or a source set `dist` holding tracked source is walked; output and decisions stay out."""
    import subprocess

    from tests.conftest import git
    from zemble.daemon.watch import IgnoreRules
    from zemble.index.file_walker import ignored_prefix

    workspace = (tmp_path / "ws").resolve()
    app = workspace / "app"
    tracked = {
        "src/server/java/x/build/Plan.java",
        "src/dist/java/x/dist/Archives.java",
        "src/server/java/x/gen/Forced.java",
        "src/server/java/x/vendor/Kept.java",
        "src/server/java/x/Main.java",
        # Tracked, but no source set or package: a committed bundle, and output a placeholder keeps in git.
        "dist/Bundle.java",
        "src/web/dist/.gitkeep",
    }
    untracked = {
        "build/generated-sources/src/main/java/x/Gen.java",
        "src/web/dist/Out.java",
        "src/server/java/x/node_modules/Dep.java",
        "src/server/java/x/gen/New.java",
        "src/server/java/x/build/deep/New.java",
    }
    for relative in tracked | untracked:
        _touch(app / relative, "class X {}\n")
    # The workspace's own file undoes the built-in names for its projects and repeats them, as zenit-workspace's does.
    _touch(workspace / ".zembleignore", "!/[a-z]*/\nbuild/\ndist/\nnode_modules/\n")
    _touch(app / ".gitignore", "build/\ngen/\n")
    _touch(app / ".zembleignore", "vendor/\n")
    subprocess.run(["git", "init", "-q", "-b", "main", str(app)], check=True)
    walked = lambda root: {path.relative_to(app).as_posix() for path in walk_files(root, [".java"])}  # noqa: E731

    # 1. Nothing is tracked yet: every ignore rule holds as written.
    assert walked(workspace) == walked(app) == {"src/server/java/x/Main.java"}, "step 1: the names are only guesses"

    # 2. Tracked source below `src` is walked, from the workspace and from the checkout itself, and so is a file
    #    just written into such a package. A bundle, output, and what a `.zembleignore` decided stay out.
    git(app, "add", "-f", *sorted(tracked))
    code = {
        "src/server/java/x/build/Plan.java",
        "src/server/java/x/build/deep/New.java",
        "src/dist/java/x/dist/Archives.java",
        "src/server/java/x/gen/Forced.java",
        "src/server/java/x/gen/New.java",
        "src/server/java/x/Main.java",
    }
    assert walked(workspace) == code, "step 2: from the workspace"
    assert walked(app) == code, "step 2: from the checkout"

    # 3. A named path is judged as the walk judges it, so the watcher and the graph agree with it.
    rules = IgnoreRules(workspace, [".java"])
    for relative in tracked | untracked:
        named = ignored_prefix(workspace, f"app/{relative}")
        assert (named is None) == (relative in code), f"step 3: {relative}: {named}"
        assert rules.matches(app / relative) == (relative in code), f"step 3: the watcher on {relative}"

    # 4. What stops a path names the pattern and the file it stands in.
    from zemble.index.file_walker import ignored_at

    kept = ignored_at(workspace, "app/src/server/java/x/vendor/Kept.java")
    assert kept is not None and kept.prefix == "app/src/server/java/x/vendor", "step 4"
    assert "`vendor/`" in kept.why and str(app / ".zembleignore") in kept.why, f"step 4: {kept.why}"
    built_in = ignored_at(app, "dist/Bundle.java")
    assert built_in is not None and "built-in" in built_in.why, f"step 4: {built_in}"

    # 5. A package that left git and the disk is still named to the watcher, so an index drops what it held.
    git(app, "commit", "-q", "-m", "all")
    git(app, "rm", "-q", "-r", "src/server/java/x/build")
    (app / "src/server/java/x/build/deep/New.java").unlink()
    (app / "src/server/java/x/build/deep").rmdir()
    (app / "src/server/java/x/build").rmdir()
    assert rules.matches(app / "src/server/java/x/build/Plan.java"), "step 5: the deletion is seen"

    # 6. A burst of output below `src` (an install into `node_modules/`) costs the watcher and a walk one git call each.
    import zemble.lane

    asked: list[Path] = []
    real = zemble.lane.tracked_files
    monkeypatch.setattr(zemble.lane, "tracked_files", lambda checkout: asked.append(checkout) or real(checkout))
    fresh = IgnoreRules(workspace, [".java"])
    for index in range(20):
        assert not fresh.matches(app / f"src/server/java/x/node_modules/Dep{index}.java"), "step 6: output stays out"
    assert asked == [app], "step 6: THE ASSERTION -- git is asked once for the burst"
    walked(workspace)
    assert asked == [app, app], "step 6: and once for a walk"
