import hashlib
import logging
import os
import re
import subprocess
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from pathspec import GitIgnoreSpec
from pathspec.pattern import Pattern

from zemble.index.files import get_extensions
from zemble.types import ContentType

logger = logging.getLogger(__name__)

#: The directory name a checkout keeps its source sets and packages under.
SOURCE_ROOT = "src"


@dataclass(frozen=True)
class PreparedPattern:
    """One ignore pattern with the decisions that depend only on the pattern itself."""

    pattern: Pattern
    include: bool
    #: Whether this is a negation that lets a file bypass the extension filter.
    bypasses_extensions: bool
    #: Whether it speaks only about what git does not track (see `TrackedSource`).
    untracked_only: bool
    #: Where it was written, for a message: an ignore file's path, the built-in names, or this run's own patterns.
    origin: str


@dataclass(frozen=True)
class IgnoreSpec:
    """A gitignore spec plus where it applies from, as a path relative to the walk root."""

    base: Path
    spec: GitIgnoreSpec
    patterns: tuple[PreparedPattern, ...]
    #: One regex matching what any of the patterns match, so a path that matches nothing is
    #: rejected in one search instead of one per pattern. None when it could not be built.
    prefilter: re.Pattern[str] | None
    #: Number of leading characters of a root-relative path that belong to this spec's base.
    base_offset: int


@dataclass(frozen=True)
class WalkedFile:
    """A file the walker yielded, with its root-relative path and the stat scandir already did."""

    path: Path
    relative_path: str
    stat: os.stat_result


_DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git/",
        ".hg/",
        ".svn/",
        "__pycache__/",
        "node_modules/",
        ".venv/",
        "venv/",
        ".tox/",
        ".mypy_cache/",
        ".pytest_cache/",
        ".ruff_cache/",
        ".cache/",
        ".zemble/",
        ".next/",
        "dist/",
        "build/",
        ".eggs/",
    }
)

#: What a message calls the patterns no ignore file holds: the names above, and the ones a caller passed.
_BUILT_IN = "zemble's built-in directory names"
_GIVEN = "the exclude patterns of this run"

#: Compiled ignore specs, keyed by directory and the ignore files' contents, so the two walks a
#: single index build performs do not recompile every .gitignore in the tree.
#: AIDEV-NOTE: never key on modification time: two writes inside one filesystem timestamp tick
#: (coarse kernel clock, a few ms) share an mtime, and the cache then served the stale spec.
_SPEC_CACHE: OrderedDict[
    tuple[str, str | None, str | None],
    tuple[GitIgnoreSpec, tuple[PreparedPattern, ...], re.Pattern[str] | None] | None,
] = OrderedDict()
_MAX_SPEC_CACHE = 4096
_SPEC_LOCK = threading.Lock()


def _prepare(patterns: Iterable[Pattern], origin: str) -> tuple[PreparedPattern, ...]:
    """Precompute the per-pattern decisions that do not depend on the path being matched."""
    prepared = []
    for pattern in patterns:
        if pattern.include is None:
            continue
        # Bypass the extension filter only for negation patterns with a file extension suffix
        # (e.g. !special.kjs, !*.py). Patterns without a suffix (e.g. !vendor/, !.github/*)
        # target directories or broad globs and should not bypass extension filtering.
        # The suffix is read off the pattern's name, never its `!`: `!.gitignore` names a dotfile, which has none.
        raw = pattern.pattern
        has_suffix = isinstance(raw, str) and not raw.endswith("/") and bool(Path(raw.lstrip("!")).suffix)
        # A built-in name stays the built-in guess when a `.zembleignore` repeats it to undo its own negation.
        built_in = origin != _GIVEN and isinstance(raw, str) and raw.strip() in _DEFAULT_IGNORED_DIRS
        prepared.append(
            PreparedPattern(
                pattern=pattern,
                include=pattern.include,
                bypasses_extensions=has_suffix and not pattern.include,
                untracked_only=pattern.include and (built_in or origin.endswith("/.gitignore")),
                origin=origin,
            )
        )
    return tuple(prepared)


def _prefilter(patterns: tuple[PreparedPattern, ...]) -> re.Pattern[str] | None:
    """Compile the union of *patterns* into one regex, or None if that cannot be done.

    pathspec names a group inside every gitignore regex; the name is dropped here because an
    alternation cannot repeat it and the union only has to answer whether anything matched.

    :param patterns: The prepared patterns of one spec.
    :return: A regex matching exactly the paths at least one pattern matches.
    """
    sources = []
    for prepared in patterns:
        regex = prepared.pattern.regex
        if regex is None:
            return None
        sources.append(f"(?:{regex.pattern.replace('(?P<ps_d>', '(?:')})")
    if not sources:
        return None
    try:
        return re.compile("|".join(sources))
    except re.error:  # pragma: no cover - a pattern shape the union cannot express
        return None


def _read_or_none(path: str) -> str | None:
    """Return a text file's content, undecodable bytes ignored, or None when it is not a readable file."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            return handle.read()
    except OSError:
        return None


def _digest(text: str) -> str:
    """A short content digest: the cache keeps keys, never whole ignore files."""
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).hexdigest()


def _load_ignore_for_dir(
    directory: str,
) -> tuple[GitIgnoreSpec, tuple[PreparedPattern, ...], re.Pattern[str] | None] | None:
    """Load and compile the gitignore and zembleignore of a dir, with their per-pattern decisions."""
    gitignore = f"{directory}/.gitignore"
    zembleignore = f"{directory}/.zembleignore"
    files = (gitignore, zembleignore)
    contents = (_read_or_none(gitignore), _read_or_none(zembleignore))
    key = (directory, *(None if text is None else _digest(text) for text in contents))
    with _SPEC_LOCK:
        if key in _SPEC_CACHE:
            _SPEC_CACHE.move_to_end(key)
            return _SPEC_CACHE[key]

    loaded = None
    compiled = [
        (GitIgnoreSpec.from_lines(text.splitlines()).patterns, file)
        for file, text in zip(files, contents, strict=True)
        if text
    ]
    if compiled:
        patterns = tuple(prepared for found, file in compiled for prepared in _prepare(found, file))
        spec = GitIgnoreSpec([pattern for found, _file in compiled for pattern in found])
        loaded = (spec, patterns, _prefilter(patterns))
    with _SPEC_LOCK:
        _SPEC_CACHE[key] = loaded
        if len(_SPEC_CACHE) > _MAX_SPEC_CACHE:
            _SPEC_CACHE.popitem(last=False)
    return loaded


def compile_ignore(patterns: Sequence[str]) -> GitIgnoreSpec | None:
    """Compile gitignore-style patterns into one spec matched against root-relative paths.

    The one place a caller-supplied pattern list becomes a matcher, so a query-time filter
    and a build-time exclusion answer the same question the same way.

    :param patterns: Gitignore-syntax patterns, relative to the root.
    :return: The spec, or None when there is nothing to match.
    """
    cleaned = [pattern for pattern in (raw.strip() for raw in patterns) if pattern]
    return GitIgnoreSpec.from_lines(cleaned) if cleaned else None


def walk_files(root: Path, extensions: Sequence[str], ignore: Sequence[str] | None = None) -> Iterator[Path]:
    """Yield files under root matching extensions, skipping ignored paths.

    :param root: Root directory to walk.
    :param extensions: List of file extensions to match.
    :param ignore: Additional patterns to ignore.
    :yield: Path to each file under root matching the criteria.
    :ytype: Path
    """
    for walked in walk_entries(root, extensions, ignore):
        yield walked.path


def walk_entries(
    root: Path,
    extensions: Sequence[str],
    ignore: Sequence[str] | None = None,
    mirrored_root: Path | None = None,
) -> Iterator[WalkedFile]:
    """Yield files under root matching extensions, with their root-relative paths.

    Directories matching DEFAULT_IGNORED_DIRS plus any names in ignore are skipped, and so is
    what a .gitignore or .zembleignore on the way down names. The built-in names and .gitignore
    say nothing about source git tracks below a `src` directory (`TrackedSource`).

    :param root: Root directory to walk.
    :param extensions: List of file extensions to match.
    :param ignore: Additional patterns to ignore.
    :param mirrored_root: A directory whose ignore files apply at *root* before root's own, for a
        root that is a copy of that directory's layout (a lane root that is no checkout).
    :yield: Each matching file and its path relative to root.
    :ytype: WalkedFile
    """
    specs = _root_specs(root, ignore, mirrored_root)
    yield from _walk(str(root), "", specs, frozenset(extensions), TrackedSource(root))


class TrackedSource:
    """What git tracks as source below the `src` directories of the checkouts one walk passes.

    AIDEV-NOTE: a `.gitignore` never speaks about a file git tracks, and the built-in names (`build/`, `dist/`) are
    a guess about output nobody tracks. Below a source root those names are packages and source sets: 17 tracked
    Java files (`src/server/java/.../server/build/`, `src/dist/java/`) were in no index, no graph and no clone
    report (2026-12-22). So what git tracks there is walked, a `.zembleignore` line of its own stays a decision, and
    being untracked never leaves anything out by itself. Outside `src` a tracked `dist/` is a committed bundle.
    git is asked once per checkout, and only when such a pattern names something below its `src`.
    """

    def __init__(self, root: Path | str) -> None:
        """Answer for paths relative to *root*."""
        self._root = str(root)
        self._checkouts: dict[str, str | None] = {}
        self._tracked: dict[str, frozenset[str]] = {}

    def lifts(self, pattern: Pattern, relative_path: str, base_offset: int, is_dir: bool) -> bool:
        """Return whether git's tracking takes a path away from an ignore pattern that matches it.

        :param pattern: The pattern, matched against paths relative to its own base.
        :param relative_path: The root-relative path it matched.
        :param base_offset: Number of leading characters of that path belonging to the pattern's base.
        :param is_dir: Whether the path is a directory's.
        """
        path = f"{self._root}/{relative_path}"
        if f"/{SOURCE_ROOT}/" not in path or self._checkout_of(os.path.dirname(path)) is None:
            return False
        if self._holds(relative_path, is_dir):
            return True
        # A pattern matches everything below a directory it matches, so it was judged at the highest one: lifted off
        # a package there, it says nothing about the new files and packages in it.
        end = relative_path.find("/", base_offset)
        while end != -1:
            if pattern.match_file(f"{relative_path[base_offset:end]}/") is not None:
                return self._holds(relative_path[:end], True)
            end = relative_path.find("/", end + 1)
        return False

    def _holds(self, relative_path: str, is_dir: bool) -> bool:
        """Return whether a path below a source root is source git tracks, or a directory holding some."""
        path = f"{self._root}/{relative_path}"
        checkout = self._checkout_of(os.path.dirname(path))
        if checkout is None:
            return False
        inside = path[len(checkout) + 1 :]
        if SOURCE_ROOT not in inside.split("/")[:-1]:
            return False
        # A directory that is gone hides nothing: its last files left git with it, and an index still holds them.
        return inside in self._tracked_in(checkout) or (is_dir and not os.path.lexists(path))

    def _checkout_of(self, directory: str) -> str | None:
        """Return the nearest directory at or above one that is a git checkout."""
        if directory not in self._checkouts:
            parent = os.path.dirname(directory)
            if os.path.lexists(f"{directory}/.git"):
                self._checkouts[directory] = directory
            else:
                self._checkouts[directory] = None if parent == directory else self._checkout_of(parent)
        return self._checkouts[directory]

    def _tracked_in(self, checkout: str) -> frozenset[str]:
        """Return the tracked source files below a checkout's source roots, with every directory above them."""
        from zemble.lane import tracked_files

        found = self._tracked.get(checkout)
        if found is None:
            names: Iterable[str] = ()
            try:
                names = tracked_files(Path(checkout))
            except (OSError, subprocess.SubprocessError) as error:
                logger.warning("git could not say what %s tracks (%s); ignore rules apply as written", checkout, error)
            extensions = frozenset(get_extensions((ContentType.CODE,)))
            held: set[str] = set()
            for name in names:
                if f"/{SOURCE_ROOT}/" in f"/{name}" and os.path.splitext(name)[1].lower() in extensions:
                    while name and name not in held:
                        held.add(name)
                        name = name.rpartition("/")[0]
            found = self._tracked[checkout] = frozenset(held)
        return found


def _root_specs(root: Path, ignore: Sequence[str] | None = None, mirrored_root: Path | None = None) -> list[IgnoreSpec]:
    """Build the specs every walk of *root* starts from: always-ignored directories, then a mirrored root's files.

    THE one home of where a walk's rules begin: the walk, a named path's check and the watcher read it.
    """
    built_in = GitIgnoreSpec.from_lines(sorted(_DEFAULT_IGNORED_DIRS), backend="simple").patterns
    given = GitIgnoreSpec.from_lines(ignore or [], backend="simple").patterns
    base_spec = GitIgnoreSpec([*built_in, *given], backend="simple")
    base_patterns = (*_prepare(built_in, _BUILT_IN), *_prepare(given, _GIVEN))
    specs = [
        IgnoreSpec(
            base=root, spec=base_spec, patterns=base_patterns, prefilter=_prefilter(base_patterns), base_offset=0
        )
    ]
    loaded = _load_ignore_for_dir(str(mirrored_root)) if mirrored_root is not None else None
    if loaded is not None:
        specs.append(IgnoreSpec(base=root, spec=loaded[0], patterns=loaded[1], prefilter=loaded[2], base_offset=0))
    return specs


def is_duplicate_worktree(root: Path | str, directory: Path | str) -> bool:
    """Return whether a directory below a walk root is a linked worktree of a checkout the root already holds.

    AIDEV-NOTE: a lane parked inside its own base (`<workspace>/lanes/<name>/<checkout>`) is the base's
    checkouts again. Walked into the base it made the zenit workspace's index refuse its 180 MB work
    ceiling (721 of 750 MB were lanes) and its graph refresh extract every lane, filling the disk with
    scratch. The rule is git's own fact (the worktree's `commondir`), never a folder name; a lane is
    indexed as its own root, where its checkouts' main worktrees lie outside and nothing is skipped.
    """
    from zemble.lane import main_worktree

    directory = Path(directory)
    if not (directory / ".git").is_file():
        return False
    main = main_worktree(directory)
    if main is None:
        return False
    resolved_root = Path(root).resolve()
    return main != directory.resolve() and (main == resolved_root or resolved_root in main.parents)


def is_parked_lane(root: Path | str, directory: Path | str, entries: Sequence[os.DirEntry[str]] | None = None) -> bool:
    """Return whether a directory below a walk root, no checkout itself, is a lane root of a tree the root holds.

    It is one when a checkout at most `zemble.lane.DISCOVERY_DEPTH` levels below it is a linked worktree
    whose main worktree sits at the same relative spot under a folder the root holds, the layout
    `zemble.lane` pairs a lane with its base by.

    AIDEV-NOTE: the lane's OWN files are the base's again too, not only its checkouts: zenit-dev copies
    the workspace's root files (2,294 changelog entries) into every `lanes/<name>/`, plus its run state
    and a Maven repository. Walked into the base they were bought once per lane under a lane-named
    capsule and again on every rewrite. Direct children cost one stat each; a child that is no checkout
    is listed once more, for a lane holding only `apps/<name>` checkouts.

    :param root: The walk root.
    :param directory: The directory to judge.
    :param entries: Its listing, when the caller already has one.
    """
    resolved_root = Path(root).resolve()
    if entries is None:
        entries = _listing(directory)
    folders = [entry for entry in entries if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)]
    plain: list[os.DirEntry[str]] = []
    for entry in folders:
        dot_git = Path(entry.path) / ".git"
        if not os.path.lexists(dot_git):
            plain.append(entry)
        elif dot_git.is_file() and _mirrors_base(resolved_root, Path(entry.path), (entry.name,)):
            return True
    for entry in plain:
        for inner in _listing(entry.path):
            if inner.name.startswith(".") or not inner.is_dir(follow_symlinks=False):
                continue
            if (Path(inner.path) / ".git").is_file() and _mirrors_base(
                resolved_root, Path(inner.path), (entry.name, inner.name)
            ):
                return True
    return False


def _listing(directory: Path | str) -> list[os.DirEntry[str]]:
    """List a directory, nothing when it cannot be read."""
    try:
        with os.scandir(directory) as scan:
            return list(scan)
    except OSError:
        return []


def _mirrors_base(resolved_root: Path, checkout: Path, spot: tuple[str, ...]) -> bool:
    """Return whether a linked worktree's main sits at the same relative *spot* under a folder the root holds."""
    from zemble.lane import main_worktree

    main = main_worktree(checkout)
    if main is None or main.parts[-len(spot) :] != spot:
        return False
    base = Path(*main.parts[: -len(spot)])
    return base == resolved_root or resolved_root in base.parents


def _holds_checkouts(directory: Path | str, entries: Sequence[os.DirEntry[str]] | None = None) -> bool:
    """Return whether a directory has a checkout directly below it: only then can a lane of it be parked inside."""
    if entries is None:
        entries = _listing(directory)
    return any(
        not entry.name.startswith(".")
        and entry.is_dir(follow_symlinks=False)
        and os.path.lexists(os.path.join(entry.path, ".git"))
        for entry in entries
    )


def _descends(
    root: Path | str, directory: str, lanes_possible: bool, entries: Sequence[os.DirEntry[str]] | None = None
) -> bool | None:
    """Return None when a walk of root never descends below a directory, else whether a lane root may lie below it.

    A parked lane root sits outside the root's nested checkouts, under a root holding checkouts, so it is
    looked for only there: a plain repository and the inside of every checkout cost no look at all.

    :param root: The walk root.
    :param directory: A directory strictly below the root.
    :param lanes_possible: Whether the root holds checkouts and no directory between it and this one is one.
    :param entries: The directory's listing, when the caller already has one.
    """
    if entries is None:
        git_entry = Path(directory) / ".git"
        has_git, git_file = os.path.lexists(git_entry), git_entry.is_file()
    else:
        dot_git = next((entry for entry in entries if entry.name == ".git"), None)
        has_git, git_file = dot_git is not None, dot_git is not None and dot_git.is_file()
    if git_file and is_duplicate_worktree(root, directory):
        return None
    if lanes_possible and not has_git and is_parked_lane(root, directory, entries):
        return None
    return lanes_possible and not has_git


def duplicate_tree_prefix(root: Path, relative_path: str) -> str | None:
    """Return the root-relative directory holding a path that the walk skips as a lane or worktree copy, or None."""
    segments = [segment for segment in relative_path.split("/") if segment]
    lanes_possible = len(segments) > 1 and _holds_checkouts(root)
    for depth in range(1, len(segments)):
        prefix = "/".join(segments[:depth])
        descends = _descends(root, str(root / prefix), lanes_possible)
        if descends is None:
            return prefix
        lanes_possible = descends
    return None


@dataclass(frozen=True)
class Ignored:
    """Where a walk stops on its way to a path, and why."""

    #: The root-relative directory or file the descent stopped at.
    prefix: str
    why: str


def ignored_prefix(
    root: Path,
    relative_path: str,
    ignore: Sequence[str] | None = None,
    mirrored_root: Path | None = None,
    tracked: TrackedSource | None = None,
) -> str | None:
    """Return the path prefix that keeps a root-relative path out of the walk, or None (see `ignored_at`)."""
    stop = ignored_at(root, relative_path, ignore, mirrored_root, tracked)
    return stop.prefix if stop is not None else None


def ignored_at(
    root: Path,
    relative_path: str,
    ignore: Sequence[str] | None = None,
    mirrored_root: Path | None = None,
    tracked: TrackedSource | None = None,
) -> Ignored | None:
    """Return what keeps a root-relative path out of the walk, or None.

    The walk decides per directory, so the answer names the segment the descent stopped
    at - `module/build` for anything under a build directory - rather than the file.

    :param root: The walk root the path is relative to.
    :param relative_path: A root-relative path, whether or not it exists.
    :param ignore: Additional patterns the walk was given.
    :param mirrored_root: The mirrored root the walk was given (see `walk_entries`).
    :param tracked: What git tracks below this root, for a caller asking about many paths: each `TrackedSource` asks
        git once per checkout, so one per path would run git for every file of an ignored folder below `src`.
    :return: The prefix that was ignored and the rule that did it, or None when the walk would have reached the path.
    """
    specs = _root_specs(root, ignore, mirrored_root)
    tracked = tracked if tracked is not None else TrackedSource(root)
    segments = [segment for segment in relative_path.split("/") if segment]
    directory = str(root)
    walked = ""
    lanes_possible = len(segments) > 1 and _holds_checkouts(root)
    for index, segment in enumerate(segments):
        loaded = _load_ignore_for_dir(directory)
        if loaded is not None:
            specs = [
                *specs,
                IgnoreSpec(
                    base=Path(directory),
                    spec=loaded[0],
                    patterns=loaded[1],
                    prefilter=loaded[2],
                    base_offset=len(walked) + 1 if walked else 0,
                ),
            ]
        walked = f"{walked}/{segment}" if walked else segment
        decided = _deciding(walked, index < len(segments) - 1, specs, tracked)
        if decided is not None and decided.include:
            return Ignored(walked, f"`{str(decided.pattern.pattern).strip()}` in {decided.origin} leaves out {walked}")
        if index < len(segments) - 1:
            descends = _descends(root, f"{directory}/{segment}", lanes_possible)
            if descends is None:
                return Ignored(walked, f"{walked} holds linked worktrees of checkouts this root already holds")
            lanes_possible = descends
        directory = f"{directory}/{segment}"
    return None


def _deciding(
    relative_path: str, is_dir: bool, specs: list[IgnoreSpec], tracked: TrackedSource
) -> PreparedPattern | None:
    """Return the ignore pattern that decides about a root-relative path (`include`: it is ignored), or None.

    The last pattern that matches decides, so they are read from the last one back. A base root whose ignore file
    starts with `*` matches every path of its lanes, and read forwards each one ran through all the patterns after it.
    A pattern git's tracking lifts off the path is read as if it were not there.
    """
    for ignore_spec in reversed(specs):
        relative_str = relative_path[ignore_spec.base_offset :]
        # We need to add a trailing slash. Gitignore matches dirs as trailing '/'.
        if is_dir:
            relative_str += "/"

        if ignore_spec.prefilter is not None and ignore_spec.prefilter.search(relative_str) is None:
            continue

        for prepared in reversed(ignore_spec.patterns):
            if prepared.pattern.match_file(relative_str) is None:
                continue
            if prepared.untracked_only and tracked.lifts(
                prepared.pattern, relative_path, ignore_spec.base_offset, is_dir
            ):
                continue
            return prepared

    return None


def _walk(
    directory: str,
    relative_path: str,
    inherited_specs: list[IgnoreSpec],
    extensions: frozenset[str],
    tracked: TrackedSource,
    root: str | None = None,
    lanes_possible: bool | None = None,
) -> Iterator[WalkedFile]:
    """Recursive function for walking files under a directory.

    :param tracked: What git tracks in the checkouts of this walk, one object for the whole of it.
    :param lanes_possible: Whether a parked lane root may lie here (see `_descends`); None at the root.
    """
    root = directory if root is None else root
    loaded = _load_ignore_for_dir(directory)
    if loaded is not None:
        inherited_specs = [
            *inherited_specs,
            IgnoreSpec(
                base=Path(directory),
                spec=loaded[0],
                patterns=loaded[1],
                prefilter=loaded[2],
                base_offset=len(relative_path) + 1 if relative_path else 0,
            ),
        ]

    with os.scandir(directory) as scan:
        entries = sorted(scan, key=lambda entry: entry.name)

    if not relative_path:
        lanes_possible = _holds_checkouts(directory, entries)
    else:
        # The entries are already listed, so only a `.git` file or a folder outside every checkout costs a look.
        descends = _descends(root, directory, bool(lanes_possible), entries)
        if descends is None:
            return
        lanes_possible = descends

    for entry in entries:
        # Don't follow symlinks
        if entry.is_symlink():
            continue
        is_dir = entry.is_dir()
        child_relative = f"{relative_path}/{entry.name}" if relative_path else entry.name
        decided = _deciding(child_relative, is_dir, inherited_specs, tracked)
        if decided is not None and decided.include:
            continue
        found = decided is not None and decided.bypasses_extensions

        if is_dir:
            yield from _walk(entry.path, child_relative, inherited_specs, extensions, tracked, root, lanes_possible)
        elif entry.is_file() and (found or os.path.splitext(entry.name)[1].lower() in extensions):
            yield WalkedFile(path=Path(entry.path), relative_path=child_relative, stat=entry.stat())
