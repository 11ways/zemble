import argparse
import io
import json
import os
import sys
import warnings
from collections.abc import Collection, Sequence
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from shutil import rmtree
from typing import Any, Literal, get_args

from zemble.cache import (
    cached_index_compatible,
    covering_content,
    find_index_from_cache_folder,
    has_cached_index,
    indexed_ancestor_hint,
    resolve_cache_folder,
    resolve_index_root,
)
from zemble.cache_orphans import (
    DEFAULT_MAX_AGE_DAYS,
    KEY_DIR_NAME,
    ROOT_GONE_KINDS,
    OrphanKind,
    find_orphans,
    remove_orphan,
)
from zemble.daemon.cli import add_daemon_parser, run_daemon
from zemble.dedup.cli import add_dupes_parser, run_dupes
from zemble.embedding.cli import EMBED_STATUS_COMMANDS, add_embed_status_parser, run_embed_status
from zemble.embedding.gc import DEFAULT_GRACE_DAYS, MIN_GRACE_DAYS, collect_embeddings, day_text, vacuum_note
from zemble.embedding.pricing import CONFIRM_ENV, EmbeddingBudgetExceeded, confirmed
from zemble.embedding.registry import EmbedderSpecError, resolve_embedder_spec
from zemble.embedding.server_cli import EMBED_SERVER_COMMANDS, add_embed_server_parser, run_embed_server
from zemble.evidence.cli import EVIDENCE_COMMANDS, add_evidence_parser, run_evidence
from zemble.graph.cli import add_graph_parser, run_graph
from zemble.health.cli import HEALTH_COMMANDS, add_health_parser, run_health
from zemble.home.cli import HOME_COMMANDS, add_home_parser, run_home
from zemble.index import ZembleIndex, resolve_embedder
from zemble.index.overlay import build_overlay, overlay_folder
from zemble.index.scope import megabytes
from zemble.index.types import PersistencePath
from zemble.installer.agents import AGENTS, IntegrationType
from zemble.lane import find_lane
from zemble.refusal import Refused
from zemble.rerank.registry import RerankerSpecError, load_reranker
from zemble.runtime.cli import STATUS_COMMANDS, add_status_parser, run_status
from zemble.stats import format_savings_report
from zemble.types import ContentType
from zemble.userenv import load_user_env
from zemble.utils import describe_unresolved_location, format_results, format_stats, is_git_url
from zemble.version import __version__


def _cli_dispatch_args(parser: argparse.ArgumentParser) -> frozenset[str]:
    """Every first argument that selects the subcommand CLI over the MCP server: the parser's own words.

    Derived rather than listed: a hand-kept list silently sent a newly declared subcommand to the MCP parser.
    """
    commands = {
        name for action in parser._actions if isinstance(action, argparse._SubParsersAction) for name in action.choices
    }
    return frozenset(commands | set(parser._option_string_actions))


_CLEAR_CHOICE = Literal["all", "index", "savings", "orphans", "gone", "embeddings"]

#: Subcommands that own their own runner and return an exit code.
_SUBCOMMAND_RUNNERS = {
    "graph": run_graph,
    "dupes": run_dupes,
    "daemon": run_daemon,
    **dict.fromkeys(EVIDENCE_COMMANDS, run_evidence),
    **dict.fromkeys(HOME_COMMANDS, run_home),
    **dict.fromkeys(HEALTH_COMMANDS, run_health),
    **dict.fromkeys(EMBED_STATUS_COMMANDS, run_embed_status),
    **dict.fromkeys(EMBED_SERVER_COMMANDS, run_embed_server),
    **dict.fromkeys(STATUS_COMMANDS, run_status),
}


def _build_index(
    path: str, content: list[ContentType], embedder: str | None = None, exclude: Sequence[str] = ()
) -> ZembleIndex:
    """Build, or route to, the index that answers a request for a path.

    A sub-directory of an already indexed tree is answered from that tree's index, filtered
    to the sub-directory, instead of being embedded all over again as an index of its own.
    `exclude` prunes the walk only when this path has no index yet; an existing index is
    filtered at query time by the caller instead, which never re-embeds anything.

    :param path: Local path or git URL.
    :param content: Content types to index.
    :param embedder: Embedder spec, or None for the environment default.
    :param exclude: Gitignore-style patterns a first build must skip.
    :return: The index to answer with.
    """
    if is_git_url(path):
        return ZembleIndex.from_git(path, content=content, embedder=embedder)
    model_id = resolve_embedder(embedder).model_id
    lane = _lane_overlay(path, content, embedder, model_id)
    if lane is not None:
        return lane
    root, prefix = resolve_index_root(path, model_id, content)
    pruned = () if has_cached_index(root, content) else tuple(exclude)
    index = ZembleIndex.from_path(root, content=content, embedder=embedder, exclude=pruned)
    if prefix is None:
        return index
    view = index.subtree(prefix)
    if view is not None:
        return view
    print(f"the {root} index holds nothing under {path}; indexing it on its own", file=sys.stderr)
    return ZembleIndex.from_path(path, content=content, embedder=embedder, exclude=tuple(exclude))


def _lane_overlay(path: str, content: list[ContentType], embedder: str | None, model_id: str) -> ZembleIndex | None:
    """Answer a path inside a lane from its base's index plus the lane's delta, or None outside every lane."""
    found = find_lane(path, lambda base: cached_index_compatible(base, model_id, content))
    if found is None:
        return None
    lane, prefix = found
    stored = covering_content(str(lane.base), model_id, content, None, ())
    base = ZembleIndex.from_path(lane.base, content=stored, embedder=embedder)
    overlay = build_overlay(lane, base, overlay_folder(find_index_from_cache_folder(str(lane.root), stored)))
    view = overlay if prefix is None else overlay.subtree(prefix)
    narrowed = view.for_content(content) if view is not None else None
    if narrowed is None:
        raise ValueError(f"No indexed file under {path}")
    return narrowed


def _add_embedder_arg(p: argparse.ArgumentParser) -> None:
    """Add --embedder to a subparser."""
    p.add_argument(
        "--embedder",
        default=None,
        metavar="SPEC",
        help=(
            "Embedder spec: model2vec:<hf-model>, voyage:<model>[@<dims>], or openai:<base_url>#<model>[@<dims>]. "
            f"Default: $ZEMBLE_EMBEDDER, else {resolve_embedder_spec()}."
        ),
    )


def _run_stats(path: str, content: list[ContentType], embedder: str | None = None, no_daemon: bool = False) -> None:
    """Handle the `stats` subcommand: report what an index holds and which embedder built it."""
    remote = _via_daemon("stats", {"path": path, "content": [c.value for c in content]}, no_daemon, embedder)
    if remote is not None:
        print(json.dumps(remote))
        return
    print(json.dumps(format_stats(path, _load_index(path, content, embedder))))


def _run_index(path: str, content: list[ContentType], embedder: str | None = None, no_daemon: bool = False) -> None:
    """Handle the `index` subcommand: build a folder's index, or bring it up to date, then report it.

    Unlike `stats`, it does not return before the index is current: the daemon may answer `stats`
    from a stored generation it is still catching up in the background.

    :raises SystemExit: With status 1 when the daemon refused or deferred bringing it up to date.
    """
    remote = _via_daemon("refresh", {"path": path, "content": [c.value for c in content]}, no_daemon, embedder)
    if remote is None:
        # A local build validates the stored index against the tree, or builds it: it is current on return.
        print(json.dumps(format_stats(path, _load_index(path, content, embedder))))
        return
    print(json.dumps(remote))
    rebuild = remote.get("rebuild") or {}
    if "refused" in rebuild or "deferred" in rebuild:
        print(
            f"{remote.get('root')} is NOT up to date: {rebuild.get('refused') or rebuild.get('deferred')}",
            file=sys.stderr,
        )
        sys.exit(1)


#: The commands that load one index and report it, all taking (path, content, embedder, no_daemon).
_INDEX_REPORTS = {"stats": _run_stats, "index": _run_index}


def _filtered(index: ZembleIndex, path: str, paths: Sequence[str], exclude: Sequence[str]) -> ZembleIndex:
    """Restrict an index to what `--paths` keeps and `--exclude` drops, exiting when nothing is left."""
    view = index.filtered(paths, exclude)
    if view is None:
        print(f"No indexed file under {path} survives --paths/--exclude.", file=sys.stderr)
        sys.exit(1)
    return view


def _add_filter_args(p: argparse.ArgumentParser) -> None:
    """Add --paths and --exclude, the two query-time narrowings every search surface shares."""
    p.add_argument(
        "--paths",
        nargs="+",
        default=[],
        metavar="PATH",
        help="Only answer from these sub-paths of the root (repo-relative).",
    )
    p.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        metavar="PATTERN",
        help=(
            "Gitignore-style patterns, relative to the root, dropped from the results; "
            "on a root with no index yet they also prune the walk that builds it."
        ),
    )


def _add_content_args(p: argparse.ArgumentParser) -> None:
    """Add --content and deprecated --include-text-files to a subparser."""
    p.add_argument(
        "--content",
        nargs="+",
        default=["code"],
        choices=[ct.value for ct in ContentType] + ["all"],
        metavar="TYPE",
        help="Content types to search (space-separated, e.g. --content code docs). Choices: code, docs, config, all. Default: code.",
    )
    p.add_argument(
        "--include-text-files",
        action="store_true",
        help="Deprecated. Use --content all instead.",
    )


def main() -> None:
    """Entry point for the zemble command-line tool."""
    load_user_env()
    # Non-UTF-8 Windows consoles can't encode glyphs like "✓" and would otherwise crash.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] in _cli_dispatch_args(_build_parser()):
        _cli_main()
    else:
        _mcp_main()


#: The first argument that runs the MCP server for nib (docs/nib-provider.md) instead of plain MCP.
_NIB_PROVIDER_MODE = "nib-provider"
#: The modes the bare `zemble` command's MCP server accepts.
_MCP_MODES = ("mcp", _NIB_PROVIDER_MODE)


def _mcp_main() -> None:
    parser = argparse.ArgumentParser(
        prog="zemble",
        description="Instant local code search for agents.",
    )
    _add_content_args(parser)
    parser.add_argument(
        "mode",
        nargs="?",
        choices=_MCP_MODES,
        help="Run the MCP stdio server (`mcp`, also the default), or answer for nib as its provider (`nib-provider`).",
    )
    _add_daemon_arg(parser)
    args = parser.parse_args()
    if args.no_daemon:
        from zemble.daemon import client

        client.disable_for_this_process("--no-daemon")
    from model2vec.utils import get_package_extras

    if any(find_spec(dep) is None for dep in get_package_extras("zemble", "mcp")):
        print("MCP dependencies are not installed. Run: pip install 'zemble[mcp]'", file=sys.stderr)
        raise SystemExit(1)
    import asyncio

    from zemble.mcp import force_exit_if_threads_linger, serve

    content = _resolve_content(args.content, args.include_text_files)
    asyncio.run(serve(content, nib=args.mode == _NIB_PROVIDER_MODE))
    # An MCP server that returned on stdin EOF must actually leave, even if a loaded library
    # parked a non-daemon thread; a lingering server keeps serving nothing but stale code.
    force_exit_if_threads_linger()


def _resolve_content(content: list[str], include_text_files: bool) -> list[ContentType]:
    """Resolve --content and the deprecated --include-text-files into a list of ContentType values."""
    if include_text_files:
        warnings.warn(
            "--include-text-files is deprecated and will be removed in a future version. Use --content all instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if include_text_files or "all" in content:
        return [ContentType.CODE, ContentType.DOCS, ContentType.CONFIG]
    return [ContentType(c) for c in content]


#: Marks an argparse argument whose value is a filesystem root a build could run over. THE
#: declaring home of "this subcommand names a tree": a parser declares one through
#: :func:`add_root_arg` whatever it spells the argument, and the drift test that demands
#: `--yes` classifies on the marker alone - `path`, `repo` and `workspace` are one fact.
ROOT_ARGUMENT_MARKER = "zemble_root_argument"

#: Marks a parser that works on NO filesystem tree, and so can reach no seam that refuses one.
#: The other half of the same declaration: absence of a root is a claim somebody makes, never
#: something read off the spelling of an argument.
NO_ROOT_MARKER = "zemble_declares_no_root"


class RootUse(Enum):
    """Whether a subcommand works on a filesystem tree, declared by the parser itself.

    UNDECLARED is not a third answer, it is the absence of one, and the drift test that demands
    ``--yes`` refuses it: a new subcommand is classified by the person who adds it. Reading a
    fixed list of argument spellings instead was wrong twice - first it knew only ``path``, then
    only five names - because a list of names nothing binds to the arguments actually shipped
    exempts every spelling it has not heard of, which is the one direction this may not fail in.
    """

    NAMES_A_ROOT = "names a filesystem root"
    NONE = "declared root-less"
    UNDECLARED = "undeclared"


#: Marks a root argument that also takes a remote git URL, which a build clones instead of walking.
GIT_URL_MARKER = "zemble_root_takes_git_url"

#: The namespace attribute naming the leaf parser that declared the root arguments to check.
_ROOT_PARSER_DEST = "zemble_root_parser"


def add_root_arg(
    parser: argparse.ArgumentParser, name: str = "path", *, git_url: bool = False, **kwargs: Any
) -> argparse.Action:
    """Declare the argument naming the tree a subcommand works on.

    :param parser: The subcommand's own parser.
    :param name: What this subcommand calls it; free to differ, the marker is what is read.
    :param git_url: Whether a remote git URL is a tree here too; elsewhere it is refused like any non-directory.
    :param **kwargs: Passed straight through to ``add_argument``.
    :return: The declared action, marked as naming a filesystem root.
    """
    action = parser.add_argument(name, **kwargs)
    setattr(action, ROOT_ARGUMENT_MARKER, True)
    setattr(action, GIT_URL_MARKER, git_url)
    parser.set_defaults(**{_ROOT_PARSER_DEST: parser})
    return action


def require_root_directories(args: argparse.Namespace) -> None:
    """Exit with a one-line usage error, status 2, when a parsed root argument names no directory.

    It runs before any runner: a daemon reads a root that is no directory as a lane removed and fails with a
    traceback. When another positional is a directory, the two were most likely given in the wrong order.

    :raises SystemExit: With status 2 on the first root that is neither a directory nor an accepted git URL.
    """
    parser = getattr(args, _ROOT_PARSER_DEST, None)
    if parser is None:
        return
    positionals = [action for action in parser._actions if not action.option_strings]
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if not getattr(action, ROOT_ARGUMENT_MARKER, False) or not isinstance(value, str):
            continue
        if Path(value).expanduser().is_dir() or (getattr(action, GIT_URL_MARKER, False) and is_git_url(value)):
            continue
        swapped = [
            other.dest
            for other in positionals
            if other is not action
            and isinstance(getattr(args, other.dest, None), str)
            and Path(getattr(args, other.dest)).expanduser().is_dir()
        ]
        hint = f"; did you swap {action.dest} and {swapped[0]}?" if swapped else ""
        parser.exit(2, f"{parser.prog}: error: {value} is not a directory{hint}\n")


def declare_no_root(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Declare that a subcommand works on no filesystem tree, so nothing it does can be refused.

    :param parser: The subcommand's own parser.
    :return: The same parser, so a call can wrap ``add_parser``.
    """
    setattr(parser, NO_ROOT_MARKER, True)
    return parser


def root_use(parser: argparse.ArgumentParser) -> RootUse:
    """Return what a subcommand declares about the tree it works on.

    Its own declaration only: a parent that merely groups subcommands names no tree, and every
    leaf under it has to answer for itself.

    :param parser: The subcommand's parser.
    :return: Which of the two declarations it carries, or UNDECLARED when it carries neither.
    :raises ValueError: If it carries both, which is a contradiction no reader can resolve.
    """
    names_root = any(getattr(action, ROOT_ARGUMENT_MARKER, False) for action in parser._actions)
    no_root = bool(getattr(parser, NO_ROOT_MARKER, False))
    if names_root and no_root:
        raise ValueError(f"{parser.prog!r} declares a root argument and no root at all; only one can be true")
    if names_root:
        return RootUse.NAMES_A_ROOT
    return RootUse.NONE if no_root else RootUse.UNDECLARED


def _add_confirm_arg(p: argparse.ArgumentParser) -> None:
    """Add -y/--yes: the command-line half of both scope guards and the budget guard."""
    p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        # Its own dest: `install --yes` means something else entirely and must not confirm a bill.
        dest="confirm_embedding",
        help=f"Index and embed whatever this build costs, past every ceiling (also: {CONFIRM_ENV}=1).",
    )


def _apply_embedding_confirmation(args: argparse.Namespace) -> None:
    """Turn --yes into the environment variable the budget guard reads, its one source of truth."""
    if getattr(args, "confirm_embedding", False):
        os.environ[CONFIRM_ENV] = "1"


def _add_daemon_arg(p: argparse.ArgumentParser) -> None:
    """Add --no-daemon to a subparser."""
    p.add_argument(
        "--no-daemon",
        action="store_true",
        help="Explicitly allow local indexes instead of using the daemon; ZEMBLE_DAEMON=0 alone does not allow this.",
    )


def _via_daemon(
    cmd: str, args: dict[str, object], no_daemon: bool, embedder: str | None, local_option: str | None = None
) -> dict | None:
    """Try to answer one command from the warm daemon.

    :param cmd: Daemon command name.
    :param args: Command arguments.
    :param no_daemon: Whether the user asked for the in-process path.
    :param embedder: An explicit embedder spec, which the daemon does not serve.
    :param local_option: Another override that requires an explicit local opt-out.
    :return: The daemon's result, or None when this process must answer itself.
    :raises SystemExit: If the daemon deliberately refused the command.
    """
    from zemble.daemon import client
    from zemble.daemon.protocol import CommandFailed, DaemonError, failure_message

    if no_daemon:
        # An explicit opt-out is not a failure: no fallback line is printed for it.
        client.disable_for_this_process("--no-daemon")
        return None
    if client.in_process():
        return None
    option = local_option or ("--embedder" if embedder is not None else "--yes" if confirmed() else None)
    if option is not None:
        print(f"{option} requires explicit --no-daemon; the daemon uses its own configuration.", file=sys.stderr)
        raise SystemExit(1)
    try:
        result = client.answer(cmd, args)
        if not isinstance(result, dict):
            raise client.AnswerHere(str(CommandFailed("daemon returned an invalid payload")))
        return result
    except client.AnswerHere as exc:
        # zemble never fails a query: what the daemon cannot answer, this process does.
        print(f"{exc}; answering in this process.", file=sys.stderr)
        client.answer_here(str(exc))
        return None
    except DaemonError as exc:
        print(failure_message(exc), file=sys.stderr)
        raise SystemExit(1)


def _load_index(
    path: str, content: list[ContentType], embedder: str | None = None, exclude: Sequence[str] = ()
) -> ZembleIndex:
    """Build or route to an index, exiting on FileNotFoundError, a bad embedder spec or a refused build.

    :param path: Local path or git URL.
    :param content: Content types to index.
    :param embedder: Embedder spec, or None for the environment default.
    :param exclude: Gitignore-style patterns a first build must skip.
    :return: The index to answer with.
    """
    from zemble.daemon import client

    if not client.in_process():
        print("Local indexing requires explicit --no-daemon; the daemon owns indexes.", file=sys.stderr)
        sys.exit(1)
    try:
        return _build_index(path, content, embedder, exclude)
    except EmbeddingBudgetExceeded as e:
        hint = indexed_ancestor_hint(path, content)
        print(f"{e} {hint}" if hint else str(e), file=sys.stderr)
        sys.exit(1)
    # The base class, not a hand-maintained union of its subclasses: every deliberate refusal
    # is the same answer here, and a third refusal type must not escape as a traceback because
    # nobody remembered to add it to a list. The clause above is narrower on purpose - only a
    # spending refusal earns the "an ancestor is already indexed" hint.
    except (Refused, FileNotFoundError, EmbedderSpecError) as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)


def _run_search(
    path: str,
    query: str,
    top_k: int,
    content: list[ContentType],
    max_snippet_lines: int | None,
    embedder: str | None = None,
    no_daemon: bool = False,
    reranker: str | None = None,
    paths: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> None:
    """Handle the `search` subcommand."""
    # An explicit --reranker cannot ride the protocol; require a deliberate local opt-out.
    remote = _via_daemon(
        "search",
        {
            "path": path,
            "query": query,
            "top_k": top_k,
            "content": [c.value for c in content],
            "max_snippet_lines": max_snippet_lines,
            "paths": list(paths),
            "exclude": list(exclude),
        },
        no_daemon,
        embedder,
        local_option="--reranker" if reranker is not None else None,
    )
    if remote is not None:
        print(json.dumps(remote))
        return
    index = _load_index(path, content, embedder, exclude)
    try:
        pairwise = load_reranker(reranker)
    except RerankerSpecError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
    view = _filtered(index, path, paths, exclude)
    results = view.search(query, top_k=top_k, max_snippet_lines=max_snippet_lines, reranker=pairwise)
    out = format_results(query, results, max_snippet_lines) if results else {"error": "No results found."}
    print(json.dumps(out))


def _run_find_related(
    path: str,
    file_path: str,
    line: int,
    top_k: int,
    content: list[ContentType],
    max_snippet_lines: int | None,
    embedder: str | None = None,
    no_daemon: bool = False,
    paths: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> None:
    """Handle the `find-related` subcommand."""
    remote = _via_daemon(
        "find_related",
        {
            "path": path,
            "file_path": file_path,
            "line": line,
            "top_k": top_k,
            "content": [c.value for c in content],
            "max_snippet_lines": max_snippet_lines,
            "paths": list(paths),
            "exclude": list(exclude),
        },
        no_daemon,
        embedder,
    )
    if remote is not None:
        if remote.get("unresolved_location"):
            print(remote["error"], file=sys.stderr)
            sys.exit(1)
        print(json.dumps(remote))
        return
    index = _load_index(path, content, embedder, exclude)
    chunk = index.chunk_at(file_path, line)
    if chunk is None:
        print(describe_unresolved_location(index, file_path, line), file=sys.stderr)
        sys.exit(1)
    view = _filtered(index, path, paths, exclude)
    results = view.find_related(chunk, top_k=top_k, max_snippet_lines=max_snippet_lines)
    label = f"Chunks related to {file_path}:{line}"
    out = (
        format_results(label, results, max_snippet_lines)
        if results
        else {"error": f"No related chunks found for {file_path}:{line}."}
    )
    print(json.dumps(out))


def _clear_indexes(cache_folder: Path) -> None:
    """Remove all valid index entries from the cache folder."""
    indexes: set[Path] = set()
    for path in cache_folder.glob("*/index*"):
        if not KEY_DIR_NAME.match(path.parent.name):
            continue
        if PersistencePath.from_path(path).non_existing():
            continue
        indexes.add(path.parent)

    if not indexes:
        print(f"No indexes found to clear in `{cache_folder}`")
    else:
        for index_folder in indexes:
            rmtree(index_folder)
            print(f"Cleared index at `{index_folder}`")


def _clear_savings(cache_folder: Path) -> None:
    """Remove the savings file from the cache folder."""
    path = cache_folder / "savings.jsonl"
    if not path.exists():
        print(f"No savings file found at `{path}`")
    else:
        path.unlink()
        print(f"Cleared savings at `{path}`")


def _clear_orphans(
    cache_folder: Path, *, dry_run: bool, max_age_days: int, kinds: Collection[OrphanKind] | None = None
) -> None:
    """Remove (or with dry_run list) every cache entry nothing will read again, or only those of *kinds*, with its size."""
    orphans = [
        orphan
        for orphan in find_orphans(cache_folder, max_age_days=max_age_days)
        if kinds is None or orphan.kind in kinds
    ]
    if not orphans:
        print("No orphaned indexes found")
        return
    total = 0
    for orphan in orphans:
        where = f"`{orphan.detail}`" if orphan.detail else f"`{orphan.target}`"
        if dry_run:
            print(f"Would clear {orphan.kind.label} {where} ({megabytes(orphan.size)})")
            total += orphan.size
            continue
        if not remove_orphan(orphan):
            print(f"Kept {orphan.kind.label} {where}: in use")
            continue
        total += orphan.size
        if orphan.kind is OrphanKind.INDEX_ROOT_GONE:
            print(f"Cleared orphaned index for {where} ({megabytes(orphan.size)})")
        else:
            print(f"Cleared {orphan.kind.label} {where} ({megabytes(orphan.size)})")
    print(f"{'Would free' if dry_run else 'Freed'} {megabytes(total)} in total")


def _clear_embeddings(cache_folder: Path, *, dry_run: bool, grace_days: int) -> None:
    """Sweep (or with dry_run size up) the embedding vectors no index references and nobody used lately."""
    try:
        reports = collect_embeddings(cache_folder, grace_days=grace_days, dry_run=dry_run)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if not reports:
        print(f"No embedding cache found in `{cache_folder / 'embeddings'}`")
        return
    for report in reports:
        name = report.path.name
        if report.refused is not None:
            print(f"Skipped {name}: {report.refused}")
            continue
        unreferenced = report.rows - report.referenced
        since = day_text(report.stamps_since) if report.stamps_since is not None else "today"
        print(
            f"{name}: {report.rows} vectors, {report.referenced} referenced by {report.indexes} index(es), "
            f"{unreferenced} unreferenced; {report.swept} of those last used on {day_text(report.cutoff_day)} "
            f"or earlier, {unreferenced - report.swept} kept by the {grace_days}-day grace period "
            f"(vectors stored before use stamps existed count as used on {since})"
        )
        if dry_run:
            print(
                f"  would free about {megabytes(report.swept_bytes + report.slack_bytes)} of "
                f"{megabytes(report.size_before)} ({megabytes(report.swept_bytes)} of vectors, "
                f"{megabytes(report.slack_bytes)} of free pages and WAL; "
                f"{megabytes(report.free_page_bytes)} of free pages new vectors fill before the file grows)"
            )
            if report.holders:
                print(f"  a real run is refused while pid {', '.join(map(str, report.holders))} hold(s) it open")
        else:
            after = report.size_after if report.size_after is not None else report.size_before
            print(f"  {megabytes(report.size_before)} -> {megabytes(after)}")
            if report.rekeyed:
                print(
                    f"  {report.rekeyed} referenced vector(s) copied from their whole-text key to their path-free key"
                )
        note = vacuum_note(report, dry_run=dry_run)
        if note is not None:
            print(f"  {note}")


def _run_clear(
    clear_type: _CLEAR_CHOICE,
    *,
    dry_run: bool = False,
    grace_days: int = DEFAULT_GRACE_DAYS,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
) -> None:
    """Run the `clear` subcommand."""
    cache_folder = resolve_cache_folder()
    if dry_run and clear_type not in ("orphans", "gone", "embeddings"):
        raise SystemExit("--dry-run applies to `clear orphans`, `clear gone` and `clear embeddings` only")
    if clear_type == "index" or clear_type == "all":
        _clear_indexes(cache_folder)
    if clear_type == "savings" or clear_type == "all":
        _clear_savings(cache_folder)
    if clear_type == "orphans":
        _clear_orphans(cache_folder, dry_run=dry_run, max_age_days=max_age_days)
    if clear_type == "gone":
        _clear_orphans(cache_folder, dry_run=dry_run, max_age_days=max_age_days, kinds=ROOT_GONE_KINDS)
    if clear_type == "embeddings":
        _clear_embeddings(cache_folder, dry_run=dry_run, grace_days=grace_days)


def _build_parser() -> argparse.ArgumentParser:
    """Build the whole command line, one subcommand at a time.

    :return: The parser, so a drift test can enumerate the subcommands it declares.
    """
    parser = argparse.ArgumentParser(prog="zemble")
    parser.add_argument("-V", "--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    search_p = sub.add_parser("search", help="Search a codebase.")
    search_p.add_argument("query", help="Natural language or code query.")
    add_root_arg(
        search_p, nargs="?", default=".", git_url=True, help="Local path or git URL (default: current directory)."
    )
    search_p.add_argument("-k", "--top-k", type=int, default=5, help="Number of results (default: 5).")
    search_p.add_argument(
        "--max-snippet-lines",
        type=int,
        default=None,
        metavar="N",
        help="Lines of source per result (default: full chunk). 10 = signature + body, 0 = no code.",
    )
    search_p.add_argument(
        "--reranker",
        default=None,
        metavar="SPEC",
        help="Pairwise reranker over the top candidates: none (default), cross:<hf-model>, voyage:<model>.",
    )
    _add_filter_args(search_p)
    _add_content_args(search_p)
    _add_embedder_arg(search_p)
    _add_confirm_arg(search_p)
    _add_daemon_arg(search_p)

    stats_p = sub.add_parser("stats", help="Show what an index contains, including its embedder and dimensions.")
    add_root_arg(
        stats_p, nargs="?", default=".", git_url=True, help="Local path or git URL (default: current directory)."
    )
    _add_content_args(stats_p)
    _add_embedder_arg(stats_p)
    _add_confirm_arg(stats_p)
    _add_daemon_arg(stats_p)

    index_p = sub.add_parser("index", help="Build a folder's index, or bring it up to date, and report what it holds.")
    add_root_arg(
        index_p, nargs="?", default=".", git_url=True, help="Local path or git URL (default: current directory)."
    )
    _add_content_args(index_p)
    _add_embedder_arg(index_p)
    _add_confirm_arg(index_p)
    _add_daemon_arg(index_p)

    clear_p = declare_no_root(sub.add_parser("clear", help="Clear the index cache."))
    clear_p.add_argument(
        "type",
        choices=list(get_args(_CLEAR_CHOICE)),
        help=(
            "Type of cache to clear. `orphans` removes entries nothing reads again (roots gone, stale git-URL "
            "indexes, unused embedder files, the graphs and clone-report indexes of other zemble versions, temp "
            "leftovers); `gone` only the caches of "
            "roots that no longer exist (removed lanes), which the daemon prunes itself every few hours; "
            "`embeddings` sweeps vectors no index references and VACUUMs."
        ),
    )
    clear_p.add_argument(
        "--dry-run", action="store_true", help="List what `orphans`/`embeddings` would free, deleting nothing."
    )
    clear_p.add_argument(
        "--grace-days",
        type=int,
        default=DEFAULT_GRACE_DAYS,
        help=f"`embeddings`: keep unreferenced vectors used within this many days, at least {MIN_GRACE_DAYS} "
        f"(default: {DEFAULT_GRACE_DAYS}).",
    )
    clear_p.add_argument(
        "--max-age-days",
        type=int,
        default=DEFAULT_MAX_AGE_DAYS,
        help=(
            "`orphans`: git-URL indexes and unused embedder files older than this go "
            f"(default: {DEFAULT_MAX_AGE_DAYS})."
        ),
    )

    related_p = sub.add_parser("find-related", help="Find code similar to a specific location.")
    related_p.add_argument("file_path", help="File path as shown in search results.")
    related_p.add_argument("line", type=int, help="Line number (1-indexed).")
    add_root_arg(
        related_p, nargs="?", default=".", git_url=True, help="Local path or git URL (default: current directory)."
    )
    related_p.add_argument("-k", "--top-k", type=int, default=5, help="Number of results (default: 5).")
    related_p.add_argument(
        "--max-snippet-lines",
        type=int,
        default=None,
        metavar="N",
        help="Lines of source per result (default: full chunk). 10 = signature + body, 0 = no code.",
    )
    _add_filter_args(related_p)
    _add_content_args(related_p)
    _add_embedder_arg(related_p)
    _add_confirm_arg(related_p)
    _add_daemon_arg(related_p)

    declare_no_root(sub.add_parser("savings", help="Show token savings and usage stats."))

    add_graph_parser(sub)
    add_dupes_parser(sub)
    add_evidence_parser(sub)
    add_home_parser(sub)
    add_health_parser(sub)
    add_embed_status_parser(sub)
    add_embed_server_parser(sub)
    add_daemon_parser(sub)
    add_status_parser(sub)

    # Both configure agents, never a tree: their own `--yes` skips the confirmation prompt and
    # deliberately has nothing to do with confirming a bill.
    install_p = declare_no_root(sub.add_parser("install", help="Configure zemble across coding agents."))
    uninstall_p = declare_no_root(sub.add_parser("uninstall", help="Remove zemble configuration from coding agents."))
    for p, verb in ((install_p, "configure"), (uninstall_p, "remove configuration from")):
        p.add_argument(
            "--agent",
            nargs="+",
            choices=[a.id for a in AGENTS],
            metavar="AGENT",
            help=f"Agent(s) to {verb} non-interactively, e.g. --agent claude pi. Skips prompts.",
        )
        p.add_argument(
            "--type",
            nargs="+",
            choices=[*(t.value for t in IntegrationType), "all"],
            metavar="TYPE",
            help="Integrations to include (mcp, instructions, subagent, or all). Default: all. Requires --agent.",
        )
        p.add_argument(
            "-y",
            "--yes",
            action="store_true",
            help="Skip the confirmation prompt. Combine with --agent for a fully non-interactive run.",
        )

    return parser


def _cli_main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    require_root_directories(args)

    if getattr(args, "no_daemon", False):
        from zemble.daemon import client

        client.disable_for_this_process("--no-daemon")
    _apply_embedding_confirmation(args)

    runner = _SUBCOMMAND_RUNNERS.get(args.command)
    if runner is not None:
        raise SystemExit(runner(args))
    if args.command == "savings":
        print(format_savings_report())
    elif args.command in ("install", "uninstall"):
        if args.type and not args.agent:
            parser.error("--type requires --agent")

        from zemble.installer import run

        integration_ids = None if not args.type or "all" in args.type else [IntegrationType(t) for t in args.type]
        run(args.command, agent_ids=args.agent, integration_ids=integration_ids, yes=args.yes)
    elif args.command == "clear":
        _run_clear(args.type, dry_run=args.dry_run, grace_days=args.grace_days, max_age_days=args.max_age_days)
    elif args.command == "search":
        _run_search(
            args.path,
            args.query,
            args.top_k,
            _resolve_content(args.content, args.include_text_files),
            args.max_snippet_lines,
            args.embedder,
            args.no_daemon,
            args.reranker,
            args.paths,
            args.exclude,
        )
    elif args.command in _INDEX_REPORTS:
        _INDEX_REPORTS[args.command](
            args.path, _resolve_content(args.content, args.include_text_files), args.embedder, args.no_daemon
        )
    elif args.command == "find-related":
        _run_find_related(
            args.path,
            args.file_path,
            args.line,
            args.top_k,
            _resolve_content(args.content, args.include_text_files),
            args.max_snippet_lines,
            args.embedder,
            args.no_daemon,
            args.paths,
            args.exclude,
        )
