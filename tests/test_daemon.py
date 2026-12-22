"""Tests for the warm daemon: protocol, command table, auto-start, watcher, eviction."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import FakeEmbedder, git
from zemble.daemon import client, server
from zemble.daemon.cli import rotating_log_handler
from zemble.daemon.protocol import (
    LOG_BACKUP_COUNT,
    LOG_MAX_BYTES,
    CommandFailed,
    CommandOutgrown,
    CommandRefused,
    DaemonDisabled,
    DaemonError,
    DaemonUnavailable,
    ErrorKind,
    decode,
    encode,
    error_kind,
    lock_path,
    pid_path,
    read_pid,
    runtime_directory,
    socket_path,
)
from zemble.daemon.watch import IgnoreRules, RootWatcher, WatchSpec
from zemble.index.file_walker import walk_files
from zemble.index.files import get_extensions
from zemble.index.scope import WORK_LIMIT_ENV, estimate_tree
from zemble.index_cache import IndexCache, compute_cache_key
from zemble.types import ContentType, IndexStats


@pytest.fixture(autouse=True)
def daemon_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point the daemon's socket, cache and log at a throwaway directory."""
    runtime = tmp_path / "run"
    runtime.mkdir()
    monkeypatch.setenv("ZEMBLE_DAEMON_DIR", str(runtime))
    monkeypatch.setenv("ZEMBLE_CACHE_LOCATION", str(tmp_path / "cache"))
    monkeypatch.delenv("ZEMBLE_DAEMON", raising=False)
    # run() drops proxy variables from this process; delete them here so teardown restores them.
    for name in [name for name in os.environ if name.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(client, "_disabled_reason", None)
    yield runtime
    monkeypatch.setattr(client, "_disabled_reason", None)


@contextlib.contextmanager
def running_server(**kwargs: Any) -> Iterator[None]:
    """Run a real daemon in a background thread on the test's socket."""
    error: list[BaseException] = []

    def _target() -> None:
        try:
            asyncio.run(server.run(**kwargs))
        except BaseException as exc:  # pragma: no cover - surfaced by the assert below
            error.append(exc)

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not client.is_running():
        assert not error, error[0]
        time.sleep(0.02)
    # run() disables the client for its own process; in a thread that is this process too.
    client._disabled_reason = None
    assert client.is_running(), "daemon did not start"
    try:
        yield
    finally:
        client._disabled_reason = None
        with contextlib.suppress(DaemonError):
            client.call("shutdown", auto_start=False, timeout=5)
        thread.join(timeout=10)
        assert not error, error[0]


@pytest.fixture()
def no_embedder_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the daemon from loading a real embedding model."""

    async def _fake(self: Any) -> None:
        self._embedder = FakeEmbedder()
        self._model_ready.set()

    monkeypatch.setattr("zemble.index_cache.IndexCache.load_embedder_once", _fake)


def _daemon_with_fake_embedder(**kwargs: Any) -> server.Daemon:
    """Build a daemon whose cache is already backed by the deterministic test embedder."""
    daemon = server.Daemon(**kwargs)
    daemon.cache._embedder = FakeEmbedder()
    daemon.cache._model_ready.set()
    return daemon


def test_protocol_round_trip_over_a_real_socket(no_embedder_load: None) -> None:
    """A real daemon answers ping, reports status, refuses nonsense and shuts down cleanly."""
    with running_server(watch=False, idle_minutes=0):
        # 1. ping identifies the process answering.
        pong = client.call("ping", auto_start=False, timeout=10)
        assert pong["pong"] is True, "ping must answer"
        assert pong["pid"] == os.getpid(), "the in-thread daemon is this process"

        # 2. status describes an empty, non-watching daemon.
        status = client.call("status", auto_start=False, timeout=10)
        assert status["indexes"] == [], "nothing is loaded yet"
        assert status["requests"] >= 2, "status counts the requests it served"
        assert status["socket"] == str(socket_path()), "status names the socket it listens on"

        # 3. an unknown command is an error response, not a dropped connection.
        with pytest.raises(CommandFailed, match="unknown command"):
            client.call("does-not-exist", auto_start=False, timeout=10)

        # 4. the connection survives that error and still answers.
        assert client.call("ping", auto_start=False, timeout=10)["pong"] is True, "still alive"

    # 5. after shutdown the socket is gone and nothing answers.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and socket_path().exists():
        time.sleep(0.02)
    assert not socket_path().exists(), "shutdown removes the socket"
    assert not client.is_running(), "nothing answers after shutdown"


def test_daemon_drops_inherited_proxies_but_keeps_the_env_file_one(
    no_embedder_load: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spawning session's proxy dies before the daemon does, so only the user env file may set one."""
    env_file = tmp_path / "env"
    env_file.write_text("HTTPS_PROXY=http://stable-proxy:3128\n", encoding="utf-8")
    monkeypatch.setenv("ZEMBLE_ENV_FILE", str(env_file))
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:8155")
    monkeypatch.setenv("http_proxy", "http://localhost:8155")
    monkeypatch.setenv("NO_PROXY", "localhost")
    with running_server(watch=False, idle_minutes=0):
        assert os.environ.get("HTTPS_PROXY") == "http://stable-proxy:3128", "the env file's proxy is applied"
        assert "http_proxy" not in os.environ, "an inherited proxy of any case is dropped"
        assert "NO_PROXY" not in os.environ, "the inherited bypass list goes with the proxies"


def test_several_requests_share_one_connection(no_embedder_load: None) -> None:
    """The server reads one request per line and answers each in turn on the same connection."""
    with running_server(watch=False, idle_minutes=0):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
            raw.connect(str(socket_path()))
            with raw.makefile("rwb") as stream:
                for request_id in range(3):
                    stream.write(encode({"id": request_id, "cmd": "ping", "args": {}}))
                stream.flush()
                answers = [decode(stream.readline()) for _ in range(3)]
    assert [answer["id"] for answer in answers] == [0, 1, 2], "answers carry their request ids"
    assert all(answer["ok"] for answer in answers), "every answer succeeded"


def test_daemon_reads_added_limits_despite_a_stale_client_loaded_flag(no_embedder_load, tmp_path, monkeypatch):
    """A long-running client's loaded flag must not suppress new daemon limits in the file."""
    env_file = tmp_path / "daemon-env"
    env_file.write_text("ZEMBLE_DAEMON_MAX_INDEXES=1\nZEMBLE_DAEMON_MAX_RSS_MB=2048\n")
    monkeypatch.setenv("ZEMBLE_ENV_FILE", str(env_file))
    monkeypatch.setenv("_ZEMBLE_USER_ENV_LOADED", "1")
    monkeypatch.delenv("ZEMBLE_DAEMON_MAX_INDEXES", raising=False)
    monkeypatch.delenv("ZEMBLE_DAEMON_MAX_RSS_MB", raising=False)
    with patch.dict(os.environ), running_server(watch=False, idle_minutes=0):
        status = client.call("status", auto_start=False)
        assert status["max_indexes"] == 1
        assert status["max_rss_mb"] == 2048


def test_daemon_explicit_environment_limits_still_override_the_file(no_embedder_load, tmp_path, monkeypatch):
    """Rereading config does not override deliberate shell settings."""
    env_file = tmp_path / "daemon-env"
    env_file.write_text("ZEMBLE_DAEMON_MAX_INDEXES=1\nZEMBLE_DAEMON_MAX_RSS_MB=2048\n")
    monkeypatch.setenv("ZEMBLE_ENV_FILE", str(env_file))
    monkeypatch.setenv("_ZEMBLE_USER_ENV_LOADED", "1")
    monkeypatch.setenv("ZEMBLE_DAEMON_MAX_INDEXES", "2")
    monkeypatch.setenv("ZEMBLE_DAEMON_MAX_RSS_MB", "3072")
    with running_server(watch=False, idle_minutes=0):
        status = client.call("status", auto_start=False)
        assert status["max_indexes"] == 2
        assert status["max_rss_mb"] == 3072


@pytest.mark.anyio
async def test_every_command_answers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every entry in the command table answers, and an unknown name is refused."""
    daemon = _daemon_with_fake_embedder(watch=False)
    index = MagicMock()
    index.search.return_value = []
    index.chunks = []
    index.chunk_at.return_value = None
    index.chunks_of.return_value = []
    index.indexed_paths.return_value = []
    index.content = (ContentType.CODE,)
    index.embedder.model_id = "fake:test@256"
    index.stats = IndexStats(
        indexed_files=1, total_chunks=1, languages={"python": 1}, embedder="fake:test@256", dimensions=256
    )
    cache_key = compute_cache_key(str(tmp_path))

    async def _index_for(self: server.Daemon, args: dict[str, Any]) -> Any:
        return cache_key, index

    async def _rebuild(self: server.Daemon, key: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"added": 0}

    monkeypatch.setattr(server.Daemon, "index_for", _index_for)
    monkeypatch.setattr(server.Daemon, "rebuild", _rebuild)
    # The MCP module first: imported while `ensure_graph` is a stub, it would keep that stub for every later test.
    monkeypatch.setattr("zemble.graph.mcp.answer", lambda *args, **kwargs: '{"results": []}')
    monkeypatch.setattr("zemble.graph.cli.ensure_graph", lambda path, **kwargs: None)
    # The evidence handlers are exercised for real over a socket below; here only dispatch is.
    monkeypatch.setattr(server, "_with_graph", lambda root, work, **kwargs: {"stubbed": True})
    monkeypatch.setattr(server, "_health_need_mb", lambda root: 1.0)

    async def prepared(*args, **kwargs):
        return None

    monkeypatch.setattr(server.GraphJobs, "ensure", prepared)

    args_by_command = {
        "search": {"path": str(tmp_path), "query": "anything"},
        "find_related": {"path": str(tmp_path), "file_path": "a.py", "line": 1},
        "stats": {"path": str(tmp_path)},
        "architectural": {"path": str(tmp_path)},
        "graph": {"path": str(tmp_path), "command": "callers", "symbol": "Foo"},
        "explain": {"path": str(tmp_path), "query": "anything"},
        "outline": {"path": str(tmp_path), "target": "Thing"},
        "signatures": {"path": str(tmp_path), "symbol": "Thing.method"},
        "home": {"path": str(tmp_path), "description": "anything"},
        "health": {"path": str(tmp_path)},
        "refresh": {"path": str(tmp_path)},
        "evict": {"path": str(tmp_path)},
    }
    for command in server.COMMANDS:
        response = await daemon.handle({"id": 1, "cmd": command, "args": args_by_command.get(command, {})})
        assert response["ok"], f"{command} must answer: {response.get('error')}"

    unknown = await daemon.handle({"id": 2, "cmd": "nope", "args": {}})
    assert not unknown["ok"] and "unknown command" in unknown["error"], "unknown commands are refused"

    bad_args = await daemon.handle({"id": 3, "cmd": "ping", "args": []})
    assert not bad_args["ok"], "args must be an object"


@pytest.mark.anyio
async def test_architectural_candidates_never_wait_for_the_search_index(
    tmp_path: Path, graph_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A push waits 5 s for these notices; the graph names the files, so an index still loading holds nothing."""
    from zemble.graph.store import build_graph

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "Canonical.java").write_text(
        "class Canonical {\n  static int next(int a) { return a + 1; }\n}\n"
    )
    (tmp_path / "src" / "Old.java").write_text(
        "class Old {\n  /** @deprecated Use {@link Canonical#next(int)}. */\n"
        "  static int then(int a) { throw new Error(); }\n}\n"
    )
    build_graph(str(tmp_path), workers=1)
    loading: list[dict] = []
    never = asyncio.Event()

    async def index_for(self: server.Daemon, args: dict) -> None:
        loading.append(args)
        await never.wait()

    monkeypatch.setattr(server.Daemon, "index_for", index_for)
    daemon = server.Daemon(watch=True)
    async with asyncio.timeout(20):
        response = await daemon.handle({"id": 1, "cmd": "architectural", "args": {"path": str(tmp_path)}})
    assert response["ok"], response.get("error")
    members = {tuple(member["file_path"] for member in c["members"]) for c in response["result"]["candidates"]}
    assert members == {("src/Old.java", "src/Canonical.java")}, "the documented counterpart, paths as the caller's"
    await asyncio.sleep(0)
    assert len(loading) == 1, "the index is still loaded, for the watcher that keeps the graph current"

    # `paths` and `exclude` choose the files whose documentation is read; one that keeps none is no "nothing found".
    async def bounded(**bounds: list[str]) -> dict:
        return await daemon.handle({"id": 3, "cmd": "architectural", "args": {"path": str(tmp_path), **bounds}})

    assert (await bounded(paths=["src/Old.java"]))["result"]["candidates"], "the documented side is inside"
    assert (await bounded(exclude=["Old.java"]))["result"]["candidates"] == [], "the documented side is left out"
    assert "survives" in (await bounded(paths=["nowhere"]))["error"], "nothing was looked at"
    await asyncio.sleep(0)
    assert loading == [{"path": str(tmp_path)}], "one load for all these questions, narrowed by none of them"
    for url in ("https://example.com/repo", "git://example.com/repo"):
        refused = await daemon.handle({"id": 4, "cmd": "architectural", "args": {"path": url}})
        assert not refused["ok"], f"{url} has no graph here, which is no empty answer: {refused}"
    (load,) = daemon._beside.values()
    daemon.shutdown()
    await asyncio.wait([load], timeout=5)
    assert load.cancelled(), "a daemon that stops does not wait for it either"
    # A sub-directory reads its ancestor's graph, and only its own files of it.
    (tmp_path / "other").mkdir()
    nested = await daemon.handle({"id": 2, "cmd": "architectural", "args": {"path": str(tmp_path / "other")}})
    assert nested["ok"] and nested["result"]["candidates"] == [], "nothing of the files beside it"
    await daemon.graphs.close()


@pytest.mark.anyio
async def test_command_failure_is_reported_not_raised(tmp_path: Path) -> None:
    """A handler that raises becomes an error response, and the daemon stays up."""
    daemon = server.Daemon(watch=False)
    response = await daemon.handle({"id": 1, "cmd": "evict", "args": {}})
    assert not response["ok"] and "missing 'path'" in response["error"], "the reason is reported"

    response = await daemon.handle({"id": 2, "cmd": "search", "args": {"path": "git://example.com/repo"}})
    assert not response["ok"] and "https://" in response["error"], "unsafe transports are refused server-side"


def test_call_without_a_daemon_and_no_autostart() -> None:
    """With nothing listening and auto-start off, the client says so instead of hanging."""
    with pytest.raises(DaemonUnavailable, match="not running"):
        client.call("ping", auto_start=False)


def test_env_switch_disables_the_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    """ZEMBLE_DAEMON=0 stops the client before anything is spawned; the caller answers in its own process."""
    monkeypatch.setenv("ZEMBLE_DAEMON", "0")
    with pytest.raises(DaemonDisabled, match="ZEMBLE_DAEMON=0"):
        client.call("ping")
    assert not socket_path().exists(), "no daemon was started"


def test_no_daemon_flag_disables_the_daemon() -> None:
    """--no-daemon wires through to the same refusal, for this process only."""
    client.disable_for_this_process("--no-daemon")
    with pytest.raises(DaemonUnavailable, match="--no-daemon"):
        client.call("ping")


def test_stale_socket_with_a_dead_pid_is_cleared(daemon_env: Path) -> None:
    """A socket and pidfile left by a dead daemon are removed, not treated as live."""
    from zemble.daemon.protocol import pid_path

    socket_path().touch()
    pid_path().write_text("9999999\n", encoding="utf-8")
    assert client.clear_stale() is True, "a dead daemon's files are cleared"
    assert not socket_path().exists() and not pid_path().exists(), "both files are gone"
    assert client.clear_stale() is False, "there is nothing left to clear"


def test_live_pidfile_is_left_alone() -> None:
    """A pidfile owned by a live process is never pulled out from under a starting daemon."""
    from zemble.daemon.protocol import pid_path

    socket_path().touch()
    pid_path().write_text(f"{os.getpid()}\n", encoding="utf-8")
    assert client.clear_stale() is False, "a live owner keeps its socket"
    assert socket_path().exists(), "the socket file survives"


@pytest.mark.anyio
async def test_watcher_rebuild_makes_a_new_file_searchable(tmp_project: Path) -> None:
    """A synthetic change set drives an incremental rebuild whose result is served immediately."""
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, index = await daemon.index_for({"path": str(tmp_project)})
    before = {result.chunk.file_path for result in index.search("brand_new_helper")}
    assert "extra.py" not in before, "the file does not exist yet"

    (tmp_project / "extra.py").write_text("def brand_new_helper():\n    return 7\n", encoding="utf-8")
    result = await daemon._on_change(cache_key, {tmp_project / "extra.py"})
    await daemon._watch_tasks[cache_key]

    swapped = (await daemon.cache.get(str(tmp_project))).search("brand_new_helper")
    assert swapped, "the rebuilt index is the one being served"
    assert swapped[0].chunk.file_path == "extra.py", "the new file is the best match"
    assert daemon.last_rebuild[cache_key]["added"] == 1, "the rebuild reports what moved"
    assert result is None, "the change handler returns nothing; it swaps in place"


@pytest.mark.anyio
async def test_a_change_set_that_moves_nothing_writes_no_generation(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Watcher noise keeps the served index as it is; only a real move writes a generation."""
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, served = await daemon.index_for({"path": str(tmp_project)})
    writes: list[int] = []
    build = server.ZembleIndex.build
    monkeypatch.setattr(
        server.ZembleIndex,
        "build",
        classmethod(lambda _cls, *args, **kwargs: writes.append(1) or build(*args, **kwargs)),
    )
    facts = tmp_project / "build" / "zemble" / "facts.jsonl"
    facts.parent.mkdir(parents=True)
    facts.write_text("{}\n", encoding="utf-8")
    auth = tmp_project / "auth.py"
    stamp = auth.stat().st_mtime_ns
    os.utime(auth, ns=(stamp, stamp))

    # 1. A facts file, a vanished file the index never held, and a file touched without moving
    #    its modification time: nothing to write, and the very same index keeps serving.
    noise = [facts, tmp_project / "gone.py", auth]
    result = await daemon.rebuild(cache_key, java_changed=False, changed_paths=noise)
    assert (result["added"], result["changed"], result["removed"]) == (0, 0, 0), "step 1: nothing moved"
    assert writes == [], "step 1: no generation was written"
    assert await daemon.cache.get(str(tmp_project)) is served, "step 1: the served index is kept"

    # 2. An edit is a real move and writes the next generation.
    auth.write_text(auth.read_text(encoding="utf-8") + "\ndef logout():\n    return None\n", encoding="utf-8")
    os.utime(auth, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))
    result = await daemon.rebuild(cache_key, java_changed=False, changed_paths=[auth])
    assert result["changed"] == 1 and writes == [1], "step 2: an edit writes one generation"

    # 3. Deleting a file the index holds is a move too.
    auth.unlink()
    result = await daemon.rebuild(cache_key, java_changed=False, changed_paths=[auth])
    assert result["removed"] == 1 and writes == [1, 1], "step 3: a deletion writes one generation"


@pytest.mark.anyio
async def test_a_refused_paid_rebuild_leaves_the_old_index_serving(
    tmp_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rebuild the budget refuses keeps the previous index alive, and says so in status."""
    from tests.embedding.test_pricing import PricedEmbedder
    from zemble.embedding.cache import CachingEmbedder

    daemon = server.Daemon(watch=False)
    daemon.cache._embedder = CachingEmbedder(PricedEmbedder(dimensions=8), "voyage:voyage-4-lite", tmp_path)
    daemon.cache._model_ready.set()

    # 1. The initial build is affordable and serves the tree.
    cache_key, index = await daemon.index_for({"path": str(tmp_project)})
    assert index.search("authenticate"), "step 1: the root is being served"

    # 2. A change arrives with no budget left: the rebuild is refused before anything is embedded.
    (tmp_project / "extra.py").write_text("def brand_new_helper():\n    return 7\n", encoding="utf-8")
    monkeypatch.setenv("ZEMBLE_EMBED_BUDGET_TOKENS", "1")
    outcome = await daemon.rebuild(cache_key)
    assert "refused" in outcome, f"step 2: the rebuild must report a refusal, got {outcome}"
    assert "--yes" in outcome["refused"], "step 2: the refusal names a way out"

    # 3. The index from before the refusal is still the one answering queries.
    served = await daemon.cache.get(str(tmp_project))
    assert served.search("authenticate"), "step 3: the previous index still answers"
    assert "extra.py" not in {result.chunk.file_path for result in served.search("brand_new_helper")}, (
        "step 3: and it is the PREVIOUS index, not a half-built swap"
    )

    # 4. Status carries the refusal for that root.
    status = await server._cmd_status(daemon, {})
    entry = next(item for item in status["indexes"] if item["root"] == cache_key[0])
    assert entry["last_error"]["refused"] == outcome["refused"], "step 4: status shows the refused rebuild"

    # 5. With budget again, the same rebuild succeeds and the refusal is cleared.
    monkeypatch.delenv("ZEMBLE_EMBED_BUDGET_TOKENS")
    result = await daemon.rebuild(cache_key)
    assert result["added"] == 1, f"step 5: the deferred change is picked up, got {result}"
    assert cache_key not in daemon.last_error, "step 5: a successful rebuild clears the refusal"
    swapped = (await daemon.cache.get(str(tmp_project))).search("brand_new_helper")
    assert swapped[0].chunk.file_path == "extra.py", "step 5: the new file is now the best match"


@pytest.mark.anyio
async def test_the_watcher_rebuild_passes_the_same_scope_guard_as_the_cli(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dump into a watched tree is refused by the work guard: one seam, both lanes.

    Before this, `require_affordable_scope` sat above `ZembleIndex.from_path` only, and the
    daemon's rebuild reached the index writer directly - so the CLI was refused while
    the daemon chunked and embedded the very same tree, unguarded, minutes later.
    """
    daemon = _daemon_with_fake_embedder(watch=False)

    # 1. The tree is resident and answering.
    cache_key, index = await daemon.index_for({"path": str(tmp_project)})
    assert index.search("authenticate"), "step 1: the root is being served"

    # 2. More source than the ceiling lands under the watched root: the rebuild refuses it.
    _vendored_source(tmp_project)
    monkeypatch.setenv(WORK_LIMIT_ENV, "1")
    outcome = await daemon.rebuild(cache_key)
    assert "refused" in outcome, f"step 2: the rebuild must report a refusal, got {outcome}"
    assert "may chunk" in outcome["refused"], "step 2: refused as work, in megabytes, not as a bill"
    assert outcome["knob"] == WORK_LIMIT_ENV, "step 2: the refusal names the ceiling that refused it"

    # 3. Nothing was swapped, so the index from before the dump still answers.
    served = await daemon.cache.get(str(tmp_project))
    assert served.search("authenticate"), "step 3: the previous index still answers"
    assert daemon.last_error[cache_key]["refused"] == outcome["refused"], "step 3: status carries the refusal"

    # 4. With room to work again, the same rebuild takes the whole dump in.
    monkeypatch.delenv(WORK_LIMIT_ENV)
    result = await daemon.rebuild(cache_key)
    assert result["added"] == 12, f"step 4: the deferred files are picked up, got {result}"
    assert cache_key not in daemon.last_error, "step 4: a successful rebuild clears the refusal"


@pytest.mark.anyio
async def test_a_named_change_set_is_judged_on_the_paths_it_names(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watcher lane measures the paths it was handed, not the whole drifted tree.

    `plan_changed_files` exists to avoid a walk, and the guard walked anyway: 0.26 s and 9,766
    stats per coalesced file event on javaweb. Worse, it measured every mtime-drifted file, so
    after a large checkout a one-file rebuild was refused for drift it would have REUSED - and
    since a refused rebuild swaps nothing, the manifest never moved and every later event
    refused again, wedging that root until the daemon was restarted.
    """
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, _index = await daemon.index_for({"path": str(tmp_project)})
    _vendored_source(tmp_project)
    await daemon.rebuild(cache_key)

    # 1. Every file's modification time moves, the way a branch checkout moves them, while the
    #    content stays put - so the whole tree is "changed" to a walk and reusable to a build.
    for path in sorted(tmp_project.rglob("*.py")):
        path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    touched = tmp_project / "auth.py"
    touched.write_text(touched.read_text(encoding="utf-8") + "\n\ndef logout(token):\n    return None\n")

    # 2. The walk sees the whole tree as work, which is what the guard used to measure here.
    monkeypatch.setenv(WORK_LIMIT_ENV, "1")
    drifted = estimate_tree(tmp_project.resolve(), (ContentType.CODE,), (), daemon.cache.loaded()[0][1]._manifest)
    assert drifted.bytes > 1_000_000, f"step 2: the fixture must drift past the ceiling, got {drifted.bytes}"

    # 3. A rebuild naming ONE file is judged on that file, and goes through without a walk.
    def _no_walking(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the named lane walked the tree, which is the walk it exists to avoid")

    monkeypatch.setattr("zemble.index.scope.estimate_tree", _no_walking)
    outcome = await daemon.rebuild(cache_key, changed_paths=[touched])
    assert "refused" not in outcome, f"step 3: one changed file is not runaway work, got {outcome}"
    assert outcome["changed"] == 1, f"step 3: and exactly that file was rebuilt, got {outcome}"

    # 4. The index really swapped, so the manifest advanced and the next event starts fresh.
    served = await daemon.cache.get(str(tmp_project))
    assert served.search("logout"), "step 4: the rebuilt index is the one being served"


@pytest.mark.anyio
async def test_rebuild_of_an_unloaded_root_is_a_no_op(tmp_project: Path) -> None:
    """Rebuilding a root that is not resident does nothing rather than building it."""
    daemon = _daemon_with_fake_embedder(watch=False)
    outcome = await daemon.rebuild(compute_cache_key(str(tmp_project)))
    assert outcome == {"skipped": "not loaded"}, "an unloaded root is skipped"


@pytest.mark.anyio
async def test_watchfiles_swaps_the_index_on_a_real_edit(tmp_project: Path) -> None:
    """A real filesystem edit under a watched root reaches the index without a client call."""
    daemon = _daemon_with_fake_embedder(watch=True)
    cache_key, _index = await daemon.index_for({"path": str(tmp_project)})
    assert cache_key in daemon.watchers, "a local root is watched once it is served"
    await asyncio.sleep(0.3)  # let the watcher reach its first poll

    (tmp_project / "watched.py").write_text("def watched_symbol():\n    return 1\n", encoding="utf-8")

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        index = await daemon.cache.get(str(tmp_project))
        if any(result.chunk.file_path == "watched.py" for result in index.search("watched_symbol")):
            break
        await asyncio.sleep(0.1)
    daemon.shutdown()
    matches = {result.chunk.file_path for result in index.search("watched_symbol")}
    assert "watched.py" in matches, "the edit was picked up and swapped in"


@pytest.mark.anyio
async def test_eviction_stops_the_watcher(tmp_project: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The least recently used root leaves memory and stops being watched.

    The second root is a sibling, not a sub-directory: a sub-directory would be served from
    the first root's index instead of becoming a second resident index.
    """
    other = tmp_path_factory.mktemp("other")
    (other / "thing.py").write_text("def thing():\n    return 1\n", encoding="utf-8")

    daemon = _daemon_with_fake_embedder(max_indexes=1, watch=True)
    first_key, _first = await daemon.index_for({"path": str(tmp_project)})
    assert first_key in daemon.watchers, "the first root is watched"

    second_key, _second = await daemon.index_for({"path": str(other)})
    assert second_key in daemon.watchers, "the second root is watched"
    assert first_key not in daemon.watchers, "the evicted root's watcher is stopped"
    assert first_key not in daemon.cache._tasks, "the evicted root left memory"
    daemon.shutdown()


@pytest.mark.anyio
async def test_explicit_evict_stops_the_watcher(tmp_project: Path) -> None:
    """`evict` drops one root and reports whether it was there."""
    daemon = _daemon_with_fake_embedder(watch=True)
    cache_key, _index = await daemon.index_for({"path": str(tmp_project)})
    response = await daemon.handle({"id": 1, "cmd": "evict", "args": {"path": str(tmp_project)}})
    assert response["result"]["evicted"] is True, "the loaded root was evicted"
    assert cache_key not in daemon.watchers, "its watcher stopped"

    again = await daemon.handle({"id": 2, "cmd": "evict", "args": {"path": str(tmp_project)}})
    assert again["result"]["evicted"] is False, "evicting twice is honest about it"


@pytest.mark.anyio
async def test_idle_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle daemon stops itself; a busy one does not."""
    monkeypatch.setattr(server, "_IDLE_CHECK_SECONDS", 0.01)
    daemon = server.Daemon(watch=False, idle_minutes=1)
    daemon.last_request_at = time.monotonic() - 120
    await asyncio.wait_for(asyncio.gather(daemon.idle_loop()), timeout=5)
    assert daemon.stop_event.is_set(), "the idle daemon asked to stop"

    never = server.Daemon(watch=False, idle_minutes=0)
    never.last_request_at = time.monotonic() - 10_000
    await asyncio.wait_for(never.idle_loop(), timeout=5)
    assert not never.stop_event.is_set(), "idle_minutes=0 never exits"


def test_ignore_rules_agree_with_the_file_walker(tmp_path: Path) -> None:
    """The watcher's filter answers exactly what the indexer's walk includes."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "kept.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "skipped.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "src" / "notes.txt").write_text("not code\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.py").write_text("x = 3\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("skipped.py\n", encoding="utf-8")

    extensions = get_extensions([ContentType.CODE])
    rules = IgnoreRules(tmp_path, extensions)
    walked = set(walk_files(tmp_path, extensions))
    candidates = [path for path in tmp_path.rglob("*") if path.is_file()]

    for candidate in candidates:
        assert rules.matches(candidate) == (candidate in walked), f"{candidate} must be judged like the walker"
    assert rules.matches(tmp_path / "src" / "kept.py"), "a plain source file is watched"
    assert not rules.matches(Path("/elsewhere/other.py")), "a path outside the root is never watched"


def test_ignore_rules_honour_a_nested_gitignore(tmp_path: Path) -> None:
    """A .gitignore deeper in the tree applies to its own subtree, as it does during a walk."""
    nested = tmp_path / "pkg" / "inner"
    nested.mkdir(parents=True)
    (nested / "hidden.py").write_text("x = 1\n", encoding="utf-8")
    (nested / "shown.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "pkg" / ".gitignore").write_text("inner/hidden.py\n", encoding="utf-8")

    rules = IgnoreRules(tmp_path, get_extensions([ContentType.CODE]))
    assert not rules.matches(nested / "hidden.py"), "the nested rule is applied"
    assert rules.matches(nested / "shown.py"), "its sibling is still watched"


async def _watch_until_ready(root: Path, while_waiting: Any = None) -> tuple[float, float]:
    """Start a watcher on *root* and return (seconds until ready, longest event-loop stall meanwhile)."""
    ready = asyncio.Event()

    async def ignore(_paths: set[Path]) -> None:
        return None

    watcher = RootWatcher(WatchSpec(root, (".py",), facts=True), ignore, on_ready=ready.set)
    started = last = time.monotonic()
    stall = 0.0
    watcher.start()
    try:
        while not ready.is_set():
            assert time.monotonic() - started < 20, "the watcher never reported ready"
            if while_waiting is not None:
                while_waiting()
            await asyncio.sleep(0.02)
            now = time.monotonic()
            stall, last = max(stall, now - last), now
    finally:
        watcher.stop()
    return time.monotonic() - started, stall


@pytest.mark.anyio
async def test_starting_a_watcher_on_a_big_tree_never_stalls_the_event_loop(tmp_path: Path) -> None:
    """Watchfiles holds the GIL while it registers a tree: 5.5 s for the zenit workspace, all of it a frozen daemon."""
    for top in range(100):
        for leaf in range(200):
            (tmp_path / f"d{top}" / f"e{leaf}").mkdir(parents=True)
    _seconds, stall = await _watch_until_ready(tmp_path)
    assert stall < 0.25, f"the event loop stalled {stall:.2f} s while 20,000 directories were registered"


@pytest.mark.anyio
async def test_a_watcher_reports_ready_while_ignored_files_churn(tmp_path: Path) -> None:
    """Readiness cannot wait for quiet: build output may never stop changing."""
    (tmp_path / "build").mkdir()
    churn = tmp_path / "build" / "output.log"
    seconds, _stall = await _watch_until_ready(tmp_path, while_waiting=lambda: churn.write_text(str(time.time())))
    assert seconds < 10, f"ready took {seconds:.1f} s under churn"


def test_autostart_spawns_a_daemon_and_stop_removes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command that needs a daemon starts one; nothing else ever does."""
    monkeypatch.setenv("ZEMBLE_DAEMON_IDLE_MINUTES", "1")
    assert not client.is_running(), "no daemon before the first call"
    try:
        assert client.call("ping", timeout=30)["pong"] is True, "the auto-started daemon answers"
        assert client.is_running(), "it stayed up for the next caller"
    finally:
        with contextlib.suppress(DaemonError):
            client.call("shutdown", auto_start=False, timeout=10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and socket_path().exists():
        time.sleep(0.05)
    assert not socket_path().exists(), "the daemon cleaned up after itself"


_HOLD_LOCK = (
    "import fcntl, sys, time\n"
    "handle = open(sys.argv[1], 'w')\n"
    "fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
    "print('held', flush=True)\n"
    "time.sleep(float(sys.argv[2]))\n"
)


def _stopping_daemon(seconds: float) -> subprocess.Popen:
    """A process holding the daemon lock without listening for *seconds*, as a daemon draining its reads does."""
    runtime_directory(create=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(lock_path()), str(seconds)], stdout=subprocess.PIPE, text=True
    )
    assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
    pid_path().write_text(f"{holder.pid}\n", encoding="utf-8")
    return holder


def test_restart_waits_for_a_stopping_daemon_to_release_its_lock(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A daemon whose socket closed but whose drain still runs holds the lock; restart waits, then a daemon runs."""
    from zemble.daemon.cli import run_daemon

    monkeypatch.setenv("ZEMBLE_DAEMON_IDLE_MINUTES", "1")
    holder = _stopping_daemon(1.5)
    try:
        assert run_daemon(argparse.Namespace(daemon_command="restart")) == 0, capsys.readouterr().err
        assert holder.poll() is not None, "the old daemon was gone before the new one started"
        assert client.is_running() and read_pid() != holder.pid, "a new daemon runs"
    finally:
        with contextlib.suppress(DaemonError):
            client.call("shutdown", auto_start=False, timeout=10)
        client.wait_released(30)
        holder.kill()
        holder.wait()


def test_restart_names_the_daemon_that_never_releases_its_lock(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stopping daemon that outlives the bound is named, and no daemon is started to fail behind it."""
    from zemble.daemon.cli import run_daemon

    monkeypatch.setattr(client, "STOP_RELEASE_SECONDS", 0.5)
    holder = _stopping_daemon(30)
    try:
        assert run_daemon(argparse.Namespace(daemon_command="restart")) == 1
        error = capsys.readouterr().err
        assert f"pid {holder.pid} still holds" in error and "still stopping" in error, error
        assert holder.poll() is None and not client.is_running(), "nothing was started behind it"
    finally:
        holder.kill()
        holder.wait()


def _commits(repo: Path, count: int) -> list[str]:
    """Make a repository of *count* commits and return their short revisions, oldest first."""
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    revisions = []
    for number in range(count):
        (repo / "file.txt").write_text(str(number), encoding="utf-8")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", f"commit {number}")
        revisions.append(git(repo, "rev-parse", "--short", "HEAD").strip())
    return revisions


def test_a_daemon_is_older_only_when_it_runs_an_ancestor_of_this_clients_own_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an ancestor revision of the same source root is older; a newer, foreign or unknown one never is."""
    runtime = sys.modules["zemble.runtime.identity"]

    repo = tmp_path / "zemble"
    old, new = _commits(repo, 2)
    source = repo / "src"
    source.mkdir()

    def client_at(revision: str) -> None:
        monkeypatch.setattr(
            runtime,
            "_IDENTITY",
            runtime.RuntimeIdentity("0", str(source), True, revision, "2026-11-21T00:00:00+00:00", 1, 0.0),
        )

    def status(revision: str, root: Path = source) -> dict:
        return {"pid": 7, "runtime": {"source_revision": revision, "source_root": str(root)}}

    client_at(new)
    assert "older than this client's" in (client.older_daemon(status(old)) or ""), "an ancestor of mine is older"
    assert client.older_daemon(status(new)) is None, "the same revision is not"
    assert client.older_daemon(status(old, tmp_path / "elsewhere")) is None, "another install's daemon is not"
    assert client.older_daemon(status("0000000")) is None, "an unknown revision is not"
    client_at(old)
    assert client.older_daemon(status(new)) is None, "a newer daemon is never replaced by an older client"


def test_a_client_replaces_an_older_daemon_only_when_nothing_is_being_built(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An older daemon building something is left (and named); once idle, it is stopped by pid and replaced."""
    jobs: list[dict] = [{"root": "/ws", "state": "building"}]
    status = {"pid": 7, "building": [], "indexes": [], "graph_construction": {"jobs": jobs}, "runtime": {}}
    asked: list[str] = []

    def fake_call(cmd: str, args: dict | None = None, **_kwargs: object) -> dict:
        asked.append(cmd)
        return {"source_revision": "0000000"} if cmd == "ping" else status

    stopped: list[int | None] = []
    spawned: list[bool] = []
    monkeypatch.setattr(client, "call", fake_call)
    monkeypatch.setattr(client, "older_daemon", lambda _status: "zemble daemon pid 7 runs an older revision")
    monkeypatch.setattr(client, "stop", lambda pid=None: stopped.append(pid))
    monkeypatch.setattr(client, "spawn", lambda *args, **kwargs: spawned.append(True))
    monkeypatch.setattr(client, "_daemon_revision", "0000000")
    monkeypatch.setattr(client, "_replace_checked_at", None)
    caplog.set_level(logging.WARNING)

    # 1. A graph job in flight: the daemon keeps serving, and the warning names what it builds.
    client._replace_older_daemon()
    assert not stopped and "graph job of /ws" in caplog.text, "1: a building daemon is not replaced"

    # 2. Within the check interval it is not asked again.
    asked.clear()
    client._replace_older_daemon()
    assert asked == [], "2: one check per interval"

    # 3. Idle, past the interval: it is stopped by the pid that was judged, and a daemon of this code started.
    jobs[0]["state"] = "ready"
    monkeypatch.setattr(client, "_replace_checked_at", time.monotonic() - client.REPLACE_CHECK_SECONDS - 1)
    client._replace_older_daemon()
    assert stopped == [7] and spawned == [True], "3: replaced"

    # 4. A job state this client does not know counts as in flight.
    assert client.in_flight({"graph_construction": {"jobs": [{"root": "/x", "state": "melting"}]}}), "4: fail closed"


@pytest.mark.anyio
async def test_a_shutdown_naming_another_pid_stops_nothing() -> None:
    """A replacing client names the daemon it judged; a newer daemon that took its place keeps running."""
    daemon = server.Daemon(watch=False)
    answer = await server._cmd_shutdown(daemon, {"pid": os.getpid() + 1})
    assert answer == {"stopping": False, "pid": os.getpid()} and not daemon.stop_event.is_set()


def test_evidence_commands_answer_over_a_real_socket(graph_fixture_root: Path, no_embedder_load: None) -> None:
    """explain, outline and signatures all answer from the daemon's own index and graph."""
    from zemble.graph import cli as graph_cli

    graph_cli._refreshed.clear()
    root = str(graph_fixture_root)
    with running_server(watch=False, idle_minutes=0):
        # 1. explain answers with a budgeted bundle, in both of its renderings.
        explained = client.call(
            "explain", {"path": root, "query": "how is an area computed", "budget": 900, "top_k": 5}, timeout=120
        )
        assert explained["markdown"].startswith("# Evidence for: how is an area computed"), "1: markdown comes back"
        bundle = explained["bundle"]
        assert bundle["items"], "1: the bundle carries evidence"
        assert bundle["total_tokens"] <= bundle["budget_tokens"], "1: the budget was respected"

        # 2. the same root is now resident once, not once per surface.
        status = client.call("status", timeout=30)
        assert [index["root"] for index in status["indexes"]] == [root], "2: one warm index for the workspace"

        # 3. outline answers off the graph the daemon built.
        outlined = client.call("outline", {"path": root, "target": "Registry"}, timeout=60)
        assert "class Registry<T extends Shape>" in outlined["text"], "3: the declaration is rendered"
        assert outlined["outline"]["package"] == "com.example.core", "3: and carried as data"

        # 4. a narrowed outline drops the members that do not match.
        narrowed = client.call(
            "outline",
            {"path": root, "target": "src/main/java/com/example/core/Circle.java", "members": "scale"},
            timeout=60,
        )
        assert "scale(double factor)" in narrowed["text"] and "label()" not in narrowed["text"], "4: only matches"

        # 5. an ambiguous target is an error payload, not a failed command.
        ambiguous = client.call("outline", {"path": root, "target": "Circle"}, timeout=60)
        assert "ambiguous" in ambiguous["error"], "5: ambiguity is reported as data"
        assert len(ambiguous["candidates"]) == 2, "5: with every candidate named and located"
        assert all(candidate["file_path"] for candidate in ambiguous["candidates"]), "5: candidates carry their file"

        # 6. signatures answers with the exact call sites.
        signed = client.call("signatures", {"path": root, "symbol": "Helpers.twice"}, timeout=60)
        assert signed["signatures"]["signature"] == "double twice(double value)", "6: the signature is reported"
        assert signed["signatures"]["callers"], "6: its callers come with it"

        # 7. an unknown symbol is refused with the graph's coverage note.
        unknown = client.call("signatures", {"path": root, "symbol": "NotHere"}, timeout=60)
        assert "No symbol named" in unknown["error"] and not unknown["candidates"], "7: nothing to disambiguate"


def test_home_answers_over_a_real_socket(graph_fixture_root: Path, tmp_path: Path, no_embedder_load: None) -> None:
    """`home` answers from the daemon's warm index, its graph and the workspace's own config."""
    import shutil

    from zemble.graph import cli as graph_cli

    graph_cli._refreshed.clear()
    root_path = tmp_path / "workspace"
    shutil.copytree(graph_fixture_root, root_path)
    (root_path / ".zemble").mkdir()
    (root_path / ".zemble" / "home.toml").write_text(
        textwrap.dedent(
            """
            order = ["core", "util", "app"]

            [modules]
            core = "src/main/java/com/example/core/**"
            util = "src/main/java/com/example/util/**"
            app = "src/main/java/com/example/app/**"

            [[rules]]
            text = "Nothing lands without a wired consumer and a test"
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    root = str(root_path)
    with running_server(watch=False, idle_minutes=0):
        # 1. The answer comes back in both renderings.
        answer = client.call("home", {"path": root, "description": "compute the area of a shape"}, timeout=180)
        assert answer["markdown"].startswith("# Home for: compute the area of a shape"), "1: markdown comes back"
        assert answer["home"]["verdict"], "1: and the verdict as data"

        # 2. The declared globs, not the path segments, name the modules.
        modules = {candidate["module"] for candidate in answer["home"]["candidates"]}
        assert modules and modules <= {"core", "util", "app"}, f"2: declared modules only, got {modules}"

        # 3. The workspace's own rule rides along.
        assert "Nothing lands without a wired consumer and a test" in answer["home"]["checklist"]["rules"], "3: rules"

        # 4. The root is resident once, shared with every other surface.
        status = client.call("status", timeout=30)
        assert [index["root"] for index in status["indexes"]] == [root], "4: one warm index for the workspace"


def test_health_answers_over_a_real_socket(tmp_path: Path, no_embedder_load: None) -> None:
    """`health` answers from the daemon's own graph, in both renderings, with no index loaded."""
    import shutil

    from zemble.graph import cli as graph_cli
    from zemble.health.score import SCORE_DISCLAIMER

    graph_cli._refreshed.clear()
    root = str(shutil.copytree(Path(__file__).parent / "fixtures" / "health", tmp_path / "workspace"))
    with running_server(watch=False, idle_minutes=0):
        # 1. Both renderings come back, the score line carrying its disclaimer.
        answer = client.call("health", {"path": root, "limit": 5}, timeout=180)
        assert SCORE_DISCLAIMER in answer["markdown"], "1: the markdown with its score line"
        assert answer["health"]["total"] > 5 and len(answer["health"]["findings"]) == 5, "1: capped, total kept"

        # 2. The workspace's own home.toml judges the crossing.
        only = client.call("health", {"path": root, "signals": ["forbidden_crossing"]}, timeout=60)
        crossings = [finding["key"] for finding in only["health"]["findings"]]
        assert crossings == ["forbidden_crossing:java:src/main/java/com/example/core/Leaker.java->app"], "2"

        # 3. The duplication tier answers over the socket too, reading the unit index, not a search index.
        copied = client.call("health", {"path": root, "copying": True, "signals": ["cloned_body"]}, timeout=120)
        assert copied["health"]["counts"] == {"cloned_body": 2}, f"3: {copied['health']['counts']}"

        # 4. The history axis runs git in the daemon, its window and switch riding along.
        off = client.call("health", {"path": root, "history": False, "signals": ["hotspot"]}, timeout=60)
        assert off["health"]["signals"] == [] and "history not measured: turned off" in off["health"]["notes"], "4"
        git(Path(root), "init", "-q")
        git(Path(root), "add", "-A")
        git(Path(root), "commit", "-q", "-m", "base")
        read = client.call("health", {"path": root, "history_window": 30, "signals": ["hotspot"]}, timeout=60)
        history = next(axis for axis in read["health"]["axes"] if axis["axis"] == "history")
        assert [item["signal"] for item in history["signals"]] == ["hotspot"], f"4: measured, got {history}"
        scored = history["signals"][0]
        assert scored["measured"] >= 1 and scored["past"] == 0, "4: every file changed once, none ranks"
        assert not [note for note in read["health"]["notes"] if note.startswith("history")], "4: git was read"

        # 5. No index was loaded for it: health reads the graph and the unit index alone.
        status = client.call("status", timeout=30)
        assert status["indexes"] == [], f"5: no index, got {status['indexes']}"


def test_cli_search_answers_an_outage_in_this_process(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zemble never fails a query: a daemon that will not come up is noted, and this process answers."""
    from zemble import cli

    def _unavailable(*args: Any, **kwargs: Any) -> Any:
        raise DaemonUnavailable("not running (ENOENT)")

    monkeypatch.setattr(client, "call", _unavailable)
    fake_index = MagicMock()
    fake_index.filtered.return_value = fake_index
    fake_index.search.return_value = []
    monkeypatch.setattr(cli, "_load_index", lambda *args, **kwargs: fake_index)
    monkeypatch.setattr(cli, "_filtered", lambda index, *args: index)

    cli._run_search(str(tmp_project), "anything", 5, [ContentType.CODE], None)
    captured = capsys.readouterr()
    assert "daemon unavailable: not running (ENOENT); answering in this process." in captured.err
    assert '"error": "No results found."' in captured.out, "this process answered"
    fake_index.search.assert_called_once()


def test_cli_search_uses_the_daemon_when_it_answers(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A daemon answer is printed verbatim and no index is built in this process."""
    from zemble import cli

    monkeypatch.setattr(client, "call", lambda cmd, args, **kwargs: {"query": "q", "results": [{"file_path": "a.py"}]})
    monkeypatch.setattr(cli, "_load_index", lambda *args, **kwargs: pytest.fail("must not build in-process"))

    cli._run_search(str(tmp_project), "q", 5, [ContentType.CODE], None)
    assert '"file_path": "a.py"' in capsys.readouterr().out, "the daemon's payload was printed"


def test_cli_embedder_override_requires_explicit_no_daemon(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An override is not implicit permission to allocate a local index."""
    from zemble import cli

    monkeypatch.setattr(client, "call", lambda *args, **kwargs: pytest.fail("must not ask the daemon"))
    fake_index = MagicMock()
    fake_index.filtered.return_value = fake_index
    fake_index.search.return_value = []
    monkeypatch.setattr(cli, "_load_index", lambda path, *args, **kwargs: fake_index)

    with pytest.raises(SystemExit):
        cli._run_search(str(tmp_project), "q", 5, [ContentType.CODE], None, embedder="model2vec:other")
    assert "requires explicit --no-daemon" in capsys.readouterr().err
    cli._run_search(str(tmp_project), "q", 5, [ContentType.CODE], None, embedder="model2vec:other", no_daemon=True)


def test_cli_no_daemon_flag_is_silent(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--no-daemon answers in-process without reporting a daemon failure."""
    from zemble import cli

    monkeypatch.setattr(client, "call", lambda *args, **kwargs: pytest.fail("must not ask the daemon"))
    fake_index = MagicMock()
    fake_index.filtered.return_value = fake_index
    fake_index.search.return_value = []
    monkeypatch.setattr(cli, "_load_index", lambda path, *args, **kwargs: fake_index)

    cli._run_search(str(tmp_project), "q", 5, [ContentType.CODE], None, no_daemon=True)
    assert "daemon unavailable" not in capsys.readouterr().err, "an opt-out is not a failure"


def test_status_and_ping_carry_the_runtime_identity(no_embedder_load: None) -> None:
    """A running daemon says which code snapshot it runs, on ping, on status, and on every response."""
    from zemble.daemon.protocol import REVISION_FIELD, VERSION_FIELD
    from zemble.runtime import identity

    with running_server(watch=False, idle_minutes=0):
        # 1. ping names the version and revision without any git work per request.
        pong = client.call("ping", auto_start=False, timeout=10)
        assert pong["zemble_version"] == identity().zemble_version, "ping names the version it runs"
        assert pong["source_revision"] == identity().source_revision, "and the revision"

        # 2. status carries the full identity plus the staleness verdict.
        status = client.call("status", auto_start=False, timeout=10)
        runtime = status["runtime"]
        assert runtime["pid"] == identity().pid, "the in-thread daemon is this process"
        assert runtime["source_root"] == identity().source_root
        assert runtime["stale"] is False, "a daemon on the current checkout is not stale"
        assert "note" in runtime, "the human note travels with the flag"

        # 3. the response envelope names the answering code, which is what the client compares.
        raw = _raw_response({"id": 99, "cmd": "ping", "args": {}})
        assert raw[VERSION_FIELD] == identity().zemble_version
        assert raw[REVISION_FIELD] == identity().source_revision


def _raw_response(request: dict[str, Any]) -> dict[str, Any]:
    """Send one request over the socket and return the undecorated response line."""
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.connect(str(socket_path()))
    with connection, connection.makefile("rwb") as stream:
        stream.write(encode(request))
        stream.flush()
        return decode(stream.readline())


def test_client_warns_once_about_a_daemon_on_another_revision(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A revision mismatch is a warning, once per process, never a refusal."""
    from zemble.daemon.protocol import REVISION_FIELD

    monkeypatch.setattr(client, "_daemon_revision", None)
    response = {"ok": True, "result": None, REVISION_FIELD: "0000000"}
    with caplog.at_level("WARNING"):
        client._observe_revision(response)
        client._observe_revision(response)
    assert sum("runs revision 0000000" in record.getMessage() for record in caplog.records) == 1, (
        "exactly one warning per process"
    )

    monkeypatch.setattr(client, "_daemon_revision", None)
    caplog.clear()
    with caplog.at_level("WARNING"):
        client._observe_revision({"ok": True, REVISION_FIELD: identity_revision()})
    assert caplog.records == [], "a matching revision says nothing"


def identity_revision() -> str | None:
    """Return this process's source revision, as the client compares it."""
    from zemble.runtime import identity

    return identity().source_revision


def test_daemon_status_command_reports_no_daemon(capsys: pytest.CaptureFixture[str]) -> None:
    """`zemble daemon status` without a daemon exits non-zero and says why."""
    from zemble.daemon.cli import main

    assert main(["status"]) == 1, "no daemon is a failure exit"
    assert "not available" in capsys.readouterr().out, "and it says so"


def test_project_with_a_gitignore(tmp_path: Path) -> None:
    """A root-level ignore file keeps its matches out of both the walk and the watch."""
    (tmp_path / "keep.py").write_text(
        textwrap.dedent("""\
        def keep():
            return 1
        """),
        encoding="utf-8",
    )
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "generated.py").write_text("x = 1\n", encoding="utf-8")

    rules = IgnoreRules(tmp_path, get_extensions([ContentType.CODE]))
    assert rules.matches(tmp_path / "keep.py"), "source is watched"
    assert not rules.matches(tmp_path / "build" / "generated.py"), "a default-ignored dir is not"


@pytest.mark.anyio
async def test_a_rebuild_never_blocks_the_root_it_rebuilds(tmp_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One watched edit: the old index answers throughout, the new one answers after the swap.

    The rebuild is held open in its worker thread so the interleaving is a fact of the test
    rather than a race: whatever a query does while it runs, it must not wait for it.
    """
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, index = await daemon.index_for({"path": str(tmp_project)})
    graph_calls: list[Any] = []
    monkeypatch.setattr("zemble.graph.store.graph_present", lambda root: True)

    async def refresh(root, deadline, **kwargs):
        graph_calls.append((root, kwargs))

    monkeypatch.setattr(daemon.graphs, "ensure", refresh)

    entered = threading.Event()
    release = threading.Event()
    real_rebuild = server.rebuild_index

    def _held(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(20), "the test must release the rebuild"
        return real_rebuild(*args, **kwargs)

    monkeypatch.setattr(server, "rebuild_index", _held)

    # 1. A change set arrives for a new file; the rebuild starts and is held mid-flight.
    (tmp_project / "extra.java").write_text("class Extra { int brandNewHelper() { return 7; } }\n", encoding="utf-8")
    (tmp_project / "extra.py").write_text("def brand_new_helper():\n    return 7\n", encoding="utf-8")
    changing = asyncio.create_task(daemon._on_change(cache_key, {tmp_project / "extra.py", tmp_project / "extra.java"}))
    await asyncio.to_thread(entered.wait, 20)
    assert cache_key in daemon.rebuilding, "1: the rebuild is in flight"

    # 2. A query lands during the rebuild: it is answered, promptly, by the index from before.
    started = time.monotonic()
    response = await asyncio.wait_for(
        daemon.handle({"id": 1, "cmd": "search", "args": {"path": str(tmp_project), "query": "brand_new_helper"}}),
        timeout=5,
    )
    served_ms = (time.monotonic() - started) * 1000
    assert response["ok"], f"2: the query was answered while rebuilding: {response.get('error')}"
    assert "extra.py" not in str(response["result"]), "2: and answered from the index that was already there"
    assert served_ms < 5_000, "2: without waiting for the rebuild"

    # 3. Once the rebuild finishes, the swapped-in index carries the edit.
    release.set()
    await asyncio.wait_for(changing, timeout=30)
    await asyncio.wait_for(daemon._watch_tasks[cache_key], timeout=30)
    swapped = (await daemon.cache.get(str(tmp_project))).search("brand_new_helper")
    assert swapped and swapped[0].chunk.file_path == "extra.py", "3: the new file is the best match"
    assert daemon.last_rebuild[cache_key]["added"] == 2, "3: the rebuild reports both new files"

    # 4. The graph was refreshed for the .java file, and told exactly which paths moved.
    assert graph_calls, "4: a .java change refreshes the graph"
    _root, kwargs = graph_calls[0]
    assert {path.name for path in kwargs["changed_paths"]} == {"extra.java", "extra.py"}, "4: the change set rode along"
    daemon.shutdown()


@pytest.mark.anyio
async def test_a_watched_edit_is_searchable_after_quiet(tmp_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The change callback stays prompt and publishes the edit after the quiet window."""
    monkeypatch.setattr("zemble.graph.store.graph_present", lambda root: False)
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, _index = await daemon.index_for({"path": str(tmp_project)})

    (tmp_project / "extra.py").write_text("def brand_new_helper():\n    return 7\n", encoding="utf-8")
    started = time.monotonic()
    await daemon._on_change(cache_key, {tmp_project / "extra.py"})
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, "the event consumer must keep collecting edits during a rebuild"
    await daemon._watch_tasks[cache_key]

    results = (await daemon.cache.get(str(tmp_project))).search("brand_new_helper")
    assert results and results[0].chunk.file_path == "extra.py", "the edit is searchable"
    assert time.monotonic() - started >= server._QUIET_SECONDS
    daemon.shutdown()


@pytest.mark.anyio
async def test_refresh_answers_only_once_a_cold_root_is_current(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`zemble index` asks `refresh`: unlike a query, it must not answer from the stored generation."""
    monkeypatch.setattr("zemble.graph.store.graph_present", lambda root: False)
    earlier = _daemon_with_fake_embedder(watch=True)
    await earlier.index_for({"path": str(tmp_project)})
    earlier.shutdown()
    (tmp_project / "offline.py").write_text("def edited_while_offline():\n    return 3\n", encoding="utf-8")

    daemon = _daemon_with_fake_embedder(watch=True)
    result = await server._cmd_refresh(daemon, {"path": str(tmp_project)})
    resident = await daemon.cache.get(str(tmp_project))
    daemon.shutdown()
    assert any(hit.chunk.file_path == "offline.py" for hit in resident.search("edited_while_offline")), (
        "the index refresh reported is already the caught-up one"
    )
    assert result["root"] == str(tmp_project) and result["indexed_files"] > 0, "it reports what the index holds"
    assert "skipped" not in (result["rebuild"] or {}), "the reported pass really ran"


@pytest.mark.anyio
async def test_a_full_rescan_asked_of_a_running_pass_runs_after_it(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Joining a pass that rebuilds a few paths used to drop the full rescan the joiner asked for."""
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, _index = await daemon.index_for({"path": str(tmp_project)})
    passes: list[Any] = []
    release = asyncio.Event()

    async def rebuild_once(key: Any, *, java_changed: bool, changed_paths: Any) -> dict[str, Any]:
        passes.append(changed_paths)
        if len(passes) == 1:
            await release.wait()
        return {"added": 0, "changed": 0, "removed": 0, "ms": 0, "chunks": 1}

    monkeypatch.setattr(daemon, "_rebuild_once", rebuild_once)
    named = [tmp_project / "auth.py"]
    first = asyncio.create_task(daemon.rebuild(cache_key, java_changed=False, changed_paths=named))
    while not passes:
        await asyncio.sleep(0)
    joined = asyncio.create_task(daemon.rebuild(cache_key, java_changed=False, changed_paths=None))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, joined)
    assert passes == [named, None], "the full rescan ran as a follow-up pass"


@pytest.mark.anyio
async def test_a_graph_changing_index_pass_announces_its_graph_refresh_before_it_runs(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lanes wait for a base's graph refresh from the moment its index pass starts, not only once it is queued."""
    daemon = _daemon_with_fake_embedder(watch=False)
    cache_key, _index = await daemon.index_for({"path": str(tmp_project)})
    root = str(Path(cache_key[0]).resolve())
    seen: list[bool] = []

    async def rebuild_once(key: Any, *, java_changed: bool, changed_paths: Any) -> dict[str, Any]:
        seen.append(root in daemon.graphs.announced)
        return {"added": 0, "changed": 0, "removed": 0, "ms": 0, "chunks": 1}

    async def refresh_graph(path: str, changed_paths: Any = None) -> int:
        seen.append(root in daemon.graphs.announced)
        return 0

    monkeypatch.setattr(daemon, "_rebuild_once", rebuild_once)
    monkeypatch.setattr(daemon, "_refresh_graph", refresh_graph)
    await daemon.rebuild(cache_key, java_changed=False, changed_paths=None)
    await daemon.rebuild(cache_key, java_changed=True, changed_paths=None)
    assert seen == [False, True, True], "announced through the index pass and the graph refresh, only when java changed"
    assert root not in daemon.graphs.announced, "settled once the refresh landed"


@pytest.mark.anyio
async def test_a_cold_watched_root_answers_from_its_stored_index_then_catches_up(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reported timeout: a cold request waited for a catch-up of every file changed while no daemon ran."""
    monkeypatch.setattr("zemble.graph.store.graph_present", lambda root: False)
    earlier = _daemon_with_fake_embedder(watch=True)
    await earlier.index_for({"path": str(tmp_project)})
    earlier.shutdown()
    (tmp_project / "offline.py").write_text("def edited_while_offline():\n    return 3\n", encoding="utf-8")

    built: list[str] = []
    original = IndexCache._build_index

    def recording(self: IndexCache, source: str, *args: Any) -> Any:
        built.append(source)
        return original(self, source, *args)

    monkeypatch.setattr(IndexCache, "_build_index", recording)
    daemon = _daemon_with_fake_embedder(watch=True)
    cache_key, index = await daemon.index_for({"path": str(tmp_project)})
    assert not built, "the stored index answered; nothing was built before the answer"
    assert not any(hit.chunk.file_path == "offline.py" for hit in index.search("edited_while_offline")), (
        "the answer came from the stored generation"
    )

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        resident = await daemon.cache.get(str(tmp_project))
        if any(hit.chunk.file_path == "offline.py" for hit in resident.search("edited_while_offline")):
            break
        await asyncio.sleep(0.1)
    daemon.shutdown()
    assert any(hit.chunk.file_path == "offline.py" for hit in resident.search("edited_while_offline")), (
        "the background catch-up found the offline edit and swapped it in"
    )
    assert not built, "the catch-up was a rebuild beside the stored generation, not a cold build"


@pytest.mark.anyio
async def test_a_sub_path_is_served_from_the_loaded_workspace_index(tmp_path: Path) -> None:
    """A request for a sub-directory of a loaded root is answered from that root, with no build.

    This is the incident: an agent searching a sub-repo of an indexed workspace used to
    trigger a second index over the same files, which a paid embedder then refused.
    """
    workspace = tmp_path / "work"
    for repo in ("alpha", "beta"):
        (workspace / repo).mkdir(parents=True)
        (workspace / repo / "session.py").write_text(
            f"def {repo}_session_token(user):\n    return user\n", encoding="utf-8"
        )
    daemon = _daemon_with_fake_embedder(watch=False)

    # 1. The workspace is loaded once.
    workspace_key, workspace_index = await daemon.index_for({"path": str(workspace)})
    assert workspace_key == compute_cache_key(str(workspace)), "the workspace is its own root"
    built = list(daemon.cache.loaded())

    # 2. A sub-repo request is answered by the workspace's key and a view of its index.
    sub_key, sub_index = await daemon.index_for({"path": str(workspace / "alpha")})
    assert sub_key == workspace_key, "the sub-path is served from the workspace index"
    assert sub_index is not workspace_index, "but through a restricted view"
    assert len(daemon.cache.loaded()) == len(built), "no second index was built"

    # 3. Its answers are the workspace index's, filtered to the sub-repo.
    payload = await server._cmd_search(daemon, {"path": str(workspace / "alpha"), "query": "session token", "top_k": 5})
    assert payload["results"], "the sub-path search answers"
    assert all(entry["file_path"] == "session.py" for entry in payload["results"]), "alpha, spelled relative to it"
    full = await server._cmd_search(daemon, {"path": str(workspace), "query": "session token", "top_k": 50})
    alpha_paths = {
        entry["file_path"].removeprefix("alpha/")
        for entry in full["results"]
        if entry["file_path"].startswith("alpha/")
    }
    assert {entry["file_path"] for entry in payload["results"]} <= alpha_paths, "only alpha is returned"

    # 3b. A location copied from the sub-path's own answers resolves for find_related, and the
    #     ancestor's spelling is reported as a path problem naming the sub-relative twin.
    first = payload["results"][0]
    related = await server._cmd_find_related(
        daemon, {"path": str(workspace / "alpha"), "file_path": first["file_path"], "line": first["end_line"]}
    )
    assert "error" not in related or "No related" in related["error"], "the copied location resolves"
    wrong = await server._cmd_find_related(
        daemon, {"path": str(workspace / "alpha"), "file_path": "alpha/" + first["file_path"], "line": 1}
    )
    assert wrong["unresolved_location"] and f"Did you mean '{first['file_path']}'?" in wrong["error"]

    # 4. Status still reports exactly one index, the workspace.
    status = await server._cmd_status(daemon, {})
    assert [entry["root"] for entry in status["indexes"]] == [str(workspace)], "one resident index"
    daemon.shutdown()


def _vendored_source(root: Path, files: int = 12) -> Path:
    """Fill `vendored/` with more source than a 1 MB work ceiling allows one build to chunk."""
    (root / "vendored").mkdir(exist_ok=True)
    for index in range(files):
        (root / "vendored" / f"copy_{index}.py").write_text("x = 1\n" * 16_000, encoding="utf-8")
    return root


def _fat_workspace(root: Path, files: int = 12) -> Path:
    """Write a workspace whose `vendored/` directory dwarfs its `src/` and beats a 1 MB ceiling."""
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def app():\n    return 1\n", encoding="utf-8")
    return _vendored_source(root, files)


def _raw_request(request: dict[str, Any]) -> dict[str, Any]:
    """Send one request over the socket and return the decoded response line, error kind included."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(str(socket_path()))
        sock.settimeout(60)
        with sock.makefile("rwb") as stream:
            stream.write(encode(request))
            stream.flush()
            return decode(stream.readline())


def test_a_refusal_is_not_an_outage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_embedder_load: None) -> None:
    """A scope refusal comes back as REFUSED, so a client stops instead of rebuilding to be refused again."""
    workspace = _fat_workspace(tmp_path / "work")
    monkeypatch.setenv(WORK_LIMIT_ENV, "1")
    with running_server(watch=False, idle_minutes=0):
        # 1. The refusal is its own error kind, not a generic failure.
        with pytest.raises(CommandRefused) as raised:
            client.call("search", {"path": str(workspace), "query": "anything"}, timeout=60)
        message = str(raised.value)
        assert "Refusing to index" in message, "1: the daemon's own refusal text is carried over the wire"
        assert ".zembleignore" in message and "vendored/" in message, "1: with its remedies and its breakdown"

        # 2. The wire says so explicitly, and an unknown kind would fail closed as a transport error.
        response = _raw_request({"id": 1, "cmd": "search", "args": {"path": str(workspace), "query": "anything"}})
        assert response["kind"] == ErrorKind.REFUSED.value, "2: the response is labelled a refusal"
        assert error_kind("something-new-in-a-later-version") is ErrorKind.FAILED, "2: unknown kinds fail closed"

        # 3. Excluding the fat directory answers the very same call.
        answered = client.call(
            "search",
            {"path": str(workspace), "query": "app", "exclude": ["vendored/"]},
            timeout=60,
        )
        assert answered["results"], "3: the pruned build answers"
        assert all(entry["file_path"].startswith("src/") for entry in answered["results"]), "3: only src is indexed"


def test_the_daemon_carries_paths_and_exclude(tmp_path: Path, no_embedder_load: None) -> None:
    """`paths` and `exclude` travel the protocol and filter the warm index at query time."""
    workspace = tmp_path / "work"
    for area in ("src", "vendor"):
        (workspace / area).mkdir(parents=True)
        for index in range(3):
            (workspace / area / f"session_{index}.py").write_text(
                f"def {area}_session_token_{index}(user):\n    return user\n", encoding="utf-8"
            )
    with running_server(watch=False, idle_minutes=0):
        whole = client.call("search", {"path": str(workspace), "query": "session token", "top_k": 6}, timeout=60)
        assert any(entry["file_path"].startswith("vendor/") for entry in whole["results"]), "vendor is indexed"

        excluded = client.call(
            "search",
            {"path": str(workspace), "query": "session token", "top_k": 3, "exclude": ["vendor/"]},
            timeout=60,
        )
        assert len(excluded["results"]) == 3, "the top_k is still filled from the surviving candidates"
        assert all(entry["file_path"].startswith("src/") for entry in excluded["results"]), "vendor is filtered out"

        kept = client.call(
            "search",
            {"path": str(workspace), "query": "session token", "top_k": 6, "paths": ["vendor"]},
            timeout=60,
        )
        assert all(entry["file_path"].startswith("vendor/") for entry in kept["results"]), "paths keeps only vendor"

        status = client.call("status", timeout=30)
        assert len(status["indexes"]) == 1, "one index served every filtered answer"


def test_daemon_log_handler_rotates(tmp_path: Path) -> None:
    """The daemon's log handler bounds the file it writes and keeps a fixed number of backups."""
    log_file = tmp_path / "logs" / "daemon.log"
    handler = rotating_log_handler(log_file)
    logger = logging.getLogger("zemble.tests.rotation")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        # 1. Write well past the size limit, in records far smaller than it.
        payload = "x" * 4096
        written = 0
        while written < LOG_MAX_BYTES * 2:
            logger.info(payload)
            written += len(payload)
    finally:
        logger.removeHandler(handler)
        handler.close()

    assert log_file.exists(), "the live log is still the file the daemon was pointed at"
    assert log_file.stat().st_size < LOG_MAX_BYTES, "the live log stays under the limit"
    assert (log_file.with_name(log_file.name + ".1")).exists(), "the rotated log is kept beside it"
    backups = sorted(p.name for p in log_file.parent.iterdir() if p.name != log_file.name)
    assert len(backups) <= LOG_BACKUP_COUNT, "no more than the declared number of backups survives"
    assert all(p.stat().st_size <= LOG_MAX_BYTES for p in log_file.parent.iterdir()), "every file is bounded"


@pytest.mark.anyio
async def test_a_refused_command_logs_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A refusal writes down WHY: `Command 'home' refused` and nothing else diagnosed nothing.

    Only the client saw the numbers, so 322 refusals in the daemon log named neither the guard
    that fired nor the tree it measured.
    """
    workspace = _fat_workspace(tmp_path / "work")
    monkeypatch.setenv(WORK_LIMIT_ENV, "1")
    daemon = _daemon_with_fake_embedder(watch=False)
    with caplog.at_level("WARNING", logger="zemble.daemon.server"):
        response = await daemon.handle({"cmd": "search", "args": {"path": str(workspace), "query": "app"}})
    assert response["kind"] == ErrorKind.REFUSED.value, "the wire vocabulary still says refused"
    logged = [record.getMessage() for record in caplog.records]
    assert any("Refusing to index" in line and "may chunk" in line for line in logged), (
        f"the refusal's own reason has to reach the log, got {logged}"
    )


def test_health_the_daemon_cannot_hold_is_answered_outgrown(
    tmp_path: Path, no_embedder_load: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read sized past the daemon's memory ceiling answers `outgrown` over the socket; a smaller one answers."""
    import shutil

    from zemble.graph import cli as graph_cli
    from zemble.health import collect

    graph_cli._refreshed.clear()
    root = str(shutil.copytree(Path(__file__).parent / "fixtures" / "health", tmp_path / "workspace"))
    with running_server(watch=False, idle_minutes=0):
        monkeypatch.setattr(collect, "read_estimate_mb", lambda counts: 10.0**6)
        with pytest.raises(CommandOutgrown, match="health needs ~1000000 MiB of private memory") as raised:
            client.call("health", {"path": root, "limit": 5}, timeout=180)
        assert "answer it in a process of its own" in str(raised.value)
        monkeypatch.setattr(collect, "read_estimate_mb", lambda counts: 1.0)
        answer = client.call("health", {"path": root, "limit": 5}, timeout=180)
        assert answer["health"]["total"] > 0, "the same request answers once it fits"
