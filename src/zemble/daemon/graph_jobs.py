"""Single-flight graph construction in a memory-bounded process beside the serving index."""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import json
import logging
import os
import resource
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

from zemble.daemon.admission import AdmissionBusy
from zemble.daemon.graph_worker import REPORT_KEY, WorkerReport
from zemble.daemon.memory import MIB, ReadOutgrown, private_mb
from zemble.daemon.protocol import GraphJobState
from zemble.graph.refresh import PendingRefresh, RefreshPhase

logger = logging.getLogger(__name__)

TOTAL_MEMORY_ENV = "ZEMBLE_DAEMON_TOTAL_MEMORY_MB"
GRAPH_MEMORY_ENV = "ZEMBLE_GRAPH_BUILD_MEMORY_MB"

#: Private memory the serving side keeps for concurrent reads while a worker builds, beyond what it holds.
SERVING_SCRATCH_MB = 192
#: The least the serving side keeps while a worker builds.
SERVING_FLOOR_MB = 512


def serving_reserve_mb(private: float, total_mb: int, build_mb: int) -> float:
    """The serving side's private-memory ceiling while a worker builds: what the construction budget leaves.

    Never below its own use plus scratch, nor the floor; the worker gets the rest of the total, so the
    aggregate is still bounded, and a whole-graph read (`health`, ~642 MiB on a 250k-symbol
    workspace) stays answerable in the daemon while another root builds.
    """
    return max(private + SERVING_SCRATCH_MB, SERVING_FLOOR_MB, total_mb - build_mb)


def _answered_meanwhile(root: str) -> bool:
    """Return whether another root's graph answers for *root* while its own is built: a lane's base's."""
    from zemble.graph.store import resolve_graph_root

    return resolve_graph_root(root)[0] != root


def _lane_base(root: str) -> str | None:
    """Return the base workspace whose graph a lane root's graph is seeded from, or None for a root that is no lane."""
    from zemble.graph.store import graph_present
    from zemble.lane import find_lane

    found = find_lane(root, graph_present)
    return str(found[0].base.resolve()) if found is not None else None


#: Turn priorities: a root no lane of which it is (a base, or any plain root) goes before every lane.
_BASE_FIRST, _LANE_LAST = 0, 1


def _subject(root: str, state: dict[str, Any]) -> str:
    """Name a job's root in a log line, a lane's with the base its overlay is made on."""
    return f"{root} (lane of {state['base']})" if state.get("base") else root


def _log_published(root: str, state: dict[str, Any], stats: dict[str, Any]) -> None:
    """Log a lane overlay's first pass landing: the lane answers with its own files while its dependents follow."""
    logger.info(
        "graph refresh of %s published its first pass after %.1f s: %d of %d file(s) re-extracted, %d removed, "
        "%d re-resolved; %d moved name(s) owed to the second pass",
        _subject(root, state),
        stats.get("published_seconds") or 0.0,
        stats.get("extracted_files", 0),
        stats.get("files_scanned", 0),
        stats.get("removed_files", 0),
        stats.get("reresolved_files", 0),
        stats.get("owed_names", 0),
    )


def _log_finished(root: str, state: dict[str, Any], elapsed: float) -> None:
    """Log a landed refresh: how long it took from its turn being asked for, and the files it read and resolved."""
    if "stats" in state and state["stats"] is None:
        logger.info(
            "graph refresh of %s finished in %.1f s: another process was writing it, so it read nothing",
            _subject(root, state),
            elapsed,
        )
        return
    stats = state.get("stats") or {}
    second = ""
    if stats.get("published_seconds") is not None:
        second = (
            f"; first pass published after {stats['published_seconds']:.1f} s, "
            f"{stats.get('restored_files', 0)} re-resolved file(s) left to the base unchanged"
        )
    kept = ""
    if stats.get("kept_files"):
        kept = (
            f"; {stats['kept_files']} re-resolved file(s) kept their stored edges, "
            f"{stats.get('rewritten_edges', 0)} row(s) of them rewritten"
        )
    logger.info(
        "graph refresh of %s finished in %.1f s (worker %.1f s, peak %.0f MiB): %d of %d file(s) re-extracted, "
        "%d re-resolved, %d removed%s%s%s%s",
        _subject(root, state),
        elapsed,
        state.get("build_seconds", 0.0),
        state.get("peak_rss_mb", 0.0),
        stats.get("extracted_files", 0),
        stats.get("files_scanned", 0),
        stats.get("reresolved_files", 0),
        stats.get("removed_files", 0),
        ", then compacted" if stats.get("compacted") else "",
        f"; {stats['asked_edges']} edge(s) of other files asked again" if stats.get("asked_edges") else "",
        second,
        kept,
    )


def _log_unfinished(
    root: str, state: dict[str, Any], outcome: GraphJobState | None, elapsed: float, error: BaseException
) -> None:
    """Log a refresh that did not land: a failure at WARNING with its reason, a cancelled or dropped one at INFO.

    :param outcome: None for a job dropped from the job list (its root is gone).
    """
    subject = _subject(root, state)
    if outcome is GraphJobState.FAILED:
        logger.warning(
            "graph refresh of %s failed after %.1f s; the graph stays as it was: %s", subject, elapsed, error
        )
    else:
        word = "dropped" if outcome is None else outcome.value
        logger.info("graph refresh of %s %s after %.1f s: %s", subject, word, elapsed, error)


class GraphJobs:
    """Own one construction process and one joined job per canonical graph root."""

    def __init__(
        self, index_lock: asyncio.Lock, serving_mb: int, *, make_room: Callable[[float], bool] | None = None
    ) -> None:
        """Separate total, serving and construction limits, with a four-GiB default total.

        A build resolves a hundred files at a time, so a 200k-symbol workspace builds from
        nothing in ~200 MiB; the ceilings leave room for mapping facts files, which reads
        every symbol at once.

        :param index_lock: The daemon's index construction lock, held only while a worker starts.
        :param make_room: Evicts idle serving stores until the given MiB more fit; whether they do.
        """
        self.index_lock = index_lock
        # One worker at a time, handed out by priority, not arrival (`_worker_turn`).
        self._turns: list[tuple[int, int, asyncio.Future[None]]] = []
        self._turn_order = itertools.count()
        self._turn_held = False
        self.make_room = make_room
        self.total_mb = int(os.environ.get(TOTAL_MEMORY_ENV, "4096"))
        self.build_mb = int(os.environ.get(GRAPH_MEMORY_ENV, "2048"))
        if serving_mb <= 0 or not 0 < self.build_mb <= self.total_mb:
            raise ValueError("serving/total memory must be positive and contain the construction budget")
        self.jobs: dict[str, asyncio.Task[Any]] = {}
        self.states: dict[str, dict[str, Any]] = {}
        self.ready: set[str] = set()
        self.generations: dict[str, int] = {}
        self.process: asyncio.subprocess.Process | None = None
        self.paths: dict[str, list[str] | None] = {}
        self.pending: dict[str, set[str] | None] = {}
        #: Roots whose graph refresh is coming (their index pass runs first); set when it has landed.
        self.announced: dict[str, asyncio.Event] = {}
        #: Roots whose staleness is being checked off the event loop, so one check runs per root at a time.
        self._stale_checks: set[str] = set()
        #: Roots found to be no lane: a lane is a lane for good, so they are never checked again.
        self._not_lanes: set[str] = set()
        #: When a request last asked for each root's graph (`ensure`), for `idle_roots`.
        self.used: dict[str, float] = {}

    async def ensure(
        self, root: str, deadline: float | None, *, refresh: bool = False, changed_paths: Any = None
    ) -> str:
        """Join construction without letting a client timeout cancel shared work.

        A root that already has a published graph is never waited for: its first request starts
        the refresh and reads the published generation meanwhile, as every later one does.

        :param deadline: When this caller stops waiting (``time.monotonic()``); None waits it out.
        :return: The canonical root whose graph answers for *root*, as `pending_refresh` takes it.
        """
        from zemble.graph.store import graph_exists

        self.used[str(Path(root).resolve())] = time.time()
        if (key := str(Path(root).resolve())) in self.ready and not refresh:
            self._follow_base(key)
            return key
        root = await self._graph_root(root)
        self.used[root] = time.time()
        if root in self.ready and not refresh:
            self._follow_base(root)
            return root
        if root not in self.ready and await asyncio.to_thread(graph_exists, root):
            # AIDEV-NOTE: a refresh of a large, busy workspace (javac facts rewritten by every build)
            # took 3 to 15+ minutes; making the first request after a daemon start wait for it
            # turned every graph question into "busy, retry". The published graph answers now.
            self.ready.add(root)
        task = self._start(root, refresh=refresh, changed_paths=changed_paths)
        if task is None or (root in self.ready and not refresh):
            return root
        if not refresh and await asyncio.to_thread(_answered_meanwhile, root):
            # A lane's first graph is seeded from its base's, which answers for it until then.
            return root
        await self._join(root, task, deadline)
        return root

    def pending_refresh(self, root: str) -> PendingRefresh | None:
        """The refresh of a canonical root's graph that is announced, queued or running, if any."""
        if (job := self.jobs.get(root)) is not None and not job.done():
            state = self.states.get(root, {"state": GraphJobState.QUEUED})
            phase = RefreshPhase.of_job(GraphJobState(state["state"]))
            if phase is not None:
                building = phase is RefreshPhase.BUILDING
                paths = self.paths.get(root)
                return PendingRefresh(
                    root=root,
                    phase=phase,
                    since=state.get("started_at" if building else "queued_at"),
                    changed_paths=None if paths is None or self.pending.get(root, set()) is None else len(paths),
                )
        if root in self.announced:
            return PendingRefresh(root=root, phase=RefreshPhase.ANNOUNCED)
        return None

    def pending_roots(self) -> tuple[str, ...]:
        """The roots with a refresh announced, queued or running, for keying answers that carry one."""
        running = {root for root, job in self.jobs.items() if not job.done()}
        return tuple(sorted(running | set(self.announced)))

    def _follow_base(self, root: str) -> None:
        """Rebuild a ready lane overlay whose base moved, in the background; the published one answers meanwhile.

        A base refresh does not touch its lanes: an idle lane costs nothing, and the lane asked
        about next is rebuilt then, from its own edits (`zemble.graph.store.graph_stale`).
        """
        if root in self._not_lanes or root in self._stale_checks:
            return
        if (job := self.jobs.get(root)) is not None and not job.done():
            return
        self._stale_checks.add(root)

        async def check() -> None:
            from zemble.graph.store import graph_stale

            try:
                if await asyncio.to_thread(_lane_base, root) is None:
                    self._not_lanes.add(root)
                elif await asyncio.to_thread(graph_stale, root) and root not in self.jobs:
                    with contextlib.suppress(AdmissionBusy, FileNotFoundError):
                        self._start(root, refresh=True, changed_paths=None)
            finally:
                self._stale_checks.discard(root)

        def unchecked(done: asyncio.Task[None]) -> None:
            # The rebuild itself logs its own failure (`_log_unfinished`); this is the check before it.
            if not done.cancelled() and (error := done.exception()) is not None:
                logger.warning(
                    "graph overlay of %s was not rebuilt after its base moved; it answers as it was: %s", root, error
                )

        asyncio.create_task(check()).add_done_callback(unchecked)

    @staticmethod
    async def _graph_root(path: str) -> str:
        """Resolve a path to the root whose graph answers for it: its own, a covering ancestor's, or its lane's."""
        from zemble.graph.store import graph_ancestor, graph_covers, graph_present
        from zemble.lane import find_lane

        root = str(Path(path).resolve())
        ancestor = await asyncio.to_thread(graph_ancestor, root)
        if ancestor is not None and await asyncio.to_thread(graph_covers, *ancestor):
            root = ancestor[0]
        elif not await asyncio.to_thread(graph_present, root):
            found = await asyncio.to_thread(find_lane, root, graph_present)
            if found is not None:
                root = str(found[0].root)
        return str(Path(root).resolve())

    def _start(self, root: str, *, refresh: bool, changed_paths: Any) -> asyncio.Task[Any] | None:
        """Start the root's construction, or fold this change set into the one already running.

        :return: The job to join, or None when the queue is full and a published graph answers.
        :raises AdmissionBusy: When the queue is full and the caller has nothing to read meanwhile.
        """
        task = self.jobs.get(root)
        if task is None:
            if sum(not task.done() for task in self.jobs.values()) >= 8:
                if root in self.ready and not refresh:
                    return None
                raise AdmissionBusy("graph construction queue is full")
            if root not in self.ready and not Path(root).is_dir():
                raise FileNotFoundError(f"{root} is not a directory (a lane removed?); it has no graph to build")
            self.states[root] = {"root": root, "state": GraphJobState.QUEUED, "queued_at": time.time()}
            # AIDEV-NOTE: refresh replaces a published graph beside its readers, just like
            # an index rebuild. Keeping the old ready generation avoids turning edits into outages.
            self.paths[root] = [str(path) for path in changed_paths] if changed_paths is not None else None
            task = asyncio.create_task(self._build(root))
            self.jobs[root] = task
            task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        elif refresh:
            paths = self.pending.setdefault(root, set())
            if paths is None or changed_paths is None:
                self.pending[root] = None
            else:
                paths.update(str(path) for path in changed_paths)
                if len(paths) > 4096:
                    self.pending[root] = None
        return task

    @staticmethod
    async def _join(root: str, task: asyncio.Task[Any], deadline: float | None) -> None:
        """Wait for a shared job until this caller's deadline, never cancelling it."""
        try:
            async with asyncio.timeout_at(deadline):
                await asyncio.shield(task)
        except TimeoutError as exc:
            raise AdmissionBusy(f"graph construction pending for {root}; inspect status and retry") from exc

    async def _build(self, root: str) -> None:
        """Drain a bounded follow-up change set before publishing this job as complete.

        AIDEV-NOTE: no lifetime. A job killed at a deadline discards everything it did, and the
        next attempt redoes the same work and dies the same way: the graph never moves again.
        Waiters are bounded by their own deadline, the worker by its private-memory limit.
        """
        try:
            while True:
                await self._build_once(root)
                if root not in self.pending:
                    return
                paths = self.pending.pop(root)
                self.paths[root] = sorted(paths) if paths is not None else None
                self.states[root].update(state=GraphJobState.QUEUED, queued_at=time.time())
        finally:
            self.jobs.pop(root, None)
            self.paths.pop(root, None)
            self.pending.pop(root, None)

    async def _build_once(self, root: str) -> None:
        """Take a worker turn, then reserve aggregate private memory, reap the worker and restore serving limits.

        AIDEV-NOTE: the index construction lock is held only while this process's data limit drops
        to the serving reserve and the worker starts: no index load or rebuild is mid-allocation
        when the limit drops, and every one after it is admitted under the lowered limit, so none
        waits out the build.

        :raises FileNotFoundError: When the root was removed (a lane deleted) before its turn came.
        """
        state = self.states[root]
        started = time.monotonic()
        try:
            async with self._worker_turn(root, state):
                async with self.index_lock:
                    old_soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
                    worker_limit = self._worker_limit()
                    if worker_limit < 512 and self.make_room is not None and self.make_room(512 + SERVING_SCRATCH_MB):
                        worker_limit = self._worker_limit()
                    if worker_limit < 512:
                        raise ReadOutgrown(
                            f"graph construction needs 512 MiB beside the {private_mb():.0f} MiB this daemon serves "
                            f"within {self.total_mb} MiB ({TOTAL_MEMORY_ENV}); answer it in a process of its own."
                        )
                    serving_limit = serving_reserve_mb(private_mb(), self.total_mb, self.build_mb)
                    parent_limit = int(serving_limit * MIB)
                    if old_soft != resource.RLIM_INFINITY:
                        parent_limit = min(parent_limit, old_soft)
                    resource.setrlimit(resource.RLIMIT_DATA, (parent_limit, hard))
                    try:
                        self.process = await asyncio.create_subprocess_exec(
                            sys.executable,
                            "-m",
                            "zemble.daemon.graph_worker",
                            root,
                            str(worker_limit),
                            stdin=asyncio.subprocess.PIPE,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                            env={
                                **os.environ,
                                "OPENBLAS_NUM_THREADS": "1",
                                "OMP_NUM_THREADS": "1",
                                "MALLOC_ARENA_MAX": "2",
                            },
                        )
                    except BaseException:
                        resource.setrlimit(resource.RLIMIT_DATA, (old_soft, hard))
                        raise
                try:
                    state.update(
                        state=GraphJobState.BUILDING,
                        pid=self.process.pid,
                        budget_mb=worker_limit,
                        started_at=time.time(),
                        serving_limit_mb=parent_limit / MIB,
                    )
                    changed = self.paths.get(root)
                    logger.info(
                        "graph refresh of %s started after %.1f s queued: %s",
                        _subject(root, state),
                        time.monotonic() - started,
                        "whole tree checked" if changed is None else f"{len(changed)} changed path(s)",
                    )
                    state.update(await self._exchange(root, state, json.dumps({"changed_paths": changed})))
                    self.generations[root] = self.generations.get(root, 0) + 1
                    state["generation"] = self.generations[root]
                    self.ready.add(root)
                    state["state"] = GraphJobState.READY
                    _log_finished(root, state, time.monotonic() - started)
                finally:
                    if self.process is not None and self.process.returncode is None:
                        self.process.terminate()
                        await self.process.wait()
                    self.process = None
                    resource.setrlimit(resource.RLIMIT_DATA, (old_soft, hard))
        except BaseException as exc:
            # A dropped job has left the job list; its state is nobody's to record any more.
            if self.states.get(root) is state:
                outcome = GraphJobState.CANCELLED if isinstance(exc, asyncio.CancelledError) else GraphJobState.FAILED
                state.update(state=outcome, error=str(exc))
                _log_unfinished(root, state, outcome, time.monotonic() - started, exc)
            else:
                _log_unfinished(root, state, None, time.monotonic() - started, exc)
            raise
        finally:
            state["elapsed_seconds"] = round(time.monotonic() - started, 3)

    async def _exchange(self, root: str, state: dict[str, Any], message: str) -> dict[str, Any]:
        """Hand the worker its change set and act on each report line as it arrives, until the worker exits.

        :return: The finished report's fields.
        :raises FileNotFoundError: When the worker died of its root going away (a lane removed mid-build).
        :raises RuntimeError: When the worker failed, or exited without reporting its build.
        :raises ValueError: On a report kind this version does not know.
        """
        process = self.process
        assert process is not None and process.stdin is not None and process.stdout is not None
        assert process.stderr is not None
        errors = asyncio.create_task(process.stderr.read())
        finished: dict[str, Any] | None = None
        try:
            process.stdin.write(message.encode())
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                await process.stdin.drain()
            process.stdin.close()
            while line := await process.stdout.readline():
                fields = json.loads(line)
                match WorkerReport(fields.pop(REPORT_KEY)):
                    case WorkerReport.PUBLISHED:
                        state["published"] = fields["stats"]
                        _log_published(root, state, fields["stats"])
                    case WorkerReport.FINISHED:
                        finished = fields
            await process.wait()
            stderr = await errors
        finally:
            errors.cancel()
        if process.returncode:
            if not Path(root).is_dir():
                self.forget(root)
                raise FileNotFoundError(f"{root} was removed while its graph was built; dropped")
            # A failure, never a refusal: the client asks again, then answers in its own process.
            raise RuntimeError(f"graph worker failed ({process.returncode}): {stderr.decode()[-2000:]}")
        if finished is None:
            raise RuntimeError("graph worker exited without reporting its build")
        return finished

    @contextlib.contextmanager
    def refresh_announced(self, root: str) -> Iterator[None]:
        """Mark *root*'s graph refresh as coming for the block's length, so its lanes wait for it."""
        key = str(Path(root).resolve())
        event = asyncio.Event()
        self.announced[key] = event
        try:
            yield
        finally:
            if self.announced.get(key) is event:
                del self.announced[key]
            event.set()

    async def _base_settled(self, base: str) -> None:
        """Wait until *base* has no graph job running or queued and no refresh announced."""
        while True:
            if (job := self.jobs.get(base)) is not None and not job.done():
                with contextlib.suppress(Exception):
                    await asyncio.shield(job)
            elif (event := self.announced.get(base)) is not None:
                await event.wait()
            else:
                return

    @contextlib.asynccontextmanager
    async def _worker_turn(self, root: str, state: dict[str, Any]) -> AsyncIterator[None]:
        """Hold the worker turn for one pass over *root*: a base goes before every lane, a lane after its base's job.

        AIDEV-NOTE: a refresh of the main workspace waited minutes behind lane builds in arrival
        order and stalled every graph question there. A lane also waits out its base's whole job,
        follow-up change sets and a refresh announced by an index pass still running included:
        seeded from a stale base it would extract every file the base had not caught up on itself.

        :raises FileNotFoundError: When the root was removed before its turn came; no worker starts.
        """
        base = await asyncio.to_thread(_lane_base, root)
        if base is not None:
            state["base"] = base
            await self._base_settled(base)
        async with self._turn(_BASE_FIRST if base is None else _LANE_LAST):
            if not Path(root).is_dir():
                self.forget(root)
                raise FileNotFoundError(f"{root} was removed while its graph job was queued; dropped")
            yield

    @contextlib.asynccontextmanager
    async def _turn(self, priority: int) -> AsyncIterator[None]:
        """Hold the single worker turn; waiters get it lowest priority first, then in arrival order."""
        if self._turn_held:
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            heapq.heappush(self._turns, (priority, next(self._turn_order), waiter))
            try:
                await waiter
            except BaseException:
                # Granted and cancelled in the same step: the turn is ours to pass on.
                if waiter.done() and not waiter.cancelled():
                    self._pass_turn()
                raise
        else:
            self._turn_held = True
        try:
            yield
        finally:
            self._pass_turn()

    def _pass_turn(self) -> None:
        """Hand the turn to the first live waiter, or free it; cancelled waiters stay in the heap until popped."""
        while self._turns:
            waiter = heapq.heappop(self._turns)[2]
            if not waiter.done():
                waiter.set_result(None)
                return
        self._turn_held = False

    async def close(self) -> None:
        """Cancel joined jobs and wait for worker teardown before the daemon exits."""
        tasks = list(self.jobs.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def forget(self, root: str) -> None:
        """Drop everything kept about a root that is gone, its job list entry included; a running job ends alone."""
        for key in {root, str(Path(root).resolve())}:
            for table in (self.states, self.generations, self.paths, self.pending):
                table.pop(key, None)
            self.ready.discard(key)
            self.used.pop(key, None)
            self._not_lanes.discard(key)

    def forget_gone(self) -> list[str]:
        """Forget every root whose folder no longer exists, and return them."""
        gone = [root for root in list(self.states) if not Path(root).is_dir()]
        for root in gone:
            self.forget(root)
        return gone

    def idle_roots(self, cutoff: float) -> list[str]:
        """Return the ready roots no request asked for since *cutoff* (`time.time()`) and no job is building."""
        return sorted(
            root
            for root in self.ready
            if self.used.get(root, 0.0) < cutoff and not (root in self.jobs and not self.jobs[root].done())
        )

    def status(self) -> dict[str, Any]:
        """Expose completed/refused jobs as well as active construction."""
        return {
            "total_memory_mb": self.total_mb,
            "construction_memory_mb": self.build_mb,
            "jobs": list(self.states.values()),
        }

    def _worker_limit(self) -> int:
        """The private memory a worker gets now: what the total leaves beside the serving reserve, up to the budget."""
        return int(min(self.build_mb, self.total_mb - serving_reserve_mb(private_mb(), self.total_mb, self.build_mb)))
