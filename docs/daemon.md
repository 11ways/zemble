# Warm daemon (plan step 2)

A CLI query used to pay the whole index load on every invocation: the profile in
`profile-baseline.md` measured 11.5 s of a 12.2 s query before the query itself was
looked at. The daemon holds the index in RAM for one user, watches the roots it
holds, and answers CLI and MCP requests over a unix socket.

## Design

| Piece | What it is |
| --- | --- |
| `zemble/daemon/protocol.py` | Wire format (newline-delimited JSON), socket/pidfile/lock/log locations, error types. Imports nothing heavy: every short-lived process loads it. |
| `zemble/daemon/client.py` | Connect, auto-start, one request, one response. Reports errors without authorizing local indexing. |
| `zemble/daemon/server.py` | The `Daemon` object (warm indexes, watchers, per-root locks) plus the `COMMANDS` dispatch table. |
| `zemble/daemon/memory.py` | RAM-derived memory budget, memory refusal, and kernel allocation backstop. |
| `zemble/daemon/admission.py` | Bounded concurrent reads, FIFO waiting room and request deadlines; leases survive client timeout until actual work finishes. |
| `zemble/daemon/graph_jobs.py`, `graph_worker.py` | Joined graph jobs, one bounded construction process, progress/status and complete worker teardown. |
| `zemble/daemon/watch.py` | `IgnoreRules` (the file walker's own gitignore machinery, reused) and `RootWatcher` (watchfiles). |
| `zemble/daemon/cli.py` | `zemble daemon run\|start\|stop\|restart\|status`. |
| `zemble/index_cache.py` | The index cache, moved out of `zemble/mcp.py` so the daemon and the in-process MCP path share one implementation. |

Requests are `{"id", "cmd", "args"}` and answers are `{"id", "ok", "result"|"error"}`,
one JSON object per line. A response can be a whole result set, so the client reads
with a buffered file object and never assumes a line length. A connection may carry
several requests in a row.

### Admission and graph construction

Immutable reads have four execution slots and a 32-request waiting room. A request
carries one optional `deadline_ms` covering preparation, queueing and execution
(maximum 900000, `CONSTRUCTION_WAIT_SECONDS`). `zemble.daemon.client.call` always sends
one, by default that whole maximum, so a cold request BLOCKS until the shared index or
graph construction it joined is done instead of answering busy; only a request naming
no deadline (an older client) gets the 25000 ms legacy default. A full queue or expired
deadline returns retry information (`retry_after_ms`) instead of starting a client-side
index. Status reports actual active reads, including work whose caller has stopped waiting.

A root whose graph is already published never makes a request wait: the first request
after a daemon start marks the published graph ready, starts its refresh, and answers from
the published generation while the refresh runs, exactly as reads do during a watcher
refresh. Only a root with no readable graph at all (a first build, or a corrupt store being
rebuilt) has callers wait for construction. On zenit-workspace a refresh after a burst of
gradle builds (which rewrite the javac facts files) measured 162 s and 478 s, and one in
the daemon passed 900 s; the first request after a restart used to wait for that.

Cold graph preparation owns no read slot. Callers join one construction job per
canonical root; their deadlines cannot cancel it or block unrelated warm searches.
A construction job has no time limit: one killed at a deadline discarded its work, and
the next attempt redid the same work and died the same way, so the graph stopped moving
(it stayed ten hours stale). The worker is bounded by its private-memory limit, writes
through the existing graph publication protocol, and is reaped before the job completes.
Watcher changes arriving during construction coalesce into a bounded follow-up pass; the
watcher waits its refresh out. One worker builds at a time: a root that is no lane (the main
workspace lanes reuse) gets it before every lane, and a lane first waits out its base's job, and
a base's graph refresh counts from the start of the index pass that will queue it, so the lane
seeds from a current base. A job whose root was removed while queued is dropped without a
worker, and a worker that dies because its root went away mid-build is a dropped job too, never
a memory refusal. A full construction queue (eight jobs) refuses only a root
with nothing to read. `graph_construction.jobs` reports queued/building/ready/failed/cancelled
states (`GraphJobState` in `protocol.py` is their one home), worker PID, budget, elapsed/build time
and peak worker RSS. A root that is gone leaves the list: its dropped job at once, and its failed or
finished ones when its index is evicted as gone or at the next prune. Stop closes graph jobs
and drains running reads before exiting.

A graph answer given while that root's refresh is announced (its index pass runs first),
queued or building carries it under `refreshing` (`zemble/graph/refresh.py`: phase, since,
changed paths, and a `note` every text surface prints), because the published generation it
read lacks what the refresh brings. A lookup that names nothing meanwhile - `graph *`,
`outline` and `signatures` answering "no symbol" or zero results - is not answered at all:
the daemon calls it `busy`, naming the refresh, and the client waits that out like any busy
daemon, up to `ZEMBLE_QUERY_WAIT_SECONDS`. A `graph` `ensure` with `settle: true` is busy the
same way, which is how the CLI waits before it reads its own answer again. Whole-graph reads
(`health`, `home`, `explain`) are never held back, since finding nothing is a real answer
there. After a pull of ~900 files on the zenit workspace, `graph callers` of a method the
pull added answered "No symbol" for more than six minutes with nothing saying a refresh was
running.

The graph jobs log every refresh at INFO on `zemble.daemon.graph_jobs`: `graph refresh of
<root> started after <s> queued: <n> changed path(s)` (or `whole tree checked`), then
`finished in <s> (worker <s>, peak <MiB>): <a> of <b> file(s) re-extracted, <c> re-resolved,
<d> removed; <e> edge(s) of other files asked again`, so "why was the graph behind" is answered by the log. A lane's job names its base
(`graph refresh of <lane> (lane of <base>) ...`), logs `published its first pass after <s>: ...;
<n> moved name(s) owed to the second pass` the moment the lane answers with its own files, and its
finish line adds what the second pass left to the base unchanged. The worker reports on stdout,
one JSON line per report (`graph_worker.WorkerReport`: `published`, then `finished` last), and the
daemon logs each line as it arrives; a report kind it does not know fails the job. A failed
refresh logs `failed after <s>; the graph stays as it was: <reason>` at WARNING; a dropped or
cancelled one says so at INFO. A lane overlay whose base moved is rebuilt in the background; that
rebuild failing is the failed refresh line, and its staleness check failing logs one WARNING
`graph overlay of <lane> was not rebuilt after its base moved; it answers as it was: <reason>`.

Repeated identical `home` and graph questions join one read computation and reuse
successful answers in a 64-entry LRU. Keys contain weak serving-index identities
and successful graph publication generations; edits therefore invalidate answers
without retaining old indexes. A key also names the roots with a refresh pending, since the
answer carries it. Errors are never cached. During a refresh, readers
continue using the last published generation instead of waiting for construction.

The aggregate default is 4096 MiB. Construction is capped at 2048 MiB and narrowed
by the serving process's current private memory plus concurrent-read scratch.
During construction the parent and worker private-memory limits (`RLIMIT_DATA`) sum
to at most the aggregate budget; both are reported in `memory_configuration`.

### Commands

`COMMANDS` is a plain `dict[str, Handler]`; a new command is one async function and
one entry in that table. Nothing else has to change: the client is generic.

| Command | Answers |
| --- | --- |
| `ping` | Liveness plus the daemon's pid, the zemble version it runs and the revision it was started from. |
| `status` | pid, uptime, RSS, request count, idle time, a `runtime` block (version, source root, revision, start time, `stale`, `note`), and per-index root/content/embedder/chunks/files/last-used/watching/rebuilding/last-rebuild, plus builds in flight and pending reindexes. |
| `search` | The same payload `zemble search` and the MCP `search` tool print; honours `paths` and `exclude`. |
| `find_related` | The same payload as `find-related`; a `file_path:line` that names no chunk answers `unresolved_location: true` with an error naming the nearest indexed path or the file's chunk spans. Honours `paths` and `exclude`. |
| `stats` | What one index holds. A cold root may answer from its stored generation while it is caught up. |
| `graph` | `command: "ensure"` guarantees a fresh symbol graph; any other name is a provider query answered through `zemble.graph.mcp.answer`. |
| `explain` | The evidence bundle `zemble explain` and the MCP `explain` tool render, built over the warm index and the daemon's graph; honours `budget`, `top_k`, `content`, `paths` and `exclude`. |
| `outline` | The outline of a file or a type; an ambiguous or unknown target comes back as an error payload, not a failed command. |
| `signatures` | A symbol's signature and its exactly resolved call sites, with the same refusal shape. |
| `refresh` | Load one root, then rescan its index until a pass runs on a tree at rest (a pass the watcher postpones is retried after the quiet window), and answer the `stats` payload plus `root` and that pass's counts in `rebuild`. The symbol graph is left to `graph`. `zemble index` asks this. |
| `evict` | Drop one root from memory and stop its watcher. |
| `shutdown` | Stop after answering. With `pid`, only the daemon of that pid stops; another answers `stopping: false`. |

### Which code is answering

zemble is installed as an editable checkout, so every process is a snapshot of the
source taken when it started: a daemon that came up before a pull keeps answering from
the code it loaded, for as long as its idle window allows. The daemon therefore names
its snapshot.

- `status` carries a `runtime` block: version, source root, revision, process start
  time, a `stale` flag (a *.py file under the loaded package changed, or HEAD moved,
  since the daemon started) and a human `note` when it is stale.
  `zemble daemon status` prints it, with `STALE` where it applies.
- Every response carries `zemble_version` and `zemble_rev`. Clients observe every
  daemon revision transition and continue through the current socket. A mismatch
  with a stale client is not a reason to restart a newer daemon or load a local index.
  MCP `status` includes the daemon's runtime and its last observed revision.
- `zemble status` prints this process's identity and the daemon's side by side.

A client whose code is newer replaces the daemon before its query (`client._replace_older_daemon`,
asked once per process and then every `REPLACE_CHECK_SECONDS` (60) while a response names another
revision). Newer is exact: the daemon runs from the same source root, and its revision is a strict
ancestor of the client's in that checkout (`git merge-base --is-ancestor`); another install, a newer
daemon or an unknown revision is never replaced. It is replaced only when its `status` shows nothing
under construction: no index build, no rebuild pass, no graph job queued or building (an unknown job
state counts as building). Pending watcher changes do not count, since the new daemon's first full
rescan covers them. The client then stops it by pid (`shutdown` with `pid`, so a newer daemon that
took its place is left alone), waits for its lock, and starts this checkout's daemon. A daemon that
is building keeps answering, and the client logs a warning naming what it builds.

`zemble daemon restart` stops the daemon and waits until it released its lock, not just its socket:
a stopping daemon closes its socket first and drains its reads for up to `DRAIN_SECONDS` (30) after.
The wait is bounded by `STOP_RELEASE_SECONDS` (60); past it the restart starts nothing and names the
pid that still holds the lock. Nothing reloads source in place.

### Index cache

`IndexCache` keeps the semantics it had inside the MCP server: keyed by
(resolved source, content types), LRU eviction, one in-flight build shared by
concurrent callers, and a staleness re-check against the on-disk cache with a
cooldown scaled by build time. A build that was told to `exclude` paths carries a
third key element, the digest of those patterns - and only then, so a plain build's
key, in memory and on disk, is byte-identical to what it always was. The daemon adds an eviction callback (so an evicted
root stops being watched), a resident-index limit, last-used timestamps, and
`replace()` for the atomic swap a rebuild ends with.

The daemon's `ResidentCache` reloads saved construction results as mapped columns;
keeping the original object would retain its mutable postings and anonymous vectors.
Watchers own freshness while enabled, so queries do not start independent builds of
a churning tree. `--no-watch` retains query-side staleness checks. Code and code+docs
requests for one root share one covering resident index, with content selectors for
narrower answers. On disk a root keeps only the widest stored index; a narrower request
is answered from it (`ZembleIndex.for_content`).

### Serving a sub-path from an ancestor index

A request naming a directory *inside* a root that is already indexed is answered from
that root, filtered to the sub-directory, instead of building a second index over the
same files. `IndexCache.get_with_key` resolves the request first (`resolve_index_root`
in `zemble/cache.py`), and the daemon's `index_for` returns the ANCESTOR's cache key
together with a restricted view of its index.

- Order of preference: an index of exactly the requested path (in memory or on disk)
  keeps serving it; else the nearest ancestor that is loaded, or whose on-disk index
  validates for the same content types; else the path is indexed on its own, as before.
- The view is a `ZembleIndex` sharing the ancestor's chunks, vectors and postings, with a
  path-prefix chunk selector (dense `selector`, BM25 `weight_mask`) applied to every
  query - the same mechanism `find_related` already used to stay inside one language.
  Ranking is the big index's ranking, restricted to the sub-tree.
- **Paths are relative to the path the caller named** (`src/Foo.java`, not
  `zenit/src/Foo.java`), in and out: result paths have the routing prefix stripped, and a
  `file_path` given to `find_related`, or a `paths`/`exclude` filter, is taken relative to
  the requested path. That is the spelling the symbol graph, `outline`, `explain` and
  `dupes` already use for that path, so a location copied from any one tool resolves in
  every other, and joins with the path the caller holds. `explain` and `home` therefore
  open the REQUESTED path's graph and `home.toml`, not the ancestor's.
- A `file_path` that resolves to no chunk is reported as an argument problem, naming the
  nearest indexed path (`No indexed file matches 'zenit/src/Foo.java'. Did you mean
  'src/Foo.java'?`) or, for a known file, the line spans its chunks cover; the answer
  carries `unresolved_location: true`. Any line inside a chunk resolves, not only its first.
- `stats` describes the sub-tree: its files, its chunks, its languages.
- One INFO line is logged per resolution:
  `serving /work/zenit from the /work index (subtree filter)`.
- If the ancestor holds nothing under the sub-directory, the sub-directory is indexed on
  its own instead of answering emptily.

This is what a sub-repo request costs now: no build, no embedding, no second resident
index. `zemble daemon status` keeps showing one index, the workspace.

### Narrowing an answer: `paths` and `exclude`

Both are optional on `search`, `find_related` and `explain`, both are lists of strings
relative to the path the caller named, and both are refused as a command error if they
are not lists of strings - an unreadable filter is never silently ignored.

- On a root the daemon can already serve, they filter at **query time**: `index.filtered()`
  builds a restricted view sharing the same chunks, vectors and postings, and the view's
  files are dropped from the candidate set *before* the top-k is taken, so k results still
  come back full. Views are cached per filter, bounded, and cost one pass over the chunk
  list to build.
- On a root with **no index at all**, `exclude` is additionally handed to the walker that
  builds it, so an oversized tree can be indexed without its fat directories in the same
  call that was just refused. That build is a different index of a different file set, so
  it is keyed separately and never served as the plain index of the root.

The routing prefix of a sub-path request (see below) and a caller's filter compose: the
prefix is stripped before the filter is matched, so a caller's `paths`/`exclude` are always
relative to the repo it named, whichever root actually answers.

### Watching

Each loaded local root is watched recursively with `watchfiles`, in a
`zemble.daemon.watch_worker` process of its own. Registering a recursive watch holds
the GIL for as long as the tree takes to walk: 5.5 s for the 108,817 directories of the
zenit workspace, and up to 18 s inside a busy daemon, during which the event loop could
answer nothing and an index load on another thread stalled. The worker writes one JSON
line per relevant change set, and a `ready` line once every watch exists. Events are filtered
through the *file walker's own* ignore rules: the same `.gitignore`/`.zembleignore`
loader, the same default ignored directories, the same extension set (plus `.java`,
so the symbol graph stays fresh), and the same exception for source git tracks below `src`
(`TrackedSource`). A watcher that disagreed with the indexer about
what a source file is would either rebuild on noise or miss edits. The filter runs in the
worker after each yield, not as watchfiles' `watch_filter`: watchfiles yields nothing while
every change is filtered out, so a tree whose ignored files never stop changing (build
output, the index's own cache) would never have reported ready.

`ready` queues one full rescan of the root. Nothing was watching before that moment - not
while the daemon was down, not during a cold build, not while the watches were registered -
and the rescan is what finds those edits. A watcher rebuild that arrives while the root's
first load or build is still running waits for it instead of being skipped.

A cold request for a root that has a compatible stored index is answered from that index as
it is, without first bringing it up to date: the up-to-date generation follows from that
rescan, beside the one being served. On the zenit workspace this took a cold `dupes --kind
architectural` from 58 s (past the push hook's 60 s limit) to the time of loading the
stored index; since 2026-12-22 that command reads the graph alone, and the index is loaded
after its answer, for the watcher that keeps the graph current. A daemon without watching
(`watch=False`) keeps building first, since nothing else would ever catch its index up.

Events have a 500 ms debounce, but the callback only records paths and returns.
Rebuilding waits for two seconds of relevant-event quiet, checked again after waiting
for the daemon-wide construction slot. Each root owns one job and at most 4096
deduplicated paths; overflow becomes a full-rescan bit. Eviction discards pending
work and historical root metadata. The resulting set of paths is what the
rebuild works from: `write_index(previous=..., changed_paths=...)` re-chunks
and re-embeds exactly those files and reuses every other file's chunks, vectors and
postings from the previous index, without walking the tree at all. The same set is
handed to `build_graph(changed_paths=...)`, where it replaces two walks: the source
walk and the `**/build/zemble/*.jsonl` discovery of the graph's facts files. The
watcher can stand in for the second because its ignore rules always admit a facts
file by name, whatever `.gitignore` says about the `build/` directory it lives in.
The full walk is still what a cold build, the rescan after `ready` and the CLI's cache
validation use: a walk discovers changes, a watcher reports them, and only a reported set
may skip the discovery.

A named path is still judged the way the walk judges one - extension, `.gitignore`,
readability - so a watcher that over-reports cannot get a file into the index that a
build would have skipped. The reverse is a real obligation on the caller: whatever the
change set does not name is assumed unchanged.

A change set that moves nothing the index holds - a facts file, build output, a file
touched without its modification time moving - keeps the served generation as it is:
the named paths are judged first and nothing is written. Every other successful rebuild
is published and reloaded as mapped columns before the swap. One line per rebuild logs
the file counts and milliseconds, including persistence.

The `graph_ms` on that line is the whole symbol-graph refresh. On the javaweb
workspace it is around 0.6 s for a template edit, 0.9 s for a Java one and 2.4 s when
that edit renames a method other files call; the numbers per edit shape, and what
they were before, are in [the symbol graph doc](graph.md).

### Rebuilding beside the index that is being served

A rebuild never writes into the index answering queries. It builds a new one next to it
and the swap is a single dict write on the event loop, so an in-flight search keeps
reading the object it started with and a search that arrives mid-rebuild is answered by
the index from before it. Index loads and rebuilds share one construction slot (`_load_lock`);
graph construction has its own, and holds the index slot only while it lowers the data limit and
starts its worker, so no index load waits out a graph build. Memory-intensive requests use
bounded concurrent read slots, and warm search does not take the construction lock.

Every build lane - a cold build, a stale cache brought up to date, a clone, a watcher
rebuild - is `ZembleIndex.build`: `write_index` streams the next generation into a
staging folder beside the variant, `generation.publish` renames it into place file by
file (metadata last, under the variant's `index.lock`), and the result is loaded mapped.
A process that has the old generation mapped keeps reading its inodes; a load opening
the variant waits on the lock rather than mixing two generations.

Nothing is held whole while writing:

| Store | How the next generation gets it |
| --- | --- |
| Chunks | Each new file's chunks are appended as they are chunked; a reused file's rows are copied byte for byte from the mapped store. |
| BM25 | New documents' postings are kept as three flat integers each; reused documents are carried by row and merged term by term in blocks of 2^20 postings. |
| Symbols | New chunks are scanned; reused chunks keep the names their previous generation found. |
| Vectors | The matrix's header is padded to 4 KiB so every 1024-wide row is a filesystem block; reused rows are copied file to file with `copy_file_range`, which btrfs and xfs answer by sharing the blocks (elsewhere it is an in-kernel copy, and a matrix that is not one whole mapped file is copied through memory). Fresh rows are embedded in batches of 2048 after the bill guard has judged all of them at once. |

Unchanged files arrive in the previous generation's order, so their rows are copied as a
few long runs rather than one call per file. A one-file rebuild of the zenit workspace
takes 1.4-1.9 s, against 4.5 s before; on btrfs it writes the changed rows and the text
stores, not another 730 MB of vectors.

What stays in memory is what is new plus a few integers per chunk. On the 177k-chunk
workspace a rebuild for one edited file peaks at ~170 MiB of private memory and a
build from nothing at ~280 MiB. Carried-over postings come first within a term, which no
score can see because each document appears once; identity with a from-scratch build is
asserted in `tests/index/test_bm25.py`.

### A clone's first build

A root with no index of its own borrows from a sibling checkout: another cached root
whose git `origin` is the same and which sits at the same path inside its repository,
the most recently built compatible one (`cache.seed_for_incremental`). A file is reused
when the sibling's index still describes it and its bytes match ours, and its capsule
names it the same way - a capsule names a file `<repository folder>/<path>`, so files of
nested repositories (`zenit/`, `hawkeye/`) match across checkouts while top-level files of
a checkout in another folder are chunked anew. Reused rows record the clone's own
modification times, so its next build is an ordinary incremental one.

Seeding `zenit-workspace-gptb` from the main workspace reused 116,744 of 170,210 chunks
(the rest: 2,097 files the clone changed, 519 top-level files, 68 new ones) and took
268 s against 685 s alone. Its text is identical to a build alone; borrowed vectors are
the sibling's copies of the same texts, which can differ from the embedding server's in
the last float digits (cosine 0.9996 at worst) when the two were bought separately. On
btrfs the borrowed vector rows share the sibling's blocks once its matrix is in the
block-aligned layout any rebuild writes.

### Lanes: worktrees of an indexed workspace

A lane is a folder whose checkouts are linked worktrees (`git worktree add`) of an indexed
workspace's checkouts at the same relative paths; the lane root itself need not be a
repository. It is answered as an overlay of the base's index, never indexed again; see
`docs/lanes.md`. An overlay takes no `ZEMBLE_DAEMON_MAX_INDEXES` slot, costs its delta in
memory, is re-planned when its lane or its base moves, and is evicted with its base. A lane's
symbol graph is an overlay too: a small store of the lane's own rows over its base's graph,
rebuilt in the background on the lane's next graph question once its base moved; until it is
published, the base's graph answers for the lane. A lane parked inside its base
(`<workspace>/lanes/<name>`) is never walked, watched or indexed as part of the base.

### On demand, and only on demand

The daemon is started by a zemble command that needs it, never at login, never by a
timer or a unit file. It exits by itself after `ZEMBLE_DAEMON_IDLE_MINUTES` without a
request (default 30; `0` never exits), and `zemble daemon stop` ends it immediately.

## Locations and settings

| Thing | Where |
| --- | --- |
| Socket | `$XDG_RUNTIME_DIR/zemble/daemon.sock` when that directory exists, else the zemble cache folder (`~/.cache/zemble/daemon.sock`). Overridden by `ZEMBLE_DAEMON_SOCKET`, or `ZEMBLE_DAEMON_DIR` for the whole directory. |
| Pidfile | `daemon.sock.pid`, beside the socket. |
| Lock | `daemon.sock.lock`, beside the socket: a `flock` held for the daemon's lifetime, so two daemons can never own one socket. |
| Log | `~/.cache/zemble/daemon.log` (the resolved cache folder), appended by detached daemons. |

A detached daemon is spawned with `--log-file`, which points its logging at that path
through a `RotatingFileHandler`: `LOG_MAX_BYTES` (4 MB) per file, `LOG_BACKUP_COUNT` (3)
backups kept as `daemon.log.1` .. `daemon.log.3`, so the log costs at most 16 MB no matter
how long the daemon lives. Both constants are declared in `daemon/protocol.py` beside the
other daemon defaults. A foreground `zemble daemon run` still logs to stderr. The child's
raw stdout/stderr are pointed at the same file so a crash before logging is configured is
still recorded; that inherited descriptor follows the inode across a rotation, so such
output can end up in a backup.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ZEMBLE_DAEMON=0` | unset | Never use or start a daemon in this process. |
| `ZEMBLE_DAEMON_MAX_INDEXES` | 4 | Resident roots before LRU eviction; content variants of one root share a resident index. |
| `ZEMBLE_DAEMON_MAX_RSS_MB` | min(15% of MemTotal, 4096) MiB | Serving-process private memory (`VmData`) budget and `RLIMIT_DATA` backstop; mapped index files are not counted. |
| `ZEMBLE_DAEMON_TOTAL_MEMORY_MB` | 4096 MiB | Aggregate parent/graph-worker private-memory ceiling. |
| `ZEMBLE_GRAPH_BUILD_MEMORY_MB` | 2048 MiB | Construction cap, narrowed by aggregate headroom. |
| `ZEMBLE_DAEMON_READ_SLOTS` | 4 | Concurrent immutable read tasks. |
| `ZEMBLE_DAEMON_QUEUE_LIMIT` | 32 | Waiting-room capacity; excess requests receive retry information. |
| `ZEMBLE_DAEMON_IDLE_MINUTES` | 30 | Idle shutdown delay; `0` never exits. |
| `ZEMBLE_DAEMON_DIR` / `ZEMBLE_DAEMON_SOCKET` | unset | Move the runtime directory or the socket itself (tests use this). |
| `ZEMBLE_QUERY_WAIT_SECONDS` | 180 | How long one query waits for a busy daemon in all, before it reports the wait. |
| `ZEMBLE_DAEMON_PRUNE_HOURS` | 6 | Hours between the daemon's own prunes of the caches of roots that are gone (first one 2 min after start), and of what dead builds left (scratch databases, staging folders, temp files whose writer is gone: at start too); `0` disables. |
| `ZEMBLE_DAEMON_REFERENCED_HOURS` | 6 | Hours between the daemon's checks whether its saved indexes' text hashes are due for their daily report to the embedding server (`docs/embed-server.md`; first one a random 1 min to half the idle limit after start (10 to 60 min without an idle exit), holding the idle exit until it has run, skipped while a hand-run report holds the lock, never during a rebuild, each family once a day); `0` disables. |

A socket with a dead owner is detected (connect fails, pidfile pid is gone) and
removed before a new daemon starts; a pidfile owned by a live process is left alone,
so a daemon that is still starting is never pulled out from under itself.

The daemon outlives the process that started it, so it does not keep that process's proxy
settings: at startup it drops every `*_proxy` variable (any case, urllib's own rule) before
reading the user env file (`~/.config/zemble/env`). An agent session's per-session proxy
would otherwise die with the session and leave every embedding request refused. A proxy the
daemon really needs goes in the env file. Every embedding request reads the proxy
variables at the moment it is made, and a connection that fails through a proxy names that
proxy in its error, so a dead proxy never reads as a dead server.

## Fallback rules: a query never fails

A zemble query always ends in an answer. The client (`client.answer`) asks the daemon until
it answers, and hands a request the daemon cannot answer to the calling process, for that
request only. A deliberate refusal is still the answer, never retried or answered here.

- `zemble search`, `find-related`, `stats`, `graph *`, `explain`, `outline` and `signatures`
  go through the client by default, as do their MCP tools.
- If the socket is absent or dead, the client spawns `python -m zemble.daemon run`
  detached (new session, stdio to the log) and waits up to 10 s for it to answer. A daemon that
  holds the lock without listening is waited out first, up to `STOP_RELEASE_SECONDS`: one still
  starting is then used, one still stopping is replaced once it released the lock.
- **Busy is waited out, within a bound.** A full waiting room, an expired request deadline,
  memory that running work holds (`MemoryBusy`) or a graph construction still pending answer
  `busy` with `retry_after_ms`, and the client asks again, from 0.25 s doubling to 5 s between
  tries, for up to `ZEMBLE_QUERY_WAIT_SECONDS` (180 s) in all; then it reports `QueryTimedOut`
  naming what the daemon was busy with. Shared cold construction continues meanwhile, so the
  next query joins it.
- **What the daemon cannot answer is answered here.** A read the daemon outgrew
  (`outgrown`), a daemon still unreachable after three tries (startup failure, disconnect,
  timeout), a command that fails twice, a malformed reply, and a process that may not use a
  daemon (`ZEMBLE_DAEMON=0`) become `AnswerHere`: the MCP tool or CLI command answers that
  request in its own process (`client.answer_here`, scoped to the one tool call by
  `client.request_scope`). The index it loads for that is borrowed, evicted from the
  client's cache once loaded, so the client never keeps what the daemon owns
  ([client-routing.md](client-routing.md)). The CLI says so on stderr.
- **A refusal is not an outage.** A deliberate, deterministic "no" - a root too broad or
  holding more source than one build may chunk (`ScopeRefused`) and a bill over the budget
  (`EmbeddingBudgetExceeded`) - is answered as `{"ok": false, "kind": "refused", "error": ...}`
  and raises `CommandRefused` in the client, which callers surface: answering it here would
  refuse identically, or repeat a full paid build to reproduce the same no. `ErrorKind` in
  `protocol.py` is the one home for that vocabulary; an unknown kind from a newer daemon is
  read as `failed`, asked again, then answered here. The daemon logs the refusal's own text,
  and each refusal carries the environment variable that would raise the ceiling it hit
  (`knob` in the root's `last_error`), declared once on the `Refused` base in
  `zemble/refusal.py`.
- **Memory is never a refusal.** Work that does not fit under the lower of the budget and the
  current `RLIMIT_DATA` (lowered while a graph construction runs to what the construction
  budget leaves of the total, 2048 MiB by default, never under 512 or its own use plus 192)
  evicts idle indexes first. When it still does not fit, it is `busy` while a rebuild, a load,
  a graph job or another request holds memory that will be freed, and `outgrown` when nothing
  will, as `health` can be (209 MiB of symbols and edge tallies on javaweb, 642 MiB on the
  zenit workspace; `zemble.health.collect.read_estimate_mb` sizes it from the row counts). A
  `MemoryError` inside a request is `outgrown` too, and so is a graph construction that has no
  512 MiB beside what the daemon serves once idle indexes are evicted.
- `--no-daemon` deliberately permits local indexes, kept in the local cache. MCP accepts it in
  either `zemble --no-daemon` or `zemble mcp --no-daemon` form; local model loading is lazy.
  `--embedder`, `--reranker`, `--intent` and confirmation cannot implicitly select local
  execution: unsupported overrides require the opt-out.
- New callers send `accepts_busy: true`. Legacy callers receive the known `refused`
  error kind for busy replies, with retry text, because old index clients would
  otherwise treat an unknown `busy` kind as permission to fall back.
- A request blocks until its index is ready; the first request after a start may still
  be a cold build. `zemble nib-provider` asks the daemon to load nib's project as it starts,
  so that build starts with the session. `zemble daemon status` shows a build in progress.

## Measured

Current memory measurements and effective defaults are documented in
[the memory report](daemon-memory.md). The latency measurements below are historical.

Workspace `/home/skerit/projects/javaweb`, 6,430 files, 73,957 chunks, `potion-code-16M-v2`,
query `EventDelegationPlanner`, `-k 3 --max-snippet-lines 0`. Wall time is process start
to output, five consecutive runs each.

| Run | `--no-daemon` | through the daemon |
| --- | ---: | ---: |
| 1 | 1.48 s | 0.58 s |
| 2 | 1.58 s | 0.56 s |
| 3 | 1.52 s | 0.57 s |
| 4 | 1.50 s | 0.58 s |
| 5 | 1.57 s | 0.59 s |
| median | **1.52 s** | **0.58 s** |

- `zemble daemon start`: 0.60 s. The first query after that (index load from disk into
  the daemon): 10.97 s, paid once instead of once per invocation.
- Daemon-side round trip, measured on the socket itself: 315-390 ms. The rest of the
  0.58 s is the client's own interpreter start and imports, which no daemon can remove.
- RSS with the workspace index resident: **293.8 MB**. After one incremental rebuild
  and the write-back: **700.3 MB** (the rebuild copies the vector matrix and the
  write-back builds the columns to write; Python does not return that to the OS). The
  write-back no longer materializes a dictionary per document, but the copy stands.

### One-file edit

`touch` on one Java file in the workspace (84,091 chunks, 7,251 files, 102,375 graph
symbols, `potion-code-16M-v2`), measured through `Daemon._on_change` with a query loop
running against the same root throughout. Two runs of each, both starting from a valid
on-disk cache.

| Phase | Before | After |
| --- | ---: | ---: |
| Index rebuild, first one after a cold load | 4,585 / 5,395 ms | 1,473 / 809 ms |
| Index rebuild, steady state | (same, every time) | **247 ms** |
| Longest query answered while that rebuild ran | 4,606 / 5,406 ms (blocked) | 797 / 707 ms (never blocked) |
| Median query while rebuilding | 22 / 39 ms | 21 / 15 ms |
| Symbol graph refresh | 47.4 / 55.4 s | 40.5 s (walk: 44.3 s) |
| Write-back of the whole index | 5,757 / 6,510 ms | 4,753 / 5,107 ms |
| ... of which the BM25 index | - | 547 ms |
| Warm query, no rebuild running | 9 / 21 ms | 11 / 10 ms |
| Cold load of the index into the daemon | 775 / 672 ms | 784 / 617 ms |

The first rebuild after a cold load is dearer than the ones after it because it pages the
memory-mapped vector matrix in; that is disk, not work. The steady-state number is three
consecutive rebuilds of the same root.

The graph numbers vary far too much run to run (the graph is a 1.9 GB sqlite database) for
the daemon-side pair to mean anything, so they come from six alternating isolated builds of
the same one-file edit: **44.3 s walking, 40.5 s from the change set**. The walk itself is
only 0.6 s of that. The other 40 s is the resolve pass - every symbol and every hierarchy
edge read back out of sqlite for one changed file - and it is what to attack next.

## Known limitations

- **A failed graph refresh is reported, never repaired mid-flight.** The graph jobs log it
  at WARNING with the worker's reason, the watcher's refresh at ERROR saying the graph is
  now STALE, and the daemon keeps serving the graph it has; the next build is what fixes
  it, and a store sqlite calls malformed is rebuilt from source there
  ([storage](graph.md#durability)).
- **A change set is trusted, not verified.** Only the paths the watcher reports are
  looked at, so an event the watcher never delivered leaves the index and the graph
  stale until something else touches that file. `zemble daemon restart` is the way back
  to a known-good state: the next request loads the index through a full walk, which
  rebuilds it when any file is newer than it or the set of files moved.
- **The symbol graph is still the slow half.** A one-file edit costs 1 to 8 s of graph
  refresh against the zenit workspace, by how common the names it moves are; the
  index is ready in a quarter of a second. The graph refresh does not block queries
  either, but it does compete with them for CPU. A pull is the expensive case: every edge
  writing a name whose declarations it changed is asked again, in one process (49 s for a
  lane of 255 changed files; [graph.md](graph.md#measured)), and a lookup naming nothing
  waits for it.
- **Symbol definitions are re-attached only when the rebuild is persisted.** The
  definition lookup is built at save time; between a rebuild and the next write-back
  (10 s throttle) a symbol query reranks with its own scan instead. Results are the
  same, the query is slower.
- **One embedder per daemon**, the environment default. `--embedder` requires explicit `--no-daemon`.
- **Staleness of a checkout that moved is reported, and replaced only by a newer client.** A daemon
  that finds itself stale keeps serving until a client of the newer revision replaces it (see
  "Which code is answering"). Staleness is judged from mtimes of the *.py files present at startup
  plus the HEAD revision, so a file added after the daemon started is only noticed through a moved
  revision, and a dirty edit at the same revision is never a reason to replace it.
- **Unix sockets only.** No Windows named-pipe transport; local client execution there
  requires explicit `--no-daemon`, not an automatic transport fallback.
