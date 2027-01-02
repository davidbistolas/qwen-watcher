# Qwen Watcher

Local, bounded OpenCode jobs with a Vikunja Ready-lane dispatcher. Jobs run in
separate detached Git worktrees, retain their diffs and check results, and use a
SQLite work board to coordinate file claims across linked worktrees.

## Recovery status

This repository was rebuilt after the previous local Strata directory was
removed. The Vikunja watcher and its tests were recovered from local session
records; the worker was reconstructed and is **not a byte-for-byte recovery** of
the original. Unit and integration tests and a disposable live-Qwen smoke test
have passed. The rebuilt watcher has been started on the original workstation;
its first live Vikunja dispatch still needs review.

The default state directory is deliberately separate from the old worker:
`~/.local/state/qwen-watcher-rebuild`. The original job history, worktrees and
logs remain under `~/.local/state/qwen-worker-mcp`; the workstation registrations
explicitly select that directory with `QWEN_WORKER_STATE_DIR`. Stop the old
watcher before switching an installation to shared state and prepare a rollback.
A copy of the historical database was tested separately. State files and model
prompts may be private and must never be committed.

## Install and test

Use Python 3.12 or newer, Git, OpenCode and a reachable local model. The pinned
requirements were verified with Python 3.14.6:

```sh
uv venv --python 3.14 .venv
uv pip sync --python .venv/bin/python requirements.lock
cd tools
../.venv/bin/python -m unittest discover -v
```

Run the MCP server with `../.venv/bin/python qwen_worker_mcp.py serve` from
`tools`, or use an absolute script path in the MCP client. `serve-readonly`
provides the inspection and coordination-read tools only. `watch_qwen_task.py`
waits for an existing job and prints its final artifact locations.

## Dispatch and coordination

The worker requires a clean source checkout and snapshots its current commit. It
claims the allowed paths, creates a detached worktree, runs OpenCode with a
bounded duration and tool-call limit, verifies changed paths and HEAD, then runs
the supplied checks. It keeps the worktree and review diff for a human reviewer;
it does not commit or merge the result. A trailing slash identifies a directory
claim; a path without one identifies an exact file. These checks help coordinate
trusted agents; they are not a security sandbox for untrusted code or prompts.

For a direct delegation, the orchestrator owns the story board. For a watcher
job, the watcher fetches the complete story and manages the board itself; the
worker tells Qwen not to access Vikunja or search for her file claim. For both
direct and watcher jobs, the worker removes `VIKUNJA_QWEN_TOKEN` and
`VIKUNJA_QWEN_TOKEN_FILE` from the OpenCode process environment and does not
read a token file for the model.
This is a workflow safeguard, not a sandbox: other credentials or access paths
must also be controlled. The watcher only starts Qwen-assigned Ready stories, one at a time, after checking
required commit ancestry and GPU temperature. It records the attempt, moves
successful jobs to Review and failed jobs to Blocked, and respects manual moves
to other lanes. Moving a failed or cancelled story back to Ready requests a new
attempt; completed attempts are not automatically retried.

During idle polls, the watcher may remove one worktree belonging to a completed
worker job only after its Vikunja story is marked done in Completed and its
captured changes are verifiably present on the checkout's tracked upstream
branch. It checks that the worktree still matches the saved diff and contains
no unexpected ignored files; dependency directories and coverage reports may
be removed with it. Failed, unreviewed, modified, locked and unverifiable
worktrees are retained. Job records, logs, checks and saved diffs are retained.
Only jobs still recorded in the watcher's state are eligible, so historical
worktrees may need separate review. The upstream tracking ref must be refreshed
by the normal Git workflow before newly merged changes can be recognized.

Each Qwen story needs a complete, self-contained description: expected
behavior, acceptance criteria, allowed paths, constraints and runnable checks.
Include exactly one execution block, for example:

```json
{
  "qwen_worker": {
    "allowed_paths": ["apps/example/src/"],
    "checks": ["pnpm --filter example test"],
    "required_commits": [],
    "max_seconds": 3600,
    "max_tool_calls": 160
  }
}
```

The directory slash is significant. Keep a story in Backlog until its required
changes are merged and present in the local checkout; then replace or append
`required_commits` with the actual 40-character merge SHAs before moving it to
Ready. The example is illustrative and does not prescribe a project's checks.
The watcher reads the story into the job prompt; Qwen does not update the board.

The watcher requires a Vikunja token with project access, task read, comments,
and bucket-move permissions. Keep the token in a restricted local file. Example:

```sh
.venv/bin/python tools/watch_vikunja_ready.py \
  --repo /path/to/clean/repository \
  --url http://localhost:3456 \
  --project 3 --view 16 \
  --token-file /path/to/restricted/vikunja.token
```

The watcher defaults to a 20-second poll and an 85°C GPU limit; it starts no job
when the GPU temperature is unavailable. `QWEN_WATCHER_NVIDIA_SMI` may point to
an alternative `nvidia-smi` binary. `QWEN_WORKER_OPENCODE` and
`QWEN_WORKER_OPENCODE_CONFIG` select the OpenCode executable and configuration.
`QWEN_WORKER_STATE_DIR` selects the worker state directory. Never pass secrets in
story text, prompts, command arguments, or Git-tracked configuration.
