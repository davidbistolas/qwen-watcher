"""Conservatively remove accepted worker worktrees with changes on upstream."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import qwen_worker_mcp as worker

LOG = logging.getLogger("vikunja-ready")
RETRY_SECONDS = 900


def _run(repo: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, env=env, timeout=30, check=False
    )


def _same_changes(repo: Path, base: str, saved: str, current: str) -> bool:
    """Compare resulting Git trees, allowing reviewed new files to be staged."""
    with tempfile.TemporaryDirectory(prefix="qwen-cleanup-compare-") as directory:
        trees = []
        for name, diff in (("saved", saved), ("current", current)):
            env = os.environ.copy()
            env["GIT_INDEX_FILE"] = str(Path(directory) / f"{name}.index")
            patch = Path(directory) / f"{name}.diff"
            patch.write_text(diff)
            if _run(repo, "read-tree", base, env=env).returncode:
                return False
            if _run(repo, "apply", "--cached", "--binary", str(patch), env=env).returncode:
                return False
            result = _run(repo, "write-tree", env=env)
            if result.returncode:
                return False
            trees.append(result.stdout)
        return trees[0] == trees[1]


def _safe_candidate(repo: Path, job_id: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{12}", job_id):
        return None
    task = worker.row(job_id)
    tree = worker.STATE_DIR / "worktrees" / job_id
    if (
        task["status"] != "completed"
        or task["worktree"] != str(tree)
        or tree.is_symlink()
        or not tree.is_dir()
        or tree.resolve() != (worker.STATE_DIR.resolve() / "worktrees" / job_id)
        or worker.project_identity(task["repo"])[0] != worker.project_identity(str(repo))[0]
    ):
        return None
    listing = _run(repo, "worktree", "list", "--porcelain", "-z")
    if listing.returncode:
        return None
    entries = listing.stdout.decode().split("\0\0")
    entry = next((e for e in entries if e.split("\0")[0] == f"worktree {tree}"), "")
    if not entry or any(line.startswith(("locked", "prunable")) for line in entry.split("\0")):
        return None
    if worker.git(tree, "rev-parse", "HEAD").stdout.strip() != task["base_sha"]:
        return None
    allowed = worker.validate_paths(json.loads(task["allowed_paths"]))
    files = worker._changed_files(tree)
    artifacts = worker.STATE_DIR / job_id
    diff = (artifacts / "changes.diff").read_text()
    if (
        not files
        or files != json.loads((artifacts / "changed-files.json").read_text())
        or not diff
        or not _same_changes(repo, task["base_sha"], diff, worker._build_diff(tree, files))
        or any(not worker.in_scope(name, allowed) for name in files)
    ):
        return None
    # Dependency installations and coverage reports are disposable; retain any
    # worktree containing other ignored data (especially local configuration).
    ignored = worker.git(
        tree, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"
    ).stdout.split("\0")
    if any(
        path
        and (
            not path.endswith("/")
            or Path(path.rstrip("/")).name not in {"node_modules", "coverage"}
        )
        for path in ignored
    ):
        return None
    upstream = _run(repo, "rev-parse", "--verify", "@{upstream}^{commit}")
    if upstream.returncode:
        return None
    commit = upstream.stdout.decode().strip()
    if _run(repo, "merge-base", "--is-ancestor", task["base_sha"], commit).returncode:
        return None
    with tempfile.TemporaryDirectory(prefix="qwen-cleanup-index-") as directory:
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(Path(directory) / "index")
        if _run(repo, "read-tree", commit, env=env).returncode:
            return None
        if _run(
            repo,
            "apply",
            "--cached",
            "--reverse",
            "--check",
            str(artifacts / "changes.diff"),
            env=env,
        ).returncode:
            return None
    for claim in worker.list_work(str(repo), limit=1000):
        if claim.get("worktree") == str(tree) or claim.get("task_id") == job_id:
            return None
    return tree


def cleanup(repo: Path, state: dict[str, dict], buckets: list[dict]) -> None:
    """Remove at most one proven-safe worktree; preserve all job artifacts."""
    completed = {
        str(task["id"])
        for bucket in buckets
        if bucket.get("title") == "Completed"
        for task in bucket.get("tasks") or []
        if task.get("done") is True
    }
    now = time.time()
    for story_id, record in state.items():
        if (
            story_id not in completed
            or record.get("status") != "completed"
            or record.get("worktree_cleaned")
            or now - record.get("cleanup_checked", 0) < RETRY_SECONDS
        ):
            continue
        record["cleanup_checked"] = now
        job_id = record.get("job_id", "")
        try:
            tree = _safe_candidate(repo, job_id)
            if tree is None:
                continue
            # Avoid removing a tree while another worker job is active.
            with worker.database() as db:
                if db.execute(
                    "SELECT 1 FROM tasks WHERE status IN ('queued', 'running') LIMIT 1"
                ).fetchone():
                    return
            result = _run(repo, "worktree", "remove", "--force", "--", str(tree))
            if result.returncode:
                LOG.warning(
                    "worktree cleanup failed for job %s: %s",
                    job_id,
                    result.stderr.decode(errors="replace").strip(),
                )
                continue
            record["worktree_cleaned"] = now
            LOG.info("removed accepted, merged worktree for story %s job %s", story_id, job_id)
            return
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            sqlite3.Error,
            subprocess.SubprocessError,
            RuntimeError,
        ) as exc:
            LOG.warning("worktree cleanup skipped job %s: %s", job_id, exc)
