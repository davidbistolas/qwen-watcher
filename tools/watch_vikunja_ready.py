"""Dispatch Qwen-assigned Vikunja Ready stories to the existing coding worker."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import subprocess
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import qwen_worker_mcp as worker
import worktree_cleanup

LOG = logging.getLogger("vikunja-ready")
ACTIVE = {"reserved", "queued", "running"}
TERMINAL = {"completed", "failed", "cancelled"}


class CodeBlocks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_pre = False
        self.in_code = False
        self.blocks: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "pre":
            self.in_pre = True
        elif tag == "code" and self.in_pre:
            self.in_code = True
            self.parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "code" and self.in_code:
            self.blocks.append("".join(self.parts))
            self.in_code = False
        elif tag == "pre":
            self.in_pre = False

    def handle_data(self, data: str) -> None:
        if self.in_code:
            self.parts.append(data)


def dispatch_spec(description: str) -> dict:
    parser = CodeBlocks()
    parser.feed(description)
    blocks = parser.blocks or re.findall(
        r"^```[^\r\n]*\r?\n(.*?)^```[ \t]*\r?$", description, re.S | re.M
    )
    specs = []
    for block in blocks:
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "qwen_worker" in parsed:
            specs.append(parsed["qwen_worker"])
    if len(specs) != 1 or not isinstance(specs[0], dict):
        raise ValueError("story needs exactly one qwen_worker JSON code block")
    spec = specs[0]
    raw_paths = spec.get("allowed_paths")
    if not isinstance(raw_paths, list) or any(not isinstance(path, str) for path in raw_paths):
        raise ValueError("qwen_worker.allowed_paths must be a list of paths")
    paths = worker.validate_paths(raw_paths)
    checks = spec.get("checks")
    if (
        not isinstance(checks, list)
        or not checks
        or any(
            not isinstance(command, str) or not command.strip() or len(command) > 500
            for command in checks
        )
    ):
        raise ValueError("qwen_worker.checks must be a nonempty list of commands")
    commits = spec.get("required_commits", [])
    if not isinstance(commits, list) or any(
        not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit)
        for commit in commits
    ):
        raise ValueError("qwen_worker.required_commits must contain full commit SHAs")
    max_seconds = spec.get("max_seconds", 3600)
    max_tool_calls = spec.get("max_tool_calls", 160)
    if not isinstance(max_seconds, int) or not 30 <= max_seconds <= 7200:
        raise ValueError("max_seconds must be 30–7200")
    if not isinstance(max_tool_calls, int) or not 1 <= max_tool_calls <= 1000:
        raise ValueError("max_tool_calls must be 1–1000")
    return {
        "allowed_paths": paths,
        "checks": checks,
        "required_commits": commits,
        "max_seconds": max_seconds,
        "max_tool_calls": max_tool_calls,
    }


def read_state(path: Path) -> dict[str, dict]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def write_state(path: Path, state: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(temporary, path)


class Board:
    def __init__(self, url: str, token_file: Path, project: int, view: int) -> None:
        self.url = url.rstrip("/")
        self.token_file = token_file
        self.project = project
        self.view = view

    def request(self, method: str, path: str, payload: dict | None = None) -> dict:
        token = self.token_file.read_text().strip()
        if not token:
            raise ValueError("Vikunja token file is empty")
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(
            f"{self.url}/api/v2{path}",
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=15) as response:
            body = response.read()
        return json.loads(body) if body else {}

    def buckets(self) -> list[dict]:
        result = self.request("GET", f"/projects/{self.project}/views/{self.view}/buckets/tasks")
        return result["items"]

    def story(self, story_id: int) -> dict:
        return self.request("GET", f"/tasks/{story_id}?format=markdown")

    def move(self, story_id: int, bucket_id: int) -> None:
        self.request(
            "PUT",
            f"/projects/{self.project}/views/{self.view}/buckets/{bucket_id}/tasks",
            {"task_id": story_id},
        )

    def comment(self, story_id: int, message: str) -> None:
        self.request("POST", f"/tasks/{story_id}/comments", {"comment": message})


def gpu_temperature() -> int | None:
    try:
        result = subprocess.run(
            [
                os.environ.get("QWEN_WATCHER_NVIDIA_SMI", "/mnt/c/Windows/System32/nvidia-smi.exe"),
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return max(int(line.strip()) for line in result.stdout.splitlines() if line.strip())
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def prerequisites_present(repo: Path, commits: list[str]) -> bool:
    return all(
        subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
        for commit in commits
    )


def notify_started(
    board: Board,
    story_id: int,
    job_id: str,
    record: dict,
    current_bucket: int | None,
    lanes: dict[str, int],
) -> None:
    if record.get("started_notified"):
        return
    try:
        if current_bucket == lanes["Ready For Development"]:
            board.move(story_id, lanes["In Progress"])
        elif current_bucket != lanes["In Progress"]:
            return
        board.comment(story_id, f"Watcher started Qwen worker job {job_id}.")
        record["started_notified"] = True
    except (HTTPError, URLError, OSError) as exc:
        LOG.warning("could not update starting story %s; will retry: %s", story_id, exc)


def lane_ids(buckets: list[dict]) -> dict[str, int]:
    result = {bucket["title"]: bucket["id"] for bucket in buckets}
    for name in ("Ready For Development", "In Progress", "Review", "Blocked"):
        if name not in result:
            raise ValueError(f"missing Vikunja bucket: {name}")
    return result


def reconcile(
    board: Board,
    state: dict[str, dict],
    buckets: list[dict],
    lanes: dict[str, int],
    temperature: int | None,
    limit: int,
) -> bool:
    """Return true while a job is active or a terminal transition was handled."""
    handled_terminal = False
    for story_key, record in state.items():
        if record["status"] not in ACTIVE:
            continue
        if record["status"] == "reserved":
            LOG.error("story %s was reserved without a job; manual review required", story_key)
            continue
        job_id = record["job_id"]
        result = worker.task_status(job_id)
        current_bucket = next(
            (
                bucket["id"]
                for bucket in buckets
                if any(task["id"] == int(story_key) for task in bucket.get("tasks") or [])
            ),
            None,
        )
        if result["status"] in TERMINAL:
            handled_terminal = True
            record["status"] = result["status"]
            record["finished"] = time.time()
            if result["status"] == "completed":
                board.comment(
                    int(story_key),
                    f"Worker checks passed. Job {job_id}; review diff at {result['worktree']}.",
                )
                if current_bucket in (lanes["Ready For Development"], lanes["In Progress"]):
                    board.move(int(story_key), lanes["Review"])
            else:
                reason = result.get("stop_reason") or result.get("error") or result["status"]
                board.comment(
                    int(story_key),
                    f"Worker job {job_id} {result['status']}: {reason}. Review the worktree before retrying.",
                )
                if current_bucket in (lanes["Ready For Development"], lanes["In Progress"]):
                    board.move(int(story_key), lanes["Blocked"])
            LOG.info("story %s job %s: %s", story_key, job_id, result["status"])
            continue
        notify_started(board, int(story_key), job_id, record, current_bucket, lanes)
        if temperature is None or temperature >= limit:
            worker.cancel_task(job_id)
            LOG.error("cancelled job %s: GPU temperature %s (limit %s)", job_id, temperature, limit)
        return True

    return handled_terminal


def poll(board: Board, repo: Path, state_path: Path, limit: int) -> None:
    state = read_state(state_path)
    buckets = board.buckets()
    lanes = lane_ids(buckets)
    temperature = gpu_temperature()
    active = reconcile(board, state, buckets, lanes, temperature, limit)
    write_state(state_path, state)
    if active or any(record["status"] == "reserved" for record in state.values()):
        return
    if any(task["status"] in {"queued", "running"} for task in worker.list_tasks(limit=100)):
        return
    worktree_cleanup.cleanup(repo, state, buckets)
    write_state(state_path, state)
    if temperature is None or temperature >= limit:
        LOG.warning("not starting a job: GPU temperature %s (limit %s)", temperature, limit)
        return
    ready = next(bucket for bucket in buckets if bucket["id"] == lanes["Ready For Development"])
    for story in ready.get("tasks") or []:
        story_id = story["id"]
        key = str(story_id)
        if story.get("done"):
            continue
        if key in state:
            if state[key].get("status") in {"failed", "cancelled", "blocked"}:
                LOG.info(
                    "story %s returned to Ready; retrying its prior unsuccessful dispatch", story_id
                )
                del state[key]
            else:
                continue
        if not any(
            person.get("username", "").lower() == "bot-qwen"
            for person in story.get("assignees") or []
        ):
            continue
        try:
            full_story = board.story(story_id)
            description = full_story.get("description") or ""
            spec = dispatch_spec(description)
            if not prerequisites_present(repo, spec["required_commits"]):
                raise ValueError("required merge commit is not an ancestor of local HEAD")
            state[key] = {"status": "reserved", "created": time.time()}
            write_state(state_path, state)
            prompt = (
                worker.WATCHER_MANAGED_BOARD + "\n"
                "Follow AGENTS.md and .qwen/qwen.md. The harness runs the listed "
                "checks after your turn. Work from the complete story below; report "
                "your result or blocker in your final response.\n\n"
                f"Story: {full_story.get('title', '')}\n\n{description}"
            )
            started = worker.start_task(
                str(repo),
                prompt,
                spec["allowed_paths"],
                spec["checks"],
                spec["max_seconds"],
                spec["max_tool_calls"],
            )
            state[key] = {
                "status": "queued",
                "job_id": started["task_id"],
                "created": state[key]["created"],
            }
            write_state(state_path, state)
            notify_started(
                board,
                story_id,
                started["task_id"],
                state[key],
                lanes["Ready For Development"],
                lanes,
            )
            write_state(state_path, state)
            LOG.info("queued story %s as job %s", story_id, started["task_id"])
        except (ValueError, OSError) as exc:
            state[key] = {"status": "blocked", "reason": str(exc), "created": time.time()}
            write_state(state_path, state)
            board.comment(story_id, f"Watcher could not start this story: {exc}")
            board.move(story_id, lanes["Blocked"])
            LOG.error("blocked story %s: %s", story_id, exc)
        break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:3456")
    parser.add_argument("--project", type=int, default=3)
    parser.add_argument("--view", type=int, default=16)
    parser.add_argument(
        "--token-file", type=Path, default=Path("/mnt/c/vikunja/secrets/qwen.token")
    )
    parser.add_argument("--state-file", type=Path, default=worker.STATE_DIR / "vikunja-ready.json")
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--temperature-limit", type=int, default=85)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    log_path = args.state_file.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
    )
    repo = args.repo.resolve()
    if not (repo / ".git").exists():
        parser.error("--repo must be a Git worktree")
    board = Board(args.url, args.token_file, args.project, args.view)
    lock_path = args.state_file.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another watcher is already running")
        while True:
            try:
                poll(board, repo, args.state_file, args.temperature_limit)
            except (HTTPError, URLError, OSError, ValueError, KeyError) as exc:
                LOG.error("poll failed: %s", exc)
            if args.once:
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
