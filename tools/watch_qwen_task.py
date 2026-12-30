"""Wait for a detached Qwen job and print its final artifact locations."""

import argparse
import json
import sys
import time

import qwen_worker_mcp as worker


def watch_task(task_id: str, timeout: float, interval: float) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            task = worker.task_status(task_id)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if task["status"] in ("completed", "failed", "cancelled"):
            result = worker.task_result(task_id)
            checks = worker.STATE_DIR / task_id / "checks.log"
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "status": task["status"],
                        "worktree": task["worktree"],
                        "reason": task["stop_reason"],
                        "diff_path": result["diff_path"],
                        "checks_path": str(checks) if checks.exists() else None,
                    }
                )
            )
            return 0 if task["status"] == "completed" else 1
        time.sleep(interval)
    print("Timed out waiting for the job.", file=sys.stderr)
    return 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if args.timeout <= 0 or args.interval <= 0:
        parser.error("timeout and interval must be positive")
    raise SystemExit(watch_task(args.task_id, args.timeout, args.interval))


if __name__ == "__main__":
    main()
