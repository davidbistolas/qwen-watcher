"""Focused tests for claims, handoff, and recovery safeguards."""

import importlib.util
import json
import os
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = Path(__file__).with_name("qwen_worker_mcp.py")


class CoordinationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.previous = os.environ.get("QWEN_WORKER_STATE_DIR")
        os.environ["QWEN_WORKER_STATE_DIR"] = str(Path(self.temp.name) / "state")
        self.addCleanup(self.restore_environment)
        spec = importlib.util.spec_from_file_location("worker_under_test", SCRIPT)
        self.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.worker)
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo / "tracked.txt").write_text("tracked\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "tracked.txt"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(self.repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "initial",
            ],
            check=True,
        )

    def restore_environment(self):
        if self.previous is None:
            os.environ.pop("QWEN_WORKER_STATE_DIR", None)
        else:
            os.environ["QWEN_WORKER_STATE_DIR"] = self.previous

    def test_rejects_unsafe_paths_and_enforces_directory_scope(self):
        for path in ("", ".", "../outside", "/absolute", "a/../../b", "a\\b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.worker.validate_paths([path])
        self.assertTrue(self.worker.in_scope("apps/web/page.tsx", ["apps/web/"]))
        self.assertFalse(self.worker.in_scope("apps/web2/page.tsx", ["apps/web/"]))
        self.assertFalse(self.worker.in_scope("apps/web/page.tsx", ["apps/web"]))
        self.assertTrue(self.worker.scope_contains(["apps/web/"], ["apps/web/page.tsx"]))
        self.assertFalse(self.worker.scope_contains(["apps/web/file.ts"], ["apps/web/"]))

    def test_claim_conflicts_and_release_owner(self):
        a = self.worker.claim_work(str(self.repo), "codex", ["apps/web/"], "Build")
        self.assertTrue(a["ok"])
        b = self.worker.claim_work(str(self.repo), "claude", ["apps/web/page.tsx"], "Review")
        self.assertFalse(b["ok"])
        self.assertEqual(b["conflicts"][0]["owner"], "codex")
        c = self.worker.claim_work(str(self.repo), "claude", ["apps/web2/"], "Separate")
        self.assertTrue(c["ok"])
        with self.assertRaises(ValueError):
            self.worker.release_work(a["claim_id"], "claude")
        self.worker.release_work(a["claim_id"], "codex", "Done")
        self.assertEqual(len(self.worker.list_work(str(self.repo))), 1)

    def test_concurrent_claims_have_one_winner(self):
        def claim(owner):
            return self.worker.claim_work(str(self.repo), owner, ["same.txt"], "One owner")

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(claim, ["codex", "claude"]))
        self.assertEqual(sum(result["ok"] for result in results), 1)
        self.assertEqual(len(self.worker.list_work(str(self.repo))), 1)

    def test_linked_worktrees_share_claims(self):
        linked = Path(self.temp.name) / "linked"
        subprocess.run(
            ["git", "-C", str(self.repo), "worktree", "add", "--detach", "-q", str(linked)],
            check=True,
        )
        self.worker.claim_work(str(self.repo), "codex", ["tracked.txt"], "Review")
        self.assertFalse(
            self.worker.claim_work(str(linked), "claude", ["tracked.txt"], "Edit")["ok"]
        )

    def test_direct_and_watcher_prompts_are_distinct(self):
        task = {
            "allowed_paths": json.dumps(["tracked.txt"]),
            "prompt": self.worker.WATCHER_MANAGED_BOARD + "\nComplete story text.",
        }
        prompt = self.worker.build_worker_prompt(task)
        self.assertIn("Do not access Vikunja", prompt)
        self.assertIn("Complete story text.", prompt)
        self.assertNotIn("move it from Backlog", prompt)
        task["prompt"] = "A direct task."
        self.assertNotIn("Do not access Vikunja", self.worker.build_worker_prompt(task))

    def test_rejects_dirty_source_and_invalid_task_ids(self):
        (self.repo / "untracked.txt").write_text("do not disturb")
        with self.assertRaisesRegex(ValueError, "source worktree has changes"):
            self.worker.start_task(str(self.repo), "Task", ["tracked.txt"])
        for task_id in ("../../etc/passwd", "", "a" * 13):
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                self.worker.task_result(task_id)

    def test_dead_worker_is_failed_and_releases_its_claim(self):
        task_id = "a" * 12
        project, repo = self.worker.project_identity(str(self.repo))
        with self.worker.database() as db:
            db.execute("BEGIN IMMEDIATE")
            claim_id, conflicts = self.worker._reserve_claim(
                db,
                project,
                repo,
                "qwen:" + task_id,
                ["tracked.txt"],
                "Task",
                None,
                60,
                task_id=task_id,
            )
            self.assertIsNotNone(claim_id)
            self.assertEqual(conflicts, [])
            db.execute(
                """INSERT INTO tasks (id,repo,base_sha,prompt,allowed_paths,checks,
                       max_seconds,max_tool_calls,status,created,worker_pid)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    task_id,
                    repo,
                    "unused",
                    "task",
                    '["tracked.txt"]',
                    "[]",
                    60,
                    10,
                    "running",
                    time.time(),
                    99999999,
                ),
            )
        status = self.worker.task_status(task_id)
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["stop_reason"], "worker process stopped unexpectedly")
        self.assertEqual(self.worker.list_work(str(self.repo)), [])
        self.assertTrue(
            self.worker.claim_work(str(self.repo), "codex", ["tracked.txt"], "Retry")["ok"]
        )


if __name__ == "__main__":
    unittest.main()
