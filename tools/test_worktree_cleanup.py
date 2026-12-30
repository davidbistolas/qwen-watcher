"""Exercise cleanup against disposable repositories and real Git worktrees."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qwen_worker_mcp as worker
import worktree_cleanup as cleanup


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-b", "release")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        (self.repo / "file.txt").write_text("before\n")
        (self.repo / ".gitignore").write_text("node_modules/\ncoverage/\n.env\n")
        self.git("add", ".")
        self.git("commit", "-m", "base")
        self.base = self.git("rev-parse", "HEAD").strip()
        self.git("remote", "add", "origin", str(self.root / "unused"))
        self.git("config", "branch.release.remote", "origin")
        self.git("config", "branch.release.merge", "refs/heads/release")
        self.state_dir = self.root / "state"
        self.worker_state = patch.object(worker, "STATE_DIR", self.state_dir)
        self.worker_state.start()
        self.addCleanup(self.worker_state.stop)
        self.job = "abcdef123456"
        self.tree = self.state_dir / "worktrees" / self.job
        self.tree.parent.mkdir(parents=True)
        self.git("worktree", "add", "--detach", str(self.tree), self.base)
        (self.tree / "file.txt").write_text("after\n")
        self.artifacts = self.state_dir / self.job
        self.artifacts.mkdir()
        files = worker._changed_files(self.tree)
        (self.artifacts / "changed-files.json").write_text(json.dumps(files))
        (self.artifacts / "changes.diff").write_text(worker._build_diff(self.tree, files))
        (self.artifacts / "checks.log").write_text("passed")
        with worker.database() as db:
            db.execute(
                "INSERT INTO tasks (id,repo,base_sha,prompt,allowed_paths,checks,max_seconds,max_tool_calls,status,created,worktree) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    self.job,
                    str(self.repo),
                    self.base,
                    "",
                    json.dumps(["file.txt"]),
                    "[]",
                    60,
                    10,
                    "completed",
                    0,
                    str(self.tree),
                ),
            )
        self.state = {"12": {"status": "completed", "job_id": self.job}}
        self.buckets = [{"title": "Completed", "tasks": [{"id": 12, "done": True}]}]
        (self.repo / "file.txt").write_text("after\n")
        self.git("add", "file.txt")
        self.git("commit", "-m", "merge job")
        self.git("update-ref", "refs/remotes/origin/release", "HEAD")

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.repo), *args], check=True, capture_output=True, text=True
        ).stdout

    def run_cleanup(self):
        cleanup.cleanup(self.repo, self.state, self.buckets)

    def test_accepted_merged_work_is_removed_and_artifacts_remain(self):
        (self.tree / "node_modules").mkdir()
        (self.tree / "node_modules" / "dependency").write_text("generated")
        self.run_cleanup()
        self.assertFalse(self.tree.exists())
        self.assertTrue((self.artifacts / "changes.diff").exists())
        self.assertTrue((self.artifacts / "checks.log").exists())
        self.assertIn("worktree_cleaned", self.state["12"])

    def test_staged_new_files_are_equivalent_to_saved_untracked_diff(self):
        (self.tree / "file.txt").write_text("before\n")
        (self.tree / "new.txt").write_text("new content\n")
        files = worker._changed_files(self.tree)
        (self.artifacts / "changed-files.json").write_text(json.dumps(files))
        (self.artifacts / "changes.diff").write_text(worker._build_diff(self.tree, files))
        with worker.database() as db:
            db.execute(
                "UPDATE tasks SET allowed_paths=? WHERE id=?", (json.dumps(["new.txt"]), self.job)
            )
        subprocess.run(["git", "-C", str(self.tree), "add", "new.txt"], check=True)
        (self.repo / "new.txt").write_text("new content\n")
        self.git("add", "new.txt")
        self.git("commit", "-m", "merge new file")
        self.git("update-ref", "refs/remotes/origin/release", "HEAD")
        self.run_cleanup()
        self.assertFalse(self.tree.exists())

    def test_another_running_job_blocks_cleanup(self):
        with worker.database() as db:
            db.execute(
                "INSERT INTO tasks (id,repo,base_sha,prompt,allowed_paths,checks,"
                "max_seconds,max_tool_calls,status,created) VALUES (?,?,?,?,?,?,?,?,?,?)",
                ("123456abcdef", str(self.repo), self.base, "", "[]", "[]", 60, 10, "running", 1),
            )
        self.run_cleanup()
        self.assertTrue(self.tree.exists())

    def test_claimed_worktree_is_retained(self):
        with patch.object(worker, "list_work", return_value=[{"worktree": str(self.tree)}]):
            self.run_cleanup()
        self.assertTrue(self.tree.exists())

    def test_each_unsafe_condition(self):
        for condition in (
            "review",
            "failed",
            "dirty",
            "ignored",
            "unmerged",
            "locked",
            "tampered",
            "active",
        ):
            with self.subTest(condition=condition):
                self.state["12"].pop("cleanup_checked", None)
                if condition == "review":
                    self.buckets[0]["tasks"][0]["done"] = False
                elif condition == "failed":
                    self.state["12"]["status"] = "failed"
                elif condition == "dirty":
                    (self.tree / "file.txt").write_text("later edits\n")
                elif condition == "ignored":
                    (self.tree / ".env").write_text("private")
                elif condition == "unmerged":
                    self.git("update-ref", "refs/remotes/origin/release", self.base)
                elif condition == "locked":
                    self.git("worktree", "lock", str(self.tree))
                elif condition == "tampered":
                    (self.artifacts / "changes.diff").write_text("tampered")
                elif condition == "active":
                    with worker.database() as db:
                        db.execute("UPDATE tasks SET status='running' WHERE id=?", (self.job,))
                self.run_cleanup()
                self.assertTrue(self.tree.exists())
                self.buckets[0]["tasks"][0]["done"] = True
                self.state["12"]["status"] = "completed"
                (self.tree / "file.txt").write_text("after\n")
                (self.tree / ".env").unlink(missing_ok=True)
                self.git("update-ref", "refs/remotes/origin/release", "HEAD")
                if condition == "locked":
                    self.git("worktree", "unlock", str(self.tree))
                (self.artifacts / "changes.diff").write_text(
                    worker._build_diff(self.tree, ["file.txt"])
                )
                with worker.database() as db:
                    db.execute("UPDATE tasks SET status='completed' WHERE id=?", (self.job,))


if __name__ == "__main__":
    unittest.main()
