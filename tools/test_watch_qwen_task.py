import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import watch_qwen_task as watcher


class WatchTaskTests(unittest.TestCase):
    def test_completed_job_outputs_artifacts_without_prompt_or_diff(self):
        status = {"status": "completed", "worktree": "/tmp/tree", "stop_reason": None}
        result = {"diff_path": "/tmp/tree.diff", "diff": "private contents"}
        output = io.StringIO()
        with (
            patch.object(watcher.worker, "task_status", return_value=status),
            patch.object(watcher.worker, "task_result", return_value=result),
            patch.object(watcher.worker, "STATE_DIR", Path("/nonexistent")),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(watcher.watch_task("a" * 12, 2, 0.01), 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["diff_path"], "/tmp/tree.diff")
        self.assertNotIn("private contents", output.getvalue())

    def test_failed_and_invalid_jobs_return_different_exit_codes(self):
        with (
            patch.object(
                watcher.worker,
                "task_status",
                return_value={"status": "failed", "worktree": None, "stop_reason": "check failed"},
            ),
            patch.object(watcher.worker, "task_result", return_value={"diff_path": None}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(watcher.watch_task("a" * 12, 2, 0.01), 1)
        with (
            patch.object(watcher.worker, "task_status", side_effect=ValueError("bad id")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(watcher.watch_task("bad", 2, 0.01), 2)

    def test_timeout(self):
        with (
            patch.object(watcher.worker, "task_status", return_value={"status": "running"}),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(watcher.watch_task("a" * 12, 0.001, 0.001), 2)


if __name__ == "__main__":
    unittest.main()
