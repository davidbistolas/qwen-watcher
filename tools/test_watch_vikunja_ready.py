"""Behavior tests for the autonomous Vikunja dispatcher."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import watch_vikunja_ready as watcher


class FakeBoard:
    def __init__(self, ready_tasks: list[dict]) -> None:
        self.data = [
            {"id": 20, "title": "Ready For Development", "tasks": ready_tasks},
            {"id": 11, "title": "In Progress", "tasks": []},
            {"id": 18, "title": "Review", "tasks": []},
            {"id": 14, "title": "Blocked", "tasks": []},
        ]
        self.comments: list[tuple[int, str]] = []
        self.moves: list[tuple[int, int]] = []

    def buckets(self) -> list[dict]:
        return self.data

    def story(self, story_id: int) -> dict:
        return next(
            task for bucket in self.data for task in bucket["tasks"] if task["id"] == story_id
        )

    def comment(self, story_id: int, message: str) -> None:
        self.comments.append((story_id, message))

    def move(self, story_id: int, bucket_id: int) -> None:
        self.moves.append((story_id, bucket_id))


def story(story_id: int, assigned: bool = True, valid: bool = True) -> dict:
    description = (
        '<pre><code class="language-json">'
        '{"qwen_worker":{"allowed_paths":["apps/admin-web/src/app/"],'
        '"checks":["corepack pnpm --filter @doostuff/admin-web run test"]}}'
        "</code></pre>"
        if valid
        else "No execution block"
    )
    return {
        "id": story_id,
        "title": "Implement the specified component",
        "description": "Exact acceptance text.\n" + description,
        "done": False,
        "assignees": [{"username": "bot-Qwen"}] if assigned else [],
    }


class WatcherTests(unittest.TestCase):
    def test_spec_decodes_html_and_rejects_missing_scope(self) -> None:
        spec = watcher.dispatch_spec(story(5)["description"])
        self.assertEqual(spec["allowed_paths"], ["apps/admin-web/src/app/"])
        self.assertEqual(spec["max_seconds"], 3600)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            watcher.dispatch_spec("No worker block")

    def test_markdown_fenced_examples_do_not_hide_the_execution_block(self) -> None:
        description = (
            "Example:\n\n```tsx\nsetMode('register');\n```\n\n"
            '```json\n{"qwen_worker":{"allowed_paths":["src/file.ts"],'
            '"checks":["test command"]}}\n```\n\n'
            "Another example:\n\n```text\nhello\n```\n"
        )
        self.assertEqual(watcher.dispatch_spec(description)["allowed_paths"], ["src/file.ts"])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            watcher.dispatch_spec(description + description)

    def test_picks_only_assigned_ready_story_once(self) -> None:
        board = FakeBoard([story(1, assigned=False), story(2)])
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
                patch.object(watcher.worker, "task_status", return_value={"status": "running"}),
                patch.object(
                    watcher.worker, "start_task", return_value={"task_id": "job1"}
                ) as start,
            ):
                watcher.poll(board, Path(directory), state_path, 85)
                watcher.poll(board, Path(directory), state_path, 85)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(start.call_args.args[2], ["apps/admin-web/src/app/"])
        prompt = start.call_args.args[1]
        self.assertTrue(prompt.startswith(watcher.worker.WATCHER_MANAGED_BOARD))
        self.assertIn("Exact acceptance text.", prompt)
        self.assertIn("Implement the specified component", prompt)
        self.assertNotIn("Read Vikunja task", prompt)
        self.assertEqual(board.moves, [(2, 11)])
        self.assertEqual(board.comments[0][0], 2)

    def test_board_start_update_is_retried_without_starting_another_job(self) -> None:
        board = FakeBoard([story(7)])
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
                patch.object(watcher.worker, "task_status", return_value={"status": "running"}),
                patch.object(
                    watcher.worker, "start_task", return_value={"task_id": "job7"}
                ) as start,
                patch.object(board, "move", side_effect=[OSError("temporary"), None]) as move,
            ):
                watcher.poll(board, Path(directory), state_path, 85)
                self.assertFalse(watcher.read_state(state_path)["7"].get("started_notified", False))
                watcher.poll(board, Path(directory), state_path, 85)
                self.assertTrue(watcher.read_state(state_path)["7"]["started_notified"])
        self.assertEqual(start.call_count, 1)
        self.assertEqual(move.call_count, 2)

    def test_bad_story_is_blocked_without_starting(self) -> None:
        board = FakeBoard([story(3, valid=False)])
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
                patch.object(watcher.worker, "start_task") as start,
            ):
                watcher.poll(board, Path(directory), Path(directory) / "state.json", 85)
        start.assert_not_called()
        self.assertEqual(board.moves, [(3, 14)])

    def test_failed_job_moves_to_blocked(self) -> None:
        board = FakeBoard([])
        board.data[1]["tasks"] = [story(4)]
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            watcher.write_state(state_path, {"4": {"status": "running", "job_id": "job4"}})
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(
                    watcher.worker,
                    "task_status",
                    return_value={
                        "status": "failed",
                        "stop_reason": "check failed",
                        "error": None,
                    },
                ),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
            ):
                watcher.poll(board, Path(directory), state_path, 85)
            self.assertEqual(watcher.read_state(state_path)["4"]["status"], "failed")
        self.assertEqual(board.moves, [(4, 14)])

    def test_cancelled_job_does_not_override_a_manual_backlog_move(self) -> None:
        board = FakeBoard([])
        board.data.append({"id": 10, "title": "Backlog", "tasks": [story(8)]})
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            watcher.write_state(state_path, {"8": {"status": "running", "job_id": "job8"}})
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(
                    watcher.worker,
                    "task_status",
                    return_value={
                        "status": "cancelled",
                        "stop_reason": "cancelled",
                        "error": None,
                    },
                ),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
            ):
                watcher.poll(board, Path(directory), state_path, 85)
            self.assertEqual(watcher.read_state(state_path)["8"]["status"], "cancelled")
        self.assertEqual(board.moves, [])

    def test_returning_a_failed_story_to_ready_retries_once(self) -> None:
        board = FakeBoard([story(9)])
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            watcher.write_state(state_path, {"9": {"status": "failed", "job_id": "old"}})
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
                patch.object(watcher.worker, "task_status", return_value={"status": "running"}),
                patch.object(
                    watcher.worker, "start_task", return_value={"task_id": "new"}
                ) as start,
            ):
                watcher.poll(board, Path(directory), state_path, 85)
                watcher.poll(board, Path(directory), state_path, 85)
            self.assertEqual(watcher.read_state(state_path)["9"]["job_id"], "new")
        self.assertEqual(start.call_count, 1)

    def test_failed_job_is_not_restarted_from_stale_ready_snapshot(self) -> None:
        board = FakeBoard([story(12)])
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            watcher.write_state(state_path, {"12": {"status": "running", "job_id": "old"}})
            with (
                patch.object(watcher, "gpu_temperature", return_value=40),
                patch.object(
                    watcher.worker,
                    "task_status",
                    return_value={
                        "status": "failed",
                        "stop_reason": "check failed",
                        "error": None,
                    },
                ),
                patch.object(watcher.worker, "list_tasks", return_value=[]),
                patch.object(watcher.worker, "start_task") as start,
            ):
                watcher.poll(board, Path(directory), state_path, 85)
            start.assert_not_called()
        self.assertEqual(board.moves, [(12, 14)])

    def test_overheat_cancels_active_job(self) -> None:
        board = FakeBoard([])
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "state.json"
            watcher.write_state(state_path, {"5": {"status": "running", "job_id": "job5"}})
            with (
                patch.object(watcher, "gpu_temperature", return_value=85),
                patch.object(watcher.worker, "task_status", return_value={"status": "running"}),
                patch.object(watcher.worker, "cancel_task") as cancel,
            ):
                watcher.poll(board, Path(directory), state_path, 85)
            cancel.assert_called_once_with("job5")


if __name__ == "__main__":
    unittest.main()
