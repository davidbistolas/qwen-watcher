"""Exercise watcher -> detached worker -> checks -> review without live services."""

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import qwen_worker_mcp as worker
import watch_vikunja_ready as watcher


class Board:
    def __init__(self, description):
        self.data = [
            {
                "id": 20,
                "title": "Ready For Development",
                "tasks": [
                    {
                        "id": 42,
                        "title": "A bounded task",
                        "description": description,
                        "done": False,
                        "assignees": [{"username": "bot-Qwen"}],
                    }
                ],
            },
            {"id": 11, "title": "In Progress", "tasks": []},
            {"id": 18, "title": "Review", "tasks": []},
            {"id": 14, "title": "Blocked", "tasks": []},
        ]
        self.comments = []

    def buckets(self):
        return self.data

    def story(self, story_id):
        return next(
            task for bucket in self.data for task in bucket["tasks"] if task["id"] == story_id
        )

    def move(self, story_id, bucket_id):
        for bucket in self.data:
            for task in bucket["tasks"]:
                if task["id"] == story_id:
                    bucket["tasks"].remove(task)
                    next(b for b in self.data if b["id"] == bucket_id)["tasks"].append(task)
                    return
        raise AssertionError("story missing")

    def comment(self, story_id, message):
        self.comments.append((story_id, message))


class IntegrationTests(unittest.TestCase):
    def test_complete_story_and_board_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "sample.py").write_text("answer = 1\n")
            subprocess.run(["git", "-C", str(repo), "add", "sample.py"], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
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
            prompt_file = root / "prompt.txt"
            token_marker = root / "token-present.txt"
            fake = root / "opencode"
            fake.write_text(
                "#!/usr/bin/env python3\nimport pathlib,sys,json,os\n"
                f"pathlib.Path({str(prompt_file)!r}).write_text(sys.argv[-1])\n"
                f'pathlib.Path({str(token_marker)!r}).write_text(str("VIKUNJA_QWEN_TOKEN" in os.environ))\n'
                "pathlib.Path('sample.py').write_text('answer = 2\\n')\n"
                "print(json.dumps({'type':'text','part':{'text':'done'}}),flush=True)\n"
            )
            fake.chmod(0o755)
            spec = {
                "qwen_worker": {
                    "allowed_paths": ["sample.py"],
                    "checks": ['grep -qx "answer = 2" sample.py'],
                    "max_seconds": 60,
                    "max_tool_calls": 30,
                    "required_commits": [],
                }
            }
            desc = "Exact story acceptance criteria.\n\n```json\n" + json.dumps(spec) + "\n```"
            board = Board(desc)
            state_dir = root / "state"
            state = root / "watcher.json"
            with (
                patch.dict(
                    os.environ,
                    {
                        "QWEN_WORKER_STATE_DIR": str(state_dir),
                        "QWEN_WORKER_OPENCODE": str(fake),
                        "VIKUNJA_QWEN_TOKEN": "test-token-only",
                    },
                ),
                patch.object(worker, "STATE_DIR", state_dir),
                patch.object(worker, "OPENCODE", fake),
                patch.object(watcher, "gpu_temperature", return_value=40),
            ):
                watcher.poll(board, repo, state, 85)
                self.assertEqual(board.data[1]["tasks"][0]["id"], 42)
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline and not board.data[2]["tasks"]:
                    time.sleep(0.15)
                    watcher.poll(board, repo, state, 85)
                self.assertEqual(board.data[2]["tasks"][0]["id"], 42)
                record = watcher.read_state(state)["42"]
                self.assertEqual(record["status"], "completed")
                self.assertIn("exit: 0", worker.task_result(record["job_id"])["checks"])
            prompt = prompt_file.read_text()
            self.assertIn("Exact story acceptance criteria.", prompt)
            self.assertIn("Do not access Vikunja", prompt)
            self.assertNotIn("move it from Backlog", prompt)
            self.assertEqual(token_marker.read_text(), "False")
            self.assertEqual((repo / "sample.py").read_text(), "answer = 1\n")
            self.assertEqual(len(board.comments), 2)


if __name__ == "__main__":
    unittest.main()
