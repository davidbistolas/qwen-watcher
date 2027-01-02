"""End-to-end worker tests using a fake OpenCode executable."""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("qwen_worker_mcp.py")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        os.environ["QWEN_WORKER_STATE_DIR"] = str(base / "state")
        previous_token_file = os.environ.get("VIKUNJA_QWEN_TOKEN_FILE")
        os.environ["VIKUNJA_QWEN_TOKEN_FILE"] = str(base / "no-real-token")

        def restore_token_file():
            if previous_token_file is None:
                os.environ.pop("VIKUNJA_QWEN_TOKEN_FILE", None)
            else:
                os.environ["VIKUNJA_QWEN_TOKEN_FILE"] = previous_token_file

        self.addCleanup(restore_token_file)
        self.fake = base / "fake-opencode"
        self.fake.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, time\n"
            "marker = os.environ.get('FAKE_TOKEN_MARKER')\n"
            "if marker: pathlib.Path(marker).write_text(str('VIKUNJA_QWEN_TOKEN' in os.environ or 'VIKUNJA_QWEN_TOKEN_FILE' in os.environ))\n"
            "p = pathlib.Path('sample.py')\n"
            "mode = os.environ.get('FAKE_OPENCODE_MODE', 'edit')\n"
            "if mode == 'wait': time.sleep(3)\n"
            "if mode == 'ranges':\n"
            " for offset, limit in [(120, 120), (300, 80), (255, 45)]:\n"
            "  print(json.dumps({'type':'tool_use','part':{'tool':'read','state':"
            "{'status':'completed','input':{'path':'sample.py','offset':offset,'limit':limit}}}}), flush=True)\n"
            "if mode == 'repeated':\n"
            " for _ in range(5):\n"
            "  print(json.dumps({'type':'tool_use','part':{'tool':'read','state':"
            "{'status':'completed','input':{'path':'sample.py'}}}}), flush=True)\n"
            "  print(json.dumps({'type':'tool_use','part':{'tool':'shell','state':"
            "{'status':'completed','input':{'command':'pwd'}}}}), flush=True)\n"
            "if mode == 'loop':\n"
            " for _ in range(3):\n"
            "  print(json.dumps({'type':'tool_use','part':{'tool':'read','state':"
            "{'status':'completed','input':{'path':'sample.py'}}}}), flush=True)\n"
            " time.sleep(10)\n"
            "elif mode == 'new':\n"
            " pathlib.Path('new.py').write_text('answer = 3\\n')\n"
            " print(json.dumps({'type':'tool_use','part':{'tool':'edit','state':"
            "{'status':'completed','input':{'path':'new.py'}}}}), flush=True)\n"
            "elif mode == 'many':\n"
            " for i in range(5):\n"
            "  print(json.dumps({'type':'tool_use','part':{'tool':'shell','state':"
            "{'status':'completed','input':{'command':str(i)}}}}), flush=True)\n"
            " time.sleep(10)\n"
            "elif mode == 'error':\n"
            " print(json.dumps({'type':'error','part':{'text':'backend error'}}),flush=True)\n"
            "else:\n"
            " p.write_text('answer = 2\\n')\n"
            " print(json.dumps({'type':'tool_use','part':{'tool':'edit','state':"
            "{'status':'completed','input':{'path':'sample.py'}}}}), flush=True)\n"
            " print(json.dumps({'type':'text','part':{'text':'DONE'}}), flush=True)\n"
        )
        self.fake.chmod(0o755)
        os.environ["QWEN_WORKER_OPENCODE"] = str(self.fake)
        spec = importlib.util.spec_from_file_location("qwen_worker_mcp", SCRIPT)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.repo = base / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo / "sample.py").write_text("answer = 1\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "sample.py"], check=True)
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
        self.repo2 = base / "repo2"
        subprocess.run(["git", "clone", "-q", str(self.repo), str(self.repo2)], check=True)

    def wait(self, task_id, seconds=15):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            result = self.mod.task_status(task_id)
            if result["status"] in ("completed", "failed", "cancelled"):
                return result
            time.sleep(0.1)
        self.fail(f"task {task_id} did not finish")

    def test_edit_diff_and_checks(self):
        task_id = self.mod.start_task(
            str(self.repo),
            "Make the edit",
            ["sample.py"],
            checks=['grep -qx "answer = 2" sample.py'],
        )["task_id"]
        self.assertEqual(self.wait(task_id)["status"], "completed")
        result = self.mod.task_result(task_id)
        self.assertEqual(result["changed_files"], ["sample.py"])
        self.assertIn("+answer = 2", result["diff"])
        self.assertIn("+answer = 2", self.mod.task_diff(task_id)["diff"])
        self.assertEqual(self.mod.list_tasks()[0]["id"], task_id)
        self.assertIn("exit: 0", result["checks"])
        status_file = self.mod.STATE_DIR / task_id / "status.json"
        persisted = json.loads(status_file.read_text())
        self.assertEqual(persisted["task_id"], task_id)
        self.assertEqual(persisted["status"], "completed")
        self.assertEqual(persisted["diff_path"], result["diff_path"])
        self.assertTrue(persisted["checks_path"].endswith("checks.log"))
        self.assertEqual((self.repo / "sample.py").read_text(), "answer = 1\n")

    def test_direct_job_does_not_receive_vikunja_token(self):
        marker = Path(self.temp.name) / "token-presence.txt"
        token_file = Path(os.environ["VIKUNJA_QWEN_TOKEN_FILE"])
        token_file.write_text("synthetic-test-token")
        previous_token = os.environ.get("VIKUNJA_QWEN_TOKEN")
        previous_marker = os.environ.get("FAKE_TOKEN_MARKER")
        os.environ["VIKUNJA_QWEN_TOKEN"] = "synthetic-inherited-token"
        os.environ["FAKE_TOKEN_MARKER"] = str(marker)

        def restore():
            for name, previous in (
                ("VIKUNJA_QWEN_TOKEN", previous_token),
                ("FAKE_TOKEN_MARKER", previous_marker),
            ):
                if previous is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = previous

        self.addCleanup(restore)
        task_id = self.mod.start_task(str(self.repo), "Make the edit", ["sample.py"])["task_id"]
        self.assertEqual(self.wait(task_id)["status"], "completed")
        self.assertEqual(marker.read_text(), "False")

    def test_out_of_scope_fails(self):
        task_id = self.mod.start_task(str(self.repo), "Make the edit", ["other.py"])["task_id"]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "failed")
        self.assertIn("out-of-scope", result["stop_reason"])

    def test_untracked_files_are_included_in_the_review_diff(self):
        os.environ["FAKE_OPENCODE_MODE"] = "new"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Create file", ["new.py"])["task_id"]
        self.assertEqual(self.wait(task_id)["status"], "completed")
        result = self.mod.task_result(task_id)
        self.assertEqual(result["changed_files"], ["new.py"])
        self.assertIn("+answer = 3", result["diff"])
        self.assertFalse((self.repo / "new.py").exists())

    def test_tool_limit_and_failed_check_stop_the_job(self):
        os.environ["FAKE_OPENCODE_MODE"] = "many"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Work", ["sample.py"], max_tool_calls=3)[
            "task_id"
        ]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stop_reason"], "tool call limit exceeded")
        os.environ["FAKE_OPENCODE_MODE"] = "edit"
        task_id = self.mod.start_task(str(self.repo), "Edit", ["sample.py"], checks=["exit 9"])[
            "task_id"
        ]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "failed")
        self.assertIn("check failed", result["stop_reason"])

    def test_structured_opencode_error_is_not_reported_as_success(self):
        os.environ["FAKE_OPENCODE_MODE"] = "error"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Work", ["sample.py"])["task_id"]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stop_reason"], "OpenCode emitted an error")

    def test_parent_claim_remains_owned_after_worker_handoff(self):
        parent = self.mod.claim_work(str(self.repo), "codex", ["sample.py"], "Delegate")
        task_id = self.mod.start_task(
            str(self.repo), "Make the edit", ["sample.py"], parent_claim_id=parent["claim_id"]
        )["task_id"]
        self.assertEqual(self.wait(task_id)["status"], "completed")
        active = self.mod.list_work(str(self.repo))
        self.assertEqual([claim["id"] for claim in active], [parent["claim_id"]])
        self.mod.release_work(parent["claim_id"], "codex", "Reviewed")

    def test_run_task_returns_the_completed_result(self):
        result = asyncio.run(self.mod.run_task(str(self.repo), "Edit", ["sample.py"]))
        self.assertEqual(result["status"], "completed")
        self.assertIn("+answer = 2", result["diff"])

    def test_repeated_read_is_stopped(self):
        os.environ["FAKE_OPENCODE_MODE"] = "loop"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Read file", ["sample.py"])["task_id"]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stop_reason"], "identical consecutive read calls")

    def test_nonconsecutive_unchanged_reads_warn_without_stopping(self):
        os.environ["FAKE_OPENCODE_MODE"] = "repeated"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Edit", ["sample.py"])["task_id"]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(
            result["warnings"],
            [{"code": "repeated_unchanged_reads", "path": "sample.py", "count": 5, "window": 50}],
        )

    def test_consecutive_different_ranges_do_not_trigger_identical_read_guard(self):
        os.environ["FAKE_OPENCODE_MODE"] = "ranges"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Read ranges", ["sample.py"])["task_id"]
        result = self.wait(task_id)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_count"], 4)

    def test_cancel_queued_task(self):
        os.environ["FAKE_OPENCODE_MODE"] = "wait"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        first = self.mod.start_task(str(self.repo), "Wait", ["sample.py"])["task_id"]
        second = self.mod.start_task(str(self.repo2), "Wait", ["sample.py"])["task_id"]
        self.mod.cancel_task(second)
        self.assertEqual(self.wait(second)["status"], "cancelled")
        self.assertEqual(self.wait(first)["status"], "completed")
        self.assertGreaterEqual(
            self.mod.task_status(first)["finished"], self.mod.task_status(first)["started"]
        )

    def test_cancel_running_task(self):
        os.environ["FAKE_OPENCODE_MODE"] = "wait"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        task_id = self.mod.start_task(str(self.repo), "Wait", ["sample.py"])["task_id"]
        end = time.monotonic() + 5
        while self.mod.task_status(task_id)["status"] != "running" and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual(self.mod.task_status(task_id)["status"], "running")
        self.mod.cancel_task(task_id)
        result = self.wait(task_id)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["stop_reason"], "cancelled")

    def test_jobs_are_serialized(self):
        os.environ["FAKE_OPENCODE_MODE"] = "wait"
        self.addCleanup(os.environ.pop, "FAKE_OPENCODE_MODE", None)
        first = self.mod.start_task(str(self.repo), "Wait", ["sample.py"])["task_id"]
        second = self.mod.start_task(str(self.repo2), "Wait", ["sample.py"])["task_id"]
        a = self.wait(first)
        b = self.wait(second)
        self.assertEqual((a["status"], b["status"]), ("completed", "completed"))
        self.assertGreaterEqual(b["started"], a["finished"])

    def test_cancel_during_check(self):
        task_id = self.mod.start_task(str(self.repo), "Edit", ["sample.py"], checks=["sleep 10"])[
            "task_id"
        ]
        end = time.monotonic() + 5
        check_log = self.mod.STATE_DIR / task_id / "checks.log"
        while not check_log.exists() and time.monotonic() < end:
            time.sleep(0.05)
        self.assertTrue(check_log.exists())
        self.mod.cancel_task(task_id)
        result = self.wait(task_id)
        self.assertEqual(result["status"], "cancelled")

    def test_mcp_stdio_tools(self):
        from mcp import Client, StdioServerParameters

        async def check():
            params = StdioServerParameters(command=sys.executable, args=[str(SCRIPT), "serve"])
            async with Client(params, raise_exceptions=True) as client:
                result = await client.list_tools()
                names = {tool.name for tool in result.tools}
                self.assertEqual(
                    names,
                    {
                        "start_task",
                        "run_task",
                        "list_tasks",
                        "task_status",
                        "task_logs",
                        "task_result",
                        "task_diff",
                        "wait_task",
                        "cancel_task",
                        "claim_work",
                        "renew_claim",
                        "release_work",
                        "list_work",
                        "post_update",
                        "list_updates",
                    },
                )

        asyncio.run(check())

    def test_mcp_client_can_start_and_retrieve_a_real_worker_job(self):
        from mcp import Client, StdioServerParameters

        async def check():
            env = os.environ.copy()
            env.pop("VIKUNJA_QWEN_TOKEN", None)
            params = StdioServerParameters(
                command=sys.executable, args=[str(SCRIPT), "serve"], env=env
            )
            async with Client(params, raise_exceptions=True) as client:
                result = await client.call_tool(
                    "start_task",
                    {
                        "repo": str(self.repo),
                        "prompt": "Edit the file",
                        "allowed_paths": ["sample.py"],
                    },
                )
                data = result.structured_content or json.loads(result.content[0].text)
                task_id = data["task_id"]
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    result = await client.call_tool("task_status", {"task_id": task_id})
                    status = result.structured_content or json.loads(result.content[0].text)
                    if status["status"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.1)
                self.assertEqual(status["status"], "completed")
                result = await client.call_tool("task_result", {"task_id": task_id})
                data = result.structured_content or json.loads(result.content[0].text)
                self.assertIn("+answer = 2", data["diff"])

        asyncio.run(check())

    def test_readonly_mcp_stdio_tools(self):
        from mcp import Client, StdioServerParameters

        async def check():
            params = StdioServerParameters(
                command=sys.executable, args=[str(SCRIPT), "serve-readonly"]
            )
            async with Client(params, raise_exceptions=True) as client:
                result = await client.list_tools()
                self.assertEqual(
                    {tool.name for tool in result.tools},
                    {
                        "list_tasks",
                        "task_status",
                        "task_logs",
                        "task_result",
                        "task_diff",
                        "wait_task",
                        "list_work",
                        "list_updates",
                    },
                )

        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
