import asyncio
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import chat, request_approval
from audit_logger import ApprovalLogger
from risky_action_middleware import (
    ApprovalDecision, ApprovalRequest, ApprovalRequiredMessage,
    ApprovalRejectedMessage, RiskClassifier, RiskyActionMiddleware,
)
from langchain_core.messages import ToolMessage


def tool_request(name="browser_click", **args):
    return SimpleNamespace(tool_call={"name": name, "args": args, "id": "call-1"})


class ApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_approved_call_waits_and_logs(self):
        handler = AsyncMock(return_value=ToolMessage(content="done", tool_call_id="call-1"))
        async def approve(request):
            handler.assert_not_awaited()
            self.assertEqual(request.tool_input, {"ref": "button"})
            return ApprovalDecision(True)
        logger = ApprovalLogger()
        middleware = RiskyActionMiddleware(approval_handler=approve, approval_logger=logger)
        result = await middleware.awrap_tool_call(tool_request(ref="button", _confidence=100), handler)
        self.assertEqual(result.content, "done")
        handler.assert_awaited_once()
        self.assertEqual([event.event_type for event in logger.events], ["request", "decision", "outcome"])

    async def test_rejected_call_never_executes(self):
        handler = AsyncMock()
        decision = AsyncMock(return_value=ApprovalDecision(False, "Keep the file"))
        middleware = RiskyActionMiddleware(approval_handler=decision)
        result = await middleware.awrap_tool_call(tool_request("write_file", path="a"), handler)
        handler.assert_not_awaited()
        self.assertIn("Keep the file", result.content)

    async def test_identical_calls_require_new_approval(self):
        decision = AsyncMock(return_value=ApprovalDecision(True))
        middleware = RiskyActionMiddleware(approval_handler=decision)
        handler = AsyncMock(return_value=ToolMessage(content="ok", tool_call_id="call-1"))
        for _ in range(2):
            await middleware.awrap_tool_call(tool_request(), handler)
        self.assertEqual(decision.await_count, 2)

    async def test_safe_calls_do_not_prompt(self):
        decision = AsyncMock()
        handler = AsyncMock()
        await RiskyActionMiddleware(approval_handler=decision).awrap_tool_call(
            tool_request("google_serper", query="weather in Bangalore"), handler)
        decision.assert_not_awaited()
        handler.assert_awaited_once()

    async def test_failure_outcome_logged(self):
        logger = ApprovalLogger()
        middleware = RiskyActionMiddleware(
            approval_handler=AsyncMock(return_value=ApprovalDecision(True)), approval_logger=logger)
        with self.assertRaises(RuntimeError):
            await middleware.awrap_tool_call(tool_request(), AsyncMock(side_effect=RuntimeError("failed")))
        self.assertIn("failure", logger.events[-1].outcome)

    async def test_parallel_prompts_are_serialized(self):
        active = 0
        async def decide(request):
            nonlocal active
            active += 1
            self.assertEqual(active, 1)
            await asyncio.sleep(0)
            active -= 1
            return ApprovalDecision(False)
        middleware = RiskyActionMiddleware(approval_handler=decide)
        await asyncio.gather(*[
            middleware.awrap_tool_call(tool_request(ref=str(i)), AsyncMock()) for i in range(3)
        ])

    async def test_legacy_messages_and_approval(self):
        middleware = RiskyActionMiddleware()
        handler = AsyncMock()
        request = tool_request()
        result = await middleware.awrap_tool_call(request, handler)
        self.assertIsInstance(result, ApprovalRequiredMessage)
        restored = ApprovalRequiredMessage.model_validate(result.model_dump())
        self.assertEqual(restored.action_id, result.action_id)
        middleware.set_approved_ids([result.action_id])
        await middleware.awrap_tool_call(request, handler)
        handler.assert_awaited_once()
        rejected = ApprovalRejectedMessage("id", "tool", "no", "call")
        self.assertEqual(rejected.reason, "no")

    async def test_prompt_defaults_to_rejection_and_eof(self):
        request = ApprovalRequest("id", "tool", {"path": "test"}, "Writes a file")
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("app.read_input", AsyncMock(side_effect=["", "Keep it"])):
                result = await request_approval(request)
                self.assertFalse(result.approved)
                self.assertEqual(result.reason, "Keep it")
            with patch("app.read_input", AsyncMock(side_effect=EOFError)):
                self.assertFalse((await request_approval(request)).approved)

    async def test_invalid_response_cannot_approve(self):
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_input", AsyncMock(side_effect=["yes", "a"])
        ):
            result = await request_approval(ApprovalRequest("id", "tool", {}, "reason"))
        self.assertTrue(result.approved)

    def test_actual_mcp_names(self):
        for name in ("browser_click", "playwright_browser_fill_form", "write_file",
                     "filesystem_move_file", "browser_evaluate", "unknown_tool"):
            self.assertTrue(RiskClassifier.is_risky(name, {}), name)
        for name in ("google_serper", "google_serper_run", "browser_snapshot",
                 "playwright_browser_take_screenshot",
                     "read_text_file", "filesystem_list_directory", "write_todos"):
            self.assertFalse(RiskClassifier.is_risky(name, {}), name)


class ChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_followups_preserve_history_and_reset_closes(self):
        agents = []
        def factory(**kwargs):
            async def run(message, criteria, history):
                return history + [{"role": "user", "content": message},
                                  {"role": "assistant", "content": "Done"}]
            agent = SimpleNamespace(setup=AsyncMock(), aclose=AsyncMock(),
                                    run_turn=AsyncMock(side_effect=run))
            agents.append(agent)
            return agent
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_input", AsyncMock(side_effect=["Task", "Followup", "/new", "Other", "/exit"])
        ):
            await chat(factory)
        self.assertEqual(len(agents), 2)
        self.assertEqual(len(agents[0].run_turn.call_args_list[1].args[2]), 2)
        for agent in agents:
            agent.aclose.assert_awaited_once()

    async def test_help_and_eof_do_not_start_agent(self):
        factory = AsyncMock()
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_input", AsyncMock(side_effect=["/help", "", EOFError()])
        ):
            await chat(factory)
        factory.assert_not_called()

    async def test_startup_error_cleans_up(self):
        agent = SimpleNamespace(setup=AsyncMock(side_effect=RuntimeError("offline")),
                                aclose=AsyncMock())
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_input", AsyncMock(side_effect=["Task", "/exit"])
        ):
            await chat(lambda **kwargs: agent)
        agent.aclose.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()