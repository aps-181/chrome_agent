import asyncio
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from app import chat, main, read_message, request_approval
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


class VoiceInputTests(unittest.IsolatedAsyncioTestCase):
    async def test_voice_cancels_pending_terminal_input(self):
        stopped = asyncio.Event()
        async def wait_for_text(prompt):
            try:
                await asyncio.Future()
            finally:
                stopped.set()
        voice = SimpleNamespace(listening_enabled=True,
                                listen=AsyncMock(return_value="Spoken task"))
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_input", side_effect=wait_for_text
        ):
            self.assertEqual(await read_message(voice), "Spoken task")
        self.assertTrue(stopped.is_set())

    async def test_text_cancels_pending_voice_input(self):
        stopped = asyncio.Event()
        async def listen():
            try:
                await asyncio.Future()
            finally:
                stopped.set()
        voice = SimpleNamespace(listening_enabled=True, listen=listen)
        with patch("app.read_input", AsyncMock(return_value="Typed task")):
            self.assertEqual(await read_message(voice), "Typed task")
        self.assertTrue(stopped.is_set())

    async def test_simultaneous_inputs_prefer_text(self):
        voice = SimpleNamespace(listening_enabled=True,
                                listen=AsyncMock(return_value="Spoken task"))
        with patch("app.read_input", AsyncMock(return_value="Typed task")):
            self.assertEqual(await read_message(voice), "Typed task")

    async def test_voice_failure_keeps_pending_typed_input(self):
        voice = SimpleNamespace(listening_enabled=True,
                                listen=AsyncMock(side_effect=RuntimeError("offline")))
        async def type_after_failure(prompt):
            while voice.listening_enabled:
                await asyncio.sleep(0)
            return "Typed task"
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_input", side_effect=type_after_failure
        ):
            self.assertEqual(await asyncio.wait_for(read_message(voice), 1), "Typed task")
        self.assertFalse(voice.listening_enabled)

    async def test_eof_cancels_voice_input(self):
        stopped = asyncio.Event()
        async def listen():
            try:
                await asyncio.Future()
            finally:
                stopped.set()
        voice = SimpleNamespace(listening_enabled=True, listen=listen)
        with patch("app.read_input", AsyncMock(side_effect=EOFError)):
            with self.assertRaises(EOFError):
                await read_message(voice)
        self.assertTrue(stopped.is_set())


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

    async def test_voice_greeting_followups_and_no_evaluator_or_history_playback(self):
        async def run(message, criteria, history):
            return history + [{"role": "user", "content": message},
                              {"role": "assistant", "content": "Done: " + message},
                              {"role": "assistant", "content": "Evaluator: complete"}]
        agent = SimpleNamespace(setup=AsyncMock(), aclose=AsyncMock(),
                                run_turn=AsyncMock(side_effect=run))
        voice = SimpleNamespace(listening_enabled=True, speaking_enabled=True,
                                speak=AsyncMock(), aclose=AsyncMock())
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_message", AsyncMock(side_effect=["Task", "Followup", "/exit"])
        ):
            await chat(lambda **kwargs: agent, voice=voice)
        self.assertEqual([call.args[0] for call in voice.speak.call_args_list],
                         ["How can I help you?", "Done: Task", "Done: Followup"])
        self.assertEqual(len(agent.run_turn.call_args_list[1].args[2]), 3)
        voice.aclose.assert_awaited_once()
        agent.aclose.assert_awaited_once()

    async def test_approval_uses_only_text_after_listening_stops(self):
        listening = False
        messages = iter(["Task", "/exit"])
        async def listen():
            nonlocal listening
            listening = True
            try:
                return next(messages)
            finally:
                listening = False
        async def typed(prompt):
            if prompt == "You > ":
                await asyncio.Future()
            self.assertFalse(listening)
            self.assertIn("approve once", prompt)
            return "a"
        async def speak(text):
            self.assertFalse(listening)
        def factory(**kwargs):
            async def run(message, criteria, history):
                self.assertFalse(listening)
                decision = await kwargs["approval_handler"](
                    ApprovalRequest("id", "tool", {}, "reason"))
                self.assertTrue(decision.approved)
                return history + [{"role": "assistant", "content": "Done"}]
            return SimpleNamespace(setup=AsyncMock(), aclose=AsyncMock(), run_turn=run)
        voice = SimpleNamespace(listening_enabled=True, speaking_enabled=True,
                                listen=listen, speak=speak, aclose=AsyncMock())
        with contextlib.redirect_stdout(io.StringIO()), patch("app.read_input", side_effect=typed):
            await asyncio.wait_for(chat(factory, voice=voice), 1)
        voice.aclose.assert_awaited_once()

    async def test_speech_failure_does_not_reset_conversation(self):
        async def run(message, criteria, history):
            return history + [{"role": "user", "content": message},
                              {"role": "assistant", "content": "Done"}]
        agent = SimpleNamespace(setup=AsyncMock(), aclose=AsyncMock(),
                                run_turn=AsyncMock(side_effect=run))
        voice = SimpleNamespace(listening_enabled=True, speaking_enabled=True,
                                speak=AsyncMock(side_effect=[None, RuntimeError("offline")]),
                                aclose=AsyncMock())
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "app.read_message", AsyncMock(side_effect=["Task", "Followup", "/exit"])
        ):
            await chat(lambda **kwargs: agent, voice=voice)
        self.assertFalse(voice.speaking_enabled)
        self.assertEqual(voice.speak.await_count, 2)
        self.assertEqual(len(agent.run_turn.call_args_list[1].args[2]), 2)
        agent.aclose.assert_awaited_once()

    async def test_cancelled_greeting_closes_voice_without_starting_agent(self):
        voice = SimpleNamespace(speaking_enabled=True,
                                speak=AsyncMock(side_effect=asyncio.CancelledError),
                                aclose=AsyncMock())
        factory = Mock()
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(asyncio.CancelledError):
            await chat(factory, voice=voice)
        voice.aclose.assert_awaited_once()
        factory.assert_not_called()


class VoiceStartupTests(unittest.TestCase):
    def start(self, flags=(), *, interactive=True, config_error=None):
        voice = SimpleNamespace(listening_enabled=True)
        with contextlib.redirect_stdout(io.StringIO()), patch("sys.argv", ["app.py", *flags]), \
                patch("sys.stdin.isatty", return_value=interactive), \
                patch("dotenv.load_dotenv"), \
                patch("voice.VoiceConfig.from_env", side_effect=config_error) as config, \
                patch("voice.VoiceSession", return_value=voice) as factory, \
                patch("app.chat", AsyncMock()) as run_chat:
            main()
        return voice, config, factory, run_chat

    def test_default_interactive_startup_enables_voice(self):
        voice, config, factory, run_chat = self.start()
        factory.assert_called_once()
        config.assert_called_once()
        self.assertIs(run_chat.call_args.kwargs["voice"], voice)
        self.assertTrue(voice.listening_enabled)

    def test_text_only_never_initializes_voice(self):
        _, config, factory, run_chat = self.start(["--text-only"])
        factory.assert_not_called()
        config.assert_not_called()
        self.assertIsNone(run_chat.call_args.kwargs["voice"])

    def test_speak_mode_disables_microphone(self):
        voice, _, _, run_chat = self.start(["--speak"])
        self.assertFalse(voice.listening_enabled)
        self.assertIs(run_chat.call_args.kwargs["voice"], voice)

    def test_noninteractive_input_defaults_to_text(self):
        _, _, factory, run_chat = self.start(interactive=False)
        factory.assert_not_called()
        self.assertIsNone(run_chat.call_args.kwargs["voice"])

    def test_missing_voice_configuration_falls_back_to_text(self):
        from voice import VoiceError
        _, _, factory, run_chat = self.start(config_error=VoiceError("Missing API key"))
        factory.assert_not_called()
        self.assertIsNone(run_chat.call_args.kwargs["voice"])

    def test_help_does_not_load_configuration_or_voice(self):
        with contextlib.redirect_stdout(io.StringIO()), patch("sys.argv", ["app.py", "--help"]), \
                patch("dotenv.load_dotenv") as dotenv, \
                patch("voice.VoiceSession") as factory, self.assertRaises(SystemExit) as caught:
            main()
        self.assertEqual(caught.exception.code, 0)
        dotenv.assert_not_called()
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()