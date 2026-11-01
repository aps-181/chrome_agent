import os
import unittest
from unittest.mock import AsyncMock, patch

from agent import EvaluatorOutput, GoogleAgent
from model_config import DEFAULT_MODEL, OPENROUTER_BASE_URL, create_openrouter_model


class ModelConfigTests(unittest.TestCase):
    def test_default_model_and_endpoint(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only-key"}, clear=True):
            model = create_openrouter_model()
        self.assertEqual(model.model_name, DEFAULT_MODEL)
        self.assertEqual(model.openai_api_base, OPENROUTER_BASE_URL)
        self.assertFalse(model.use_responses_api)
        self.assertEqual(model.extra_body, {"provider": {"require_parameters": True}})

    def test_missing_key_has_actionable_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                create_openrouter_model()

    def test_model_overrides_and_evaluator_default(self):
        config = {"OPENROUTER_API_KEY": "test-only-key", "OPENROUTER_MODEL": "openrouter/free"}
        with patch.dict(os.environ, config, clear=True):
            self.assertEqual(create_openrouter_model(evaluator=True).model_name, "openrouter/free")
            with patch.dict(os.environ, {"OPENROUTER_EVALUATOR_MODEL": "other/model:free"}):
                self.assertEqual(create_openrouter_model(evaluator=True).model_name, "other/model:free")
                self.assertEqual(create_openrouter_model().model_name, "openrouter/free")

    def test_paid_routes_rejected_for_both_models(self):
        for evaluator, variable in ((False, "OPENROUTER_MODEL"), (True, "OPENROUTER_EVALUATOR_MODEL")):
            with self.subTest(evaluator=evaluator), patch.dict(
                os.environ, {"OPENROUTER_API_KEY": "test-only-key", variable: "paid/model"}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "Paid models are disabled"):
                    create_openrouter_model(evaluator=evaluator)

    def test_evaluator_uses_supported_tool_schema(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only-key"}, clear=True):
            model = create_openrouter_model(evaluator=True)
        structured = model.with_structured_output(EvaluatorOutput, method="function_calling")
        self.assertIsNotNone(structured)
        self.assertNotIn("parallel_tool_calls", structured.first.kwargs)


class AgentModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_key_fails_before_tool_initialization(self):
        with patch.dict(os.environ, {}, clear=True):
            agent = GoogleAgent()
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                await agent.setup()
            self.assertIsNone(agent.sessions)

    async def test_setup_wires_worker_and_structured_evaluator(self):
        # No MCP imports or subprocesses; replace the tools module for this test.
        from types import SimpleNamespace
        tools = SimpleNamespace(get_all_tools=AsyncMock(return_value=([], None)))
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only-key"}, clear=True), \
             patch.dict("sys.modules", {"google_agent_tools": tools}), \
             patch("agent.create_agent") as create_worker:
            agent = GoogleAgent()
            await agent.setup()
        self.assertEqual(create_worker.call_args.kwargs["model"].model_name, DEFAULT_MODEL)
        self.assertIsNotNone(agent.evaluator)
        tools.get_all_tools.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()