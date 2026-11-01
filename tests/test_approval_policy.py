import unittest
from unittest.mock import AsyncMock

from risky_action_middleware import RiskClassifier, RiskyActionMiddleware
from test_terminal import tool_request


class PolicyTests(unittest.TestCase):
    def test_routine_browsing_is_automatic(self):
        calls = [
            ("browser_navigate", {"url": "https://www.google.com/travel/flights?q=BLR"}),
            ("playwright_browser_navigate_back", {}),
            ("browser_wait_for", {"text": "Results"}),
            ("browser_tabs", {"action": "list"}),
            ("browser_click", {"element": "Next month button", "ref": "e12"}),
            ("playwright_click", {"element": "Reject all cookies", "ref": "e13"}),
        ]
        for name, args in calls:
            with self.subTest(name=name, args=args):
                self.assertFalse(RiskClassifier.is_risky(name, args))
                self.assertTrue(RiskClassifier.is_risky(name, args, "strict"))

    def test_unclear_and_consequential_actions_still_prompt(self):
        calls = [
            ("browser_click", {"ref": "e12"}),
            ("browser_click", {"element": "Confirm"}),
            ("browser_click", {"element": "Pay now"}),
            ("browser_click", {"element": "Next month button and purchase"}),
            ("browser_type", {"text": "Search query", "submit": True}),
            ("browser_fill_form", {"fields": []}),
            ("browser_press_key", {"key": "Enter"}),
            ("browser_evaluate", {"function": "() => fetch('/delete')"}),
            ("browser_tabs", {"action": "close"}),
            ("filesystem_write_file", {"path": "test"}),
            ("unknown_tool", {}),
        ]
        for name, args in calls:
            with self.subTest(name=name, args=args):
                self.assertTrue(RiskClassifier.is_risky(name, args))

    def test_sensitive_urls_not_exempt(self):
        for url in ("file:///private/test", "javascript:alert(1)", "https://example.com/delete",
                    "https://example.com/checkout", "https://example.com/?action=unsubscribe",
                    "https://user:password@example.com", "https://[invalid", ""):
            with self.subTest(url=url):
                self.assertTrue(RiskClassifier.is_risky("browser_navigate", {"url": url}))

    def test_invalid_policy_rejected(self):
        with self.assertRaisesRegex(ValueError, "Approval policy"):
            RiskyActionMiddleware(policy="anything")


class MiddlewarePolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_navigation_skips_callback_in_balanced_mode(self):
        approval = AsyncMock()
        handler = AsyncMock()
        middleware = RiskyActionMiddleware(approval_handler=approval)
        await middleware.awrap_tool_call(tool_request("browser_navigate", url="https://example.com"), handler)
        approval.assert_not_awaited()
        handler.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()