"""Human-in-the-loop middleware for risky operations.

Intercepts dangerous tool calls (file deletions, API mutations, form submissions) and
requires human approval before execution. Maintains session-level approval cache to
avoid re-prompting for identical actions.
"""

import hashlib
import json
from typing import Optional, Dict, Any
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


class RiskClassifier:
    """Classifies tool calls as risky or safe based on tool name and parameters."""

    # Tools that are universally safe (read-only operations)
    SAFE_TOOLS = {
        "google_serper_run",
        "wikipedia_query_run",
        "playwright_page_screenshot",
        "playwright_get_page_state",
        "filesystem_list_directory",
        "filesystem_read_file",
    }

    # Tools that are risky (state-modifying operations)
    RISKY_TOOLS = {
        "filesystem_delete_file",
        "filesystem_delete_directory",
        "filesystem_write_file",
        "filesystem_edit_text_file",
        "playwright_click",  # Can trigger form submissions, payments
        "playwright_fill",  # Could fill sensitive forms
        "playwright_press",  # Could press payment buttons
        "playwright_select_option",  # Could select payment options
        "playwright_type",  # Could enter sensitive data
    }

    @staticmethod
    def classify(tool_name: str, tool_input: Dict[str, Any]) -> tuple[str, Optional[str]]:
        """
        Classify a tool call as 'safe', 'risky', or 'conditional'.

        Returns:
            (classification, reason) - classification is 'safe', 'risky', or 'conditional'
                                       reason is a human-readable explanation
        """
        if tool_name in RiskClassifier.SAFE_TOOLS:
            return "safe", None

        if tool_name in RiskClassifier.RISKY_TOOLS:
            # Additional context for specific risky tools
            if tool_name == "filesystem_write_file" or tool_name == "filesystem_edit_text_file":
                path = tool_input.get("path", "unknown")
                return "risky", f"Writing to {path}"
            elif tool_name == "filesystem_delete_file" or tool_name == "filesystem_delete_directory":
                path = tool_input.get("path", "unknown")
                return "risky", f"Deleting {path}"
            elif tool_name.startswith("playwright_"):
                # Playwright click/fill/press actions on forms might be risky
                selector = tool_input.get("selector", "unknown")
                return "conditional", f"Browser action on {selector}"

            return "risky", f"Potentially dangerous operation: {tool_name}"

        # Unknown tools default to safe (conservative approach)
        return "safe", None

    @staticmethod
    def is_risky(tool_name: str, tool_input: Dict[str, Any]) -> bool:
        """Quick check: is this tool call risky?"""
        classification, _ = RiskClassifier.classify(tool_name, tool_input)
        return classification in ("risky", "conditional")


class ApprovalRequiredMessage(ToolMessage):
    """A special ToolMessage that signals approval is needed before proceeding."""

    def __init__(
        self,
        action_id: str,
        tool_name: str,
        tool_input: Dict[str, Any],
        reason: str,
        tool_call_id: str,
    ):
        self.action_id = action_id
        self.tool_name = tool_name
        self.tool_input = tool_input
        self.reason = reason

        content = (
            f"🔒 APPROVAL REQUIRED\n\n"
            f"Action: {tool_name}\n"
            f"Reason: {reason}\n"
            f"Details: {tool_input}\n\n"
            f"This is a potentially risky operation. "
            f"The user must approve this action (ID: {action_id}) before it can proceed.\n"
            f"If approved, the operation will be retried."
        )

        super().__init__(content=content, tool_call_id=tool_call_id)


class ApprovalRejectedMessage(ToolMessage):
    """A special ToolMessage that signals the user rejected an action."""

    def __init__(
        self,
        action_id: str,
        tool_name: str,
        reason: Optional[str],
        tool_call_id: str,
    ):
        self.action_id = action_id
        self.tool_name = tool_name
        self.reason = reason

        content = (
            f"❌ APPROVAL REJECTED\n\n"
            f"Action: {tool_name}\n"
            f"Reason: {reason or 'User rejected this action'}\n\n"
            f"The user has rejected this risky operation. "
            f"Please try an alternative approach or ask the user for guidance."
        )

        super().__init__(content=content, tool_call_id=tool_call_id)


class RiskyActionMiddleware(AgentMiddleware):
    """Middleware that intercepts risky tool calls and requires human approval.

    Usage:
        middleware = RiskyActionMiddleware()
        # ... add to middleware list when creating agent ...
        # User gets prompted to approve; they provide approval_context in next turn:
        # agent.run_turn(..., approval_context={"approved_ids": ["action-hash-1", "action-hash-2"]})
    """

    def __init__(self, allow_high_confidence: bool = True, confidence_threshold: int = 85):
        """
        Args:
            allow_high_confidence: If True, skip approval for high-confidence actions
            confidence_threshold: Minimum confidence (0-100) to skip approval (only if allow_high_confidence=True)
        """
        self.allow_high_confidence = allow_high_confidence
        self.confidence_threshold = confidence_threshold
        # Session-level approval cache: approved action hashes that have been authorized by user
        self.approved_ids: set[str] = set()

    def set_approved_ids(self, approved_ids: list[str]):
        """Set the list of approved action IDs (called from agent when user provides approval)."""
        self.approved_ids = set(approved_ids)

    @staticmethod
    def _generate_action_id(tool_name: str, tool_input: Dict[str, Any]) -> str:
        """Generate a deterministic action ID based on tool name and input."""
        # Create a stable hash of the tool call
        action_data = {
            "tool": tool_name,
            "input": tool_input,
        }
        action_str = json.dumps(action_data, sort_keys=True, default=str)
        return hashlib.sha256(action_str.encode()).hexdigest()[:16]

    async def awrap_tool_call(self, request, handler):
        """Intercept tool calls and check for risky operations."""
        tool_call = request.tool_call
        tool_name = tool_call.get("name", "unknown")
        tool_input = tool_call.get("args", {})

        # Check if this is a risky operation
        if not RiskClassifier.is_risky(tool_name, tool_input):
            # Safe operation, proceed normally
            return await handler(request)

        # Extract confidence if provided by worker
        confidence = tool_input.get("_confidence", None)
        if confidence is not None and self.allow_high_confidence:
            if confidence >= self.confidence_threshold:
                # High-confidence risky action, allow it
                # Remove _confidence from actual tool call
                clean_input = {k: v for k, v in tool_input.items() if k != "_confidence"}
                request.tool_call["args"] = clean_input
                return await handler(request)

        # Generate deterministic action ID
        action_id = self._generate_action_id(tool_name, tool_input)

        # Check if user has already approved this exact action
        if action_id in self.approved_ids:
            # Already approved, proceed
            return await handler(request)

        # Block execution and request approval
        classification, reason = RiskClassifier.classify(tool_name, tool_input)
        return ApprovalRequiredMessage(
            action_id=action_id,
            tool_name=tool_name,
            tool_input=tool_input,
            reason=reason or f"Risky operation: {tool_name}",
            tool_call_id=tool_call.get("id", "unknown"),
        )
