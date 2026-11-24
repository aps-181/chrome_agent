"""Human-in-the-loop middleware for risky operations.

Intercepts dangerous tool calls (file deletions, API mutations, form submissions) and
requires human approval before execution. Maintains session-level approval cache to
avoid re-prompting for identical actions.
"""

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Optional, Dict, Any, Awaitable, Callable
from urllib.parse import urlsplit
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


@dataclass(frozen=True)
class ApprovalRequest:
    action_id: str
    tool_name: str
    tool_input: Dict[str, Any]
    reason: str


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str = ""


ApprovalHandler = Callable[[ApprovalRequest], Awaitable[ApprovalDecision]]


class RiskClassifier:
    """Classifies tool calls as risky or safe based on tool name and parameters."""

    # Tools that are universally safe (read-only operations)
    SAFE_TOOLS = {
        "google_serper",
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
    def classify(tool_name: str, tool_input: Dict[str, Any],
                 policy: str = "balanced") -> tuple[str, Optional[str]]:
        """
        Classify a tool call as 'safe', 'risky', or 'conditional'.

        Returns:
            (classification, reason) - classification is 'safe', 'risky', or 'conditional'
                                       reason is a human-readable explanation
        """
        # MCP names vary with server prefixing; current Playwright uses browser_*.
        name = tool_name
        for prefix in ("filesystem_", "playwright_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        if name.startswith("browser_"):
            name = name[len("browser_"):]
        if name in {
            "read_file", "read_text_file", "read_multiple_files", "read_media_file",
            "list_directory", "list_directory_with_sizes", "directory_tree",
            "search_files", "get_file_info", "list_allowed_directories",
            "snapshot", "get_page_state", "page_screenshot", "take_screenshot",
            "console_messages", "network_requests", "write_todos",
        } or tool_name in RiskClassifier.SAFE_TOOLS:
            return "safe", None

        if policy == "balanced" and (
            tool_name.startswith(("browser_", "playwright_"))
        ):
            if name in {"navigate_back", "wait_for"}:
                return "safe", None
            if name == "navigate":
                try:
                    url = urlsplit(str(tool_input.get("url", "")))
                except ValueError:
                    url = None
                if url and url.scheme in {"http", "https"} and url.hostname:
                    # Avoid obvious state-changing links, credential-bearing URLs,
                    # downloads and custom/local schemes. This is a UX heuristic,
                    # not a semantic guarantee about the destination server.
                    if not url.username and not url.password and not re.search(
                        r"delete|logout|signout|unsubscribe|checkout|purchase|payment|"
                        r"confirm|submit|download|authorize|oauth|transfer|execute",
                        tool_input["url"], re.IGNORECASE,
                    ):
                        return "safe", None
            if name == "tabs" and tool_input.get("action") == "list":
                return "safe", None
            if name == "click":
                # Exact descriptive labels only: never infer safety from an opaque
                # DOM ref or selector, and never allow generic OK/Confirm buttons.
                label = str(tool_input.get("element", "")).strip().casefold()
                if label in {
                    "next page", "previous page", "next month", "previous month",
                    "next month button", "previous month button", "calendar button",
                    "open calendar", "departure date", "return date",
                    "reject optional cookies", "reject all cookies",
                    "reject all cookies button", "decline optional cookies",
                    "close cookie banner",
                } and tool_input.get("button", "left") == "left" and not tool_input.get("doubleClick"):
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

        # Newly added MCP tools must not bypass approval.
        return "risky", f"Operation may change files or browser state: {tool_name}"

    @staticmethod
    def is_risky(tool_name: str, tool_input: Dict[str, Any], policy: str = "balanced") -> bool:
        """Quick check: is this tool call risky?"""
        classification, _ = RiskClassifier.classify(tool_name, tool_input, policy)
        return classification in ("risky", "conditional")


class ApprovalRequiredMessage(ToolMessage):
    """A special ToolMessage that signals approval is needed before proceeding."""

    action_id: str
    tool_name: str
    tool_input: Dict[str, Any]
    reason: str

    def __init__(
        self,
        action_id: str,
        tool_name: str,
        tool_input: Dict[str, Any],
        reason: str,
        tool_call_id: str,
        **kwargs,
    ):
        content = (
            f"🔒 APPROVAL REQUIRED\n\n"
            f"Action: {tool_name}\n"
            f"Reason: {reason}\n"
            f"Details: {tool_input}\n\n"
            f"This is a potentially risky operation. "
            f"The user must approve this action (ID: {action_id}) before it can proceed.\n"
            f"If approved, the operation will be retried."
        )

        super().__init__(content=kwargs.pop("content", content), tool_call_id=tool_call_id,
                 action_id=action_id, tool_name=tool_name,
                 tool_input=tool_input, reason=reason, **kwargs)


class ApprovalRejectedMessage(ToolMessage):
    """A special ToolMessage that signals the user rejected an action."""

    action_id: str
    tool_name: str
    reason: Optional[str] = None

    def __init__(
        self,
        action_id: str,
        tool_name: str,
        reason: Optional[str],
        tool_call_id: str,
        **kwargs,
    ):
        content = (
            f"❌ APPROVAL REJECTED\n\n"
            f"Action: {tool_name}\n"
            f"Reason: {reason or 'User rejected this action'}\n\n"
            f"The user has rejected this risky operation. "
            f"Please try an alternative approach or ask the user for guidance."
        )

        super().__init__(content=kwargs.pop("content", content), tool_call_id=tool_call_id,
                 action_id=action_id, tool_name=tool_name, reason=reason, **kwargs)


class RiskyActionMiddleware(AgentMiddleware):
    """Middleware that intercepts risky tool calls and requires human approval.

    Usage:
        middleware = RiskyActionMiddleware()
        # ... add to middleware list when creating agent ...
        # User gets prompted to approve; they provide approval_context in next turn:
        # agent.run_turn(..., approval_context={"approved_ids": ["action-hash-1", "action-hash-2"]})
    """

    def __init__(self, allow_high_confidence: bool = False, confidence_threshold: int = 85,
                 approval_handler: Optional[ApprovalHandler] = None, approval_logger=None,
                 policy: str = "balanced"):
        """
        Args:
            allow_high_confidence: If True, skip approval for high-confidence actions
            confidence_threshold: Minimum confidence (0-100) to skip approval (only if allow_high_confidence=True)
        """
        if policy not in {"balanced", "strict"}:
            raise ValueError("Approval policy must be 'balanced' or 'strict'.")
        self.policy = policy
        self.allow_high_confidence = allow_high_confidence
        self.confidence_threshold = confidence_threshold
        self.approval_handler = approval_handler
        self.approval_logger = approval_logger
        self._approval_lock = asyncio.Lock()
        # Session-level approval cache: approved action hashes that have been authorized by user
        self.approved_ids: set[str] = set()

    def set_approved_ids(self, approved_ids: list[str]):
        """Set the list of approved action IDs (called from agent when user provides approval)."""
        self.approved_ids.update(approved_ids)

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
        tool_input = {k: v for k, v in tool_call.get("args", {}).items() if k != "_confidence"}
        confidence = tool_call.get("args", {}).get("_confidence")
        request.tool_call["args"] = tool_input

        # Check if this is a risky operation
        if not RiskClassifier.is_risky(tool_name, tool_input, self.policy):
            # Safe operation, proceed normally
            return await handler(request)

        # Extract confidence if provided by worker
        if confidence is not None and self.allow_high_confidence and not self.approval_handler:
            if isinstance(confidence, (int, float)) and confidence >= self.confidence_threshold:
                # High-confidence risky action, allow it
                # Remove _confidence from actual tool call
                clean_input = {k: v for k, v in tool_input.items() if k != "_confidence"}
                request.tool_call["args"] = clean_input
                return await handler(request)

        # Generate deterministic action ID
        action_id = self._generate_action_id(tool_name, tool_input)

        if self.approval_handler:
            _, reason = RiskClassifier.classify(tool_name, tool_input, self.policy)
            approval = ApprovalRequest(action_id, tool_name, dict(tool_input), reason or tool_name)
            # Serialize approval prompts for parallel model tool calls.
            async with self._approval_lock:
                if self.approval_logger:
                    self.approval_logger.log_approval_request(
                        action_id, tool_name, tool_input, approval.reason)
                decision = await self.approval_handler(approval)
                if self.approval_logger:
                    self.approval_logger.log_approval_decision(
                        action_id, decision.approved, decision.reason)
            if not decision.approved:
                return ToolMessage(
                    content=f"User rejected '{tool_name}': {decision.reason or 'Not approved'}. "
                            "Do not retry unless the user explicitly asks. "
                            "Try a safe alternative or ask for guidance.",
                    tool_call_id=tool_call.get("id", "unknown"),
                )
            # Approval applies only to this invocation, not future identical calls.
            try:
                result = await handler(request)
            except Exception as error:
                if self.approval_logger:
                    self.approval_logger.log_action_outcome(action_id, False, str(error))
                raise
            if self.approval_logger:
                self.approval_logger.log_action_outcome(
                    action_id, getattr(result, "status", None) != "error")
            return result

        # Check if user has already approved this exact action
        if action_id in self.approved_ids:
            # Already approved, proceed
            return await handler(request)

        # Block execution and request approval
        classification, reason = RiskClassifier.classify(tool_name, tool_input, self.policy)
        return ApprovalRequiredMessage(
            action_id=action_id,
            tool_name=tool_name,
            tool_input=tool_input,
            reason=reason or f"Risky operation: {tool_name}",
            tool_call_id=tool_call.get("id", "unknown"),
        )
