import os
import uuid
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    TodoListMiddleware,
)
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from model_config import create_openrouter_model
from prompts import EVALUATOR_PROMPT, WORKER_PROMPT
from risky_action_middleware import (
    RiskyActionMiddleware, ApprovalRequiredMessage, ApprovalRejectedMessage, ApprovalHandler,
)
from audit_logger import ApprovalLogger

load_dotenv(override=True)

HERE = os.path.dirname(os.path.abspath(__file__))
SANDBOX = os.path.join(HERE, "sandbox")
MAX_ATTEMPTS = 3


class EvaluatorOutput(BaseModel):
    feedback: str = Field(description="Feedback on the assistant's response")
    success_criteria_met: bool = Field(description="Whether the success criteria have been met")
    user_input_needed: bool = Field(
        description="True if the assistant has a question, needs clarification, or is stuck and needs the user"
    )


class TolerateToolErrors(AgentMiddleware):
    """Hand tool failures back to the model as a message so it can recover, rather than
    crashing the run. Tools that touch the outside world, like a browser, fail now and then."""

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except Exception as error:
            return ToolMessage(
                content=f"That tool call failed: {error}. Try another approach.",
                tool_call_id=request.tool_call["id"],
            )


class GoogleAgent:
    def __init__(self, log_approvals: bool = True, approval_log_file: Optional[str] = None,
                 approval_handler: Optional[ApprovalHandler] = None):
        """
        Args:
            log_approvals: Whether to log approval events
            approval_log_file: Path to approval audit log file (optional)
        """
        self.agent_id = str(uuid.uuid4())
        self.memory = InMemorySaver()
        self.tools = None
        self.sessions = None
        self.worker = None
        self.evaluator = None
        self.task = ""
        self.success_criteria = ""
        self.attempts = 0
        self.todos = []
        self.approval_logger = ApprovalLogger(log_file=approval_log_file) if log_approvals else None
        self.risky_action_middleware = RiskyActionMiddleware(
            approval_handler=approval_handler, approval_logger=self.approval_logger,
            policy=os.environ.get("APPROVAL_POLICY", "balanced").strip().lower())

    async def setup(self):
        # Validate model configuration before starting any MCP subprocesses.
        worker_model = create_openrouter_model()
        evaluator_model = create_openrouter_model(evaluator=True)
        # Use a tool schema rather than JSON-schema response_format: the selected
        # model supports tools, but not every free provider supports response_format.
        self.evaluator = evaluator_model.with_structured_output(
            EvaluatorOutput, method="function_calling")
        from google_agent_tools import get_all_tools

        os.makedirs(SANDBOX, exist_ok=True)
        self.tools, self.sessions = await get_all_tools(SANDBOX)
        self.worker = create_agent(
            model=worker_model,
            tools=self.tools,
            system_prompt=f"{WORKER_PROMPT}\nToday is {datetime.now():%A %d %B %Y}.",
            middleware=[
                TolerateToolErrors(),
                self.risky_action_middleware,
                TodoListMiddleware(),
                PIIMiddleware("email"),
                PIIMiddleware("credit_card", apply_to_tool_results=True),
                ModelCallLimitMiddleware(run_limit=30)
            ],
            checkpointer=self.memory,
        )

    async def evaluate(
        self, message: str, success_criteria: str, last_reply: str, tools_used: list[str]
    ) -> EvaluatorOutput:
        prompt = EVALUATOR_PROMPT.format(
            message=message,
            success_criteria=success_criteria,
            tools_used=", ".join(tools_used) or "none",
            last_reply=last_reply,
        )
        return await self.evaluator.ainvoke(prompt)

    async def run_turn(
        self,
        message: str,
        success_criteria: str,
        history: list,
        approval_context: Optional[dict] = None,
        rejection_context: Optional[dict] = None,
    ) -> list:
        """One turn of conversation: the worker attempts the task and the evaluator checks it,
        retrying with feedback up to MAX_ATTEMPTS.

        Args:
            message: The user's task message
            success_criteria: What constitutes success
            history: Previous conversation history
            approval_context: Dict with 'approved_ids' key containing list of action IDs the user has approved
            rejection_context: Dict with 'rejected_id' and optional 'reason' for rejected actions
        """
        self.task = message
        self.success_criteria = success_criteria or "The answer should be clear, correct and complete"
        self.attempts = 0
        self.todos = []

        # Update middleware with approved IDs from user
        if approval_context and "approved_ids" in approval_context:
            self.risky_action_middleware.set_approved_ids(approval_context["approved_ids"])

        # Handle rejection context by converting to a message
        if rejection_context:
            rejected_id = rejection_context.get("rejected_id")
            reason = rejection_context.get("reason", "Action rejected")
            rejection_message = (
                f"The user has rejected the action (ID: {rejected_id}) with reason: {reason}. "
                f"Please try an alternative approach or ask for clarification."
            )
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": rejection_message,
                    }
                ]
            }
            return await self._advance(payload, history + [{"role": "user", "content": rejection_message}])

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": f"{message}\n\nThe success criteria for this task are: {self.success_criteria}",
                }
            ]
        }
        return await self._advance(payload, history + [{"role": "user", "content": message}])

    async def _advance(self, payload, history: list) -> list:
        config = {"configurable": {"thread_id": self.agent_id}}
        while True:
            result = None
            async for result in self.worker.astream(payload, config=config, stream_mode="values"):
                self.todos = result.get("todos", self.todos)

            reply = result["messages"][-1].content
            tools_used = [
                call["name"] for m in result["messages"] for call in (getattr(m, "tool_calls", None) or [])
            ]

            # Check if there's an ApprovalRequiredMessage in the response
            approval_required_messages = [
                m for m in result["messages"]
                if isinstance(m, ApprovalRequiredMessage)
            ]

            if approval_required_messages:
                # Approval is needed; return to user with details
                approval_msg = approval_required_messages[0]

                # Log the approval request
                if self.approval_logger:
                    self.approval_logger.log_approval_request(
                        action_id=approval_msg.action_id,
                        tool_name=approval_msg.tool_name,
                        tool_input=approval_msg.tool_input,
                        reason=approval_msg.reason,
                    )

                feedback = (
                    f"🔒 Approval Required\n\n"
                    f"The agent needs your approval before proceeding:\n\n"
                    f"Action: {approval_msg.tool_name}\n"
                    f"Reason: {approval_msg.reason}\n"
                    f"Details: {approval_msg.tool_input}\n"
                    f"Action ID: {approval_msg.action_id}\n\n"
                    f"To approve this action, provide: approval_context={{'approved_ids': ['{approval_msg.action_id}']}}\n"
                    f"To reject this action, provide: rejection_context={{'rejected_id': '{approval_msg.action_id}', 'reason': 'your reason here'}}"
                )
                return history + [
                    {"role": "assistant", "content": reply},
                    {"role": "assistant", "content": f"Evaluator: {feedback}"},
                ]

            # Check if there's an ApprovalRejectedMessage in the response
            approval_rejected_messages = [
                m for m in result["messages"]
                if isinstance(m, ApprovalRejectedMessage)
            ]

            if approval_rejected_messages:
                # User rejected the action; this is treated as feedback for the worker to try alternatives
                rejected_msg = approval_rejected_messages[0]
                if self.approval_logger:
                    self.approval_logger.log_approval_decision(
                        action_id=rejected_msg.action_id,
                        approved=False,
                        user_notes=rejected_msg.reason,
                    )
                # Continue the loop to let worker see the rejection message and try alternatives
                payload = {
                    "messages": [
                        {
                            "role": "user",
                            "content": f"User rejected the '{rejected_msg.tool_name}' action with reason: {rejected_msg.reason}. "
                            f"Please try an alternative approach.",
                        }
                    ]
                }
                continue

            self.attempts += 1
            verdict = await self.evaluate(self.task, self.success_criteria, reply, tools_used)
            if verdict.success_criteria_met or verdict.user_input_needed or self.attempts >= MAX_ATTEMPTS:
                return history + [
                    {"role": "assistant", "content": reply},
                    {"role": "assistant", "content": f"Evaluator: {verdict.feedback}"},
                ]
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Your last response did not meet the success criteria. "
                        f"Here is the feedback: {verdict.feedback}. Please keep working and address it.",
                    }
                ]
            }

    def cleanup(self):
        """Shut down the MCP servers; the browser window closes."""
        if self.sessions:
            self.sessions.stop()

    async def aclose(self):
        """Wait for MCP sessions to close before the event loop shuts down."""
        if self.sessions:
            await self.sessions.aclose()
