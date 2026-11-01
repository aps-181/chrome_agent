"""Audit logging for approval decisions and risky action tracking.

Provides structured logging of all approval requests, decisions, and outcomes
for compliance, security auditing, and accountability.
"""

import json
import os
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict
from enum import Enum


class ApprovalStatus(Enum):
    """Status of an approval request."""
    REQUESTED = "requested"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class ApprovalEvent:
    """A single approval event in the audit trail."""
    timestamp: str  # ISO 8601 format
    event_type: str  # "request", "decision", "outcome"
    action_id: str  # Unique action hash
    tool_name: str
    tool_input: Dict[str, Any]
    status: str  # ApprovalStatus value
    reason: Optional[str] = None
    user_notes: Optional[str] = None
    outcome: Optional[str] = None  # Success/failure of the action

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


class ApprovalLogger:
    """Logs approval requests and decisions for audit trails and compliance."""

    def __init__(self, log_file: Optional[str] = None, session_id: Optional[str] = None):
        """
        Args:
            log_file: Path to JSON log file. If None, logs to memory only.
            session_id: Optional session identifier for grouping related approvals.
        """
        self.log_file = log_file
        self.session_id = session_id or datetime.now().isoformat()
        self.events: List[ApprovalEvent] = []
        self._ensure_log_file()

    def _ensure_log_file(self):
        """Create log file if specified and doesn't exist."""
        if self.log_file:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_file)) or ".", exist_ok=True)
            if not os.path.exists(self.log_file):
                with open(self.log_file, "w") as f:
                    json.dump({"session_id": self.session_id, "events": []}, f, indent=2)

    def log_approval_request(
        self,
        action_id: str,
        tool_name: str,
        tool_input: Dict[str, Any],
        reason: str,
    ) -> None:
        """Log when an approval is requested for a risky action."""
        event = ApprovalEvent(
            timestamp=datetime.now().isoformat(),
            event_type="request",
            action_id=action_id,
            tool_name=tool_name,
            tool_input=tool_input,
            status=ApprovalStatus.REQUESTED.value,
            reason=reason,
        )
        self._add_event(event)

    def log_approval_decision(
        self,
        action_id: str,
        approved: bool,
        user_notes: Optional[str] = None,
    ) -> None:
        """Log when a user approves or rejects an action."""
        status = ApprovalStatus.APPROVED.value if approved else ApprovalStatus.REJECTED.value
        event = ApprovalEvent(
            timestamp=datetime.now().isoformat(),
            event_type="decision",
            action_id=action_id,
            tool_name="",  # Will be looked up from context
            tool_input={},
            status=status,
            user_notes=user_notes,
        )
        self._add_event(event)

    def log_action_outcome(
        self,
        action_id: str,
        success: bool,
        outcome_details: Optional[str] = None,
    ) -> None:
        """Log the outcome of an approved action."""
        event = ApprovalEvent(
            timestamp=datetime.now().isoformat(),
            event_type="outcome",
            action_id=action_id,
            tool_name="",  # Will be looked up from context
            tool_input={},
            status="completed",
            outcome=("success" if success else "failure") + (f": {outcome_details}" if outcome_details else ""),
        )
        self._add_event(event)

    def _add_event(self, event: ApprovalEvent) -> None:
        """Add an event to the log and persist if configured."""
        self.events.append(event)
        if self.log_file:
            self._persist_event(event)

    def _persist_event(self, event: ApprovalEvent) -> None:
        """Append event to log file."""
        try:
            with open(self.log_file, "r") as f:
                data = json.load(f)
            data["events"].append(event.to_dict())
            with open(self.log_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            # Silently fail to avoid disrupting agent execution
            print(f"Warning: Failed to persist audit event: {e}")

    def get_session_summary(self) -> Dict[str, Any]:
        """Get a summary of all approvals in this session."""
        approval_requests = [e for e in self.events if e.event_type == "request"]
        approval_decisions = [e for e in self.events if e.event_type == "decision"]
        outcomes = [e for e in self.events if e.event_type == "outcome"]

        approved = len([d for d in approval_decisions if d.status == ApprovalStatus.APPROVED.value])
        rejected = len([d for d in approval_decisions if d.status == ApprovalStatus.REJECTED.value])

        return {
            "session_id": self.session_id,
            "total_requests": len(approval_requests),
            "total_decisions": len(approval_decisions),
            "approved": approved,
            "rejected": rejected,
            "successful_outcomes": len([o for o in outcomes if "success" in o.outcome.lower()]),
            "failed_outcomes": len([o for o in outcomes if "failure" in o.outcome.lower()]),
        }

    def export_audit_trail(self, output_file: Optional[str] = None) -> Dict[str, Any]:
        """Export the complete audit trail as a dictionary."""
        trail = {
            "session_id": self.session_id,
            "exported_at": datetime.now().isoformat(),
            "summary": self.get_session_summary(),
            "events": [e.to_dict() for e in self.events],
        }

        if output_file:
            with open(output_file, "w") as f:
                json.dump(trail, f, indent=2)

        return trail

    def get_events_for_action(self, action_id: str) -> List[ApprovalEvent]:
        """Get all events related to a specific action."""
        return [e for e in self.events if e.action_id == action_id]
