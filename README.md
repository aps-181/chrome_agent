# Chrome Agent

A browser automation agent with human-in-the-loop approval for risky operations. The agent can autonomously browse the web, search information, and interact with pages, while requiring explicit approval for potentially dangerous actions.

## Features

- **Autonomous Web Browsing**: Navigate websites and extract information using Playwright
- **Web Search**: Query Google Flights and general web search via Serper API
- **Sandbox Filesystem**: Safe file operations in an isolated sandbox directory
- **Human-in-the-Loop Approvals**: Risky operations (file deletions, form submissions, API mutations) require explicit user approval before execution
- **Confidence-Based Routing**: High-confidence actions skip approval; low-confidence risky actions request approval
- **Audit Trail**: Comprehensive logging of all approval decisions for compliance and accountability
- **Session Caching**: Intelligent approval caching prevents re-prompting for identical actions within a session

## Architecture

### Two-Stage Execution Model

```
User Task
    ↓
Worker Agent (Ollama Gemma4)
    ↓
Middleware Stack
├─ TolerateToolErrors (graceful error recovery)
├─ RiskyActionMiddleware (approval gating)
├─ TodoListMiddleware (subtask tracking)
├─ PIIMiddleware (data masking)
└─ ModelCallLimitMiddleware (loop prevention)
    ↓
Tools (Browser, Filesystem, Search)
    ↓
Evaluator Agent (LLM-based validation)
    ↓
Success Criteria Met? → Return Result
User Input Needed? → Wait for Approval/Input
Max Attempts Reached? → Return Best Effort
```

### RiskyActionMiddleware

Intercepts tool calls before execution and classifies them as safe, risky, or conditional:

**Safe Operations** (execute without approval):
- `playwright_page_screenshot` - Take page screenshots
- `filesystem_read_file` - Read files
- `google_serper_run` - Web search

**Risky Operations** (require approval):
- `filesystem_delete_file` / `filesystem_delete_directory` - File deletion
- `filesystem_write_file` / `filesystem_edit_text_file` - File write operations
- `playwright_click` - Browser clicks (can trigger submissions/payments)
- `playwright_fill` - Form filling
- `playwright_press` - Keyboard presses on sensitive buttons

## Human-in-the-Loop Approval Workflow

### Step 1: Approval Request

When the agent attempts a risky operation, the middleware intercepts it:

```python
# Agent tries to delete a file
agent.run_turn("Delete the old config file", success_criteria="File deleted")
# Returns: Approval Required (Action ID: abc123def456)
```

### Step 2: User Review

The system returns detailed information about the requested action:

```
🔒 Approval Required

The agent needs your approval before proceeding:

Action: filesystem_delete_file
Reason: Deleting /sandbox/config.json
Details: {'path': '/sandbox/config.json'}
Action ID: d2d1ca053187e345

To approve: approval_context={'approved_ids': ['d2d1ca053187e345']}
To reject: rejection_context={'rejected_id': 'd2d1ca053187e345', 'reason': 'Keep this file'}
```

### Step 3: User Decision

Users provide explicit approval or rejection:

```python
# Approve the action
history = await agent.run_turn(
    "Continue",
    success_criteria="File deleted",
    history=history,
    approval_context={'approved_ids': ['d2d1ca053187e345']}
)

# Or reject and provide alternative
history = await agent.run_turn(
    "Continue",
    success_criteria="File deleted",
    history=history,
    rejection_context={
        'rejected_id': 'd2d1ca053187e345',
        'reason': 'Keep this file; try backing it up instead'
    }
)
```

### Step 4: Action Execution

Once approved, the middleware allows the action to proceed. For rejected actions, the worker receives feedback and can try alternative approaches.

## Confidence-Based Routing

The worker can optionally provide confidence levels (0-100) for risky actions:

```python
# High confidence (95) - auto-approves if above threshold (default: 85)
tool_input = {"path": "/sandbox/temp.log", "_confidence": 95}

# Low confidence (30) - still requires approval
tool_input = {"path": "/sandbox/temp.log", "_confidence": 30}
```

**Worker Prompt Guidance**:
> "When performing risky operations, include your confidence level (0-100) in the tool call by adding `_confidence` parameter. High-confidence actions may skip approval for efficiency, while low-confidence risky actions will request approval."

## Configuration

### Create Agent with Approval Logging

```python
from agent import GoogleAgent

# Enable approval logging to a JSON file
agent = GoogleAgent(
    log_approvals=True,
    approval_log_file="/path/to/audit.json"
)

await agent.setup()
```

### Middleware Configuration

Adjust approval thresholds:

```python
from risky_action_middleware import RiskyActionMiddleware

# Require approval for all risky actions, ignore confidence
middleware = RiskyActionMiddleware(
    allow_high_confidence=False  # Disable confidence-based auto-approval
)

# Raise confidence threshold to 90 (default: 85)
middleware = RiskyActionMiddleware(
    allow_high_confidence=True,
    confidence_threshold=90
)
```

## Audit Trail

All approval events are logged for compliance and security auditing:

### Log File Format

```json
{
  "session_id": "2026-10-31T14:23:45.123456",
  "events": [
    {
      "timestamp": "2026-10-31T14:23:45.234567",
      "event_type": "request",
      "action_id": "d2d1ca053187e345",
      "tool_name": "filesystem_delete_file",
      "tool_input": {"path": "/sandbox/config.json"},
      "status": "requested",
      "reason": "Deleting /sandbox/config.json"
    },
    {
      "timestamp": "2026-10-31T14:24:10.345678",
      "event_type": "decision",
      "action_id": "d2d1ca053187e345",
      "tool_name": "",
      "tool_input": {},
      "status": "approved",
      "user_notes": "Verified it's an old file"
    },
    {
      "timestamp": "2026-10-31T14:24:12.456789",
      "event_type": "outcome",
      "action_id": "d2d1ca053187e345",
      "tool_name": "",
      "tool_input": {},
      "status": "completed",
      "outcome": "success: File deleted successfully"
    }
  ]
}
```

### Programmatic Access

```python
from audit_logger import ApprovalLogger

# Get session summary
summary = agent.approval_logger.get_session_summary()
# {
#   'session_id': '...',
#   'total_requests': 3,
#   'total_decisions': 3,
#   'approved': 2,
#   'rejected': 1,
#   'successful_outcomes': 2,
#   'failed_outcomes': 0
# }

# Export complete audit trail
trail = agent.approval_logger.export_audit_trail(output_file="audit_report.json")

# Get events for specific action
events = agent.approval_logger.get_events_for_action("d2d1ca053187e345")
```

## Usage Example

```python
import asyncio
from agent import GoogleAgent

async def main():
    agent = GoogleAgent(
        log_approvals=True,
        approval_log_file="audit.json"
    )
    await agent.setup()

    try:
        history = []
        
        # First task: Browse and search
        message = "Search for flight prices from Bangalore to Kochi on Oct 21"
        history = await agent.run_turn(message, "Find top 3 flight prices", history)
        
        # If approval is needed, the system will wait
        if "Approval Required" in str(history):
            # User approves the action
            history = await agent.run_turn(
                "Approved",
                "Find top 3 flight prices",
                history,
                approval_context={'approved_ids': ['action-id-from-response']}
            )
        
        # Display results
        for turn in history:
            print(f"[{turn['role']}] {turn['content']}\n")
        
        # Export audit trail
        agent.approval_logger.export_audit_trail("approval_audit.json")
        
    finally:
        agent.cleanup()

if __name__ == "__main__":
    asyncio.run(main())
```

## API Reference

### GoogleAgent

#### `__init__(log_approvals=True, approval_log_file=None)`
- **log_approvals** (bool): Enable approval logging
- **approval_log_file** (str, optional): Path to JSON audit log file

#### `async setup()`
Initialize the agent, tools, and MCP sessions.

#### `async run_turn(message, success_criteria, history, approval_context=None, rejection_context=None)`
Execute one turn of the agent with optional approval/rejection context.

- **message** (str): User task description
- **success_criteria** (str): What constitutes task completion
- **history** (list): Conversation history
- **approval_context** (dict, optional): `{'approved_ids': [list of action IDs to approve]}`
- **rejection_context** (dict, optional): `{'rejected_id': 'action-id', 'reason': 'optional reason'}`

Returns: Updated conversation history with agent response and evaluator feedback

#### `cleanup()`
Shut down MCP servers and close the browser.

### RiskyActionMiddleware

#### `set_approved_ids(approved_ids: list[str])`
Set the list of action IDs that have been approved by the user.

#### `_generate_action_id(tool_name: str, tool_input: dict) -> str`
Generate a deterministic ID for an action (hash of tool name + input).

### ApprovalLogger

#### `log_approval_request(action_id, tool_name, tool_input, reason)`
Log a request for approval.

#### `log_approval_decision(action_id, approved, user_notes=None)`
Log a user's approval or rejection decision.

#### `log_action_outcome(action_id, success, outcome_details=None)`
Log the outcome (success/failure) of an approved action.

#### `get_session_summary() -> dict`
Get a summary of all approvals in the session.

#### `export_audit_trail(output_file=None) -> dict`
Export the complete audit trail and optionally save to a file.

## Security Considerations

- **Deterministic Action IDs**: Actions are identified by a hash of the tool name and input, making them deterministic within a session
- **Session-Scoped Cache**: Approvals are cached only for the current session and agent instance
- **Explicit Approval**: No automatic execution of risky operations; all require explicit user action
- **Audit Trail**: Complete logging enables forensic review and compliance verification
- **Confidence Thresholds**: Can be configured to require approval even for high-confidence operations

## Troubleshooting

### Approval cache not working
Ensure the same `GoogleAgent` instance is used across multiple `run_turn()` calls.

### Approvals not being logged
Check that `log_approvals=True` and the log file path is writable. Verify the audit logger instance exists with `agent.approval_logger`.

### Agent keeps re-asking for approval
This is expected behavior if actions differ. Action IDs are based on the exact tool name and input, so different paths or parameters generate different IDs and require separate approvals.

## Future Improvements

- **Approval Groups**: Batch-approve multiple similar actions
- **Approval Policies**: Define rules for automatic approval based on action type/parameters
- **Time-Limited Approvals**: Expire approvals after a certain time period
- **Feedback Loop Integration**: Rejection reasons automatically fed back to the evaluator for better decision-making
- **Confidence Threshold Tuning**: Automatic adjustment based on approval patterns
