# Chrome Agent

A browser automation agent with human-in-the-loop approval for risky operations. The agent can autonomously browse the web, search information, and interact with pages, while requiring explicit approval for potentially dangerous actions.

## Features

- **Terminal Chat**: Describe a task, receive results, and ask follow-up questions in the same conversation
- **Voice Conversation**: Hear a startup greeting, speak or type tasks, and hear replies through ElevenLabs
- **Inline Approval Prompts**: Review the tool and exact arguments, then approve once or reject with a reason
- **Autonomous Web Browsing**: Navigate websites and extract information using Playwright
- **Web Search**: Query Google Flights and general web search via Serper API
- **Sandbox Filesystem**: Safe file operations in an isolated sandbox directory
- **Human-in-the-Loop Approvals**: Risky operations (file deletions, form submissions, API mutations) require explicit user approval before execution
- **Explicit Approval by Default**: Model confidence does not bypass human approval in terminal chat
- **Audit Trail**: Comprehensive logging of all approval decisions for compliance and accountability
- **One-Time Terminal Approvals**: Each risky invocation requires a new decision, even for identical actions

## Terminal Quick Start

Use Python 3.10+ and Node.js/npm (for MCP servers). Ollama is no longer required.
Install the packages from [requirements.txt](requirements.txt) into your Python
environment. Add `OPENROUTER_API_KEY` and `SERPER_API_KEY` to your local dotenv
configuration; see [.env.example](.env.example) for the available settings.

Run `uv run app.py` using that environment (or `.venv/bin/python app.py`).
The terminal asks **What would you like done?** Enter any task in plain language.
The browser opens on the first task and remains available for follow-ups.

When approval is required, the terminal shows the tool name, reason, action ID,
and exact arguments **before executing that call**:

- Enter `a` or `approve` to execute this invocation once.
- Enter `r`, `reject`, or just Enter to block it; optionally explain why.
- Rejection is sent to the worker so it can find a safe alternative or ask for guidance.
- Read-only tools and routine browsing do not prompt under the default balanced
    policy. Unknown tools and arbitrary browser code still require approval.
    Review arguments carefully, since they may contain sensitive form data.

Commands: `/help` shows help; `/new` closes the browser and starts a fresh
conversation on the next task; `/exit` quits. Ctrl+C or end-of-input exits.
Completed external actions are not undone by exiting or resetting.

Optional flags: `--criteria "Your definition of done"` sets task success criteria;
`--audit-log sandbox/approvals.json` persists approval requests, decisions, and
execution outcomes. Without that flag, events are kept in memory for the session.
`--help` lists options without starting the agent or requiring an API key.

No UI framework is required; voice uses the ElevenLabs SDK and sounddevice.
This is a terminal interface, not a graphical popup window.

### Voice conversation with ElevenLabs

Install the updated dependencies in your Python environment, for example:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

Set `ELEVENLABS_API_KEY` in your local dotenv configuration. Your key needs access
to text-to-speech and realtime speech-to-text, with sufficient quota. Optional
settings in [.env.example](.env.example) select the voice, speech models and
silence threshold. The default voice is George; set `ELEVENLABS_VOICE_ID` to a
voice available to your account to change it. Never commit or share your key.

Start `.venv/bin/python app.py` (or `uv run app.py` using that environment).
Voice is enabled automatically in an interactive terminal when configured:

1. The app says **How can I help you?** before starting the browser.
2. When **Listening...** appears, speak your task or type it and press Enter.
3. A pause of about 1.5 seconds submits the completed transcript automatically.
    The transcript is displayed; no recording command or confirmation is required.
4. The agent runs the task, prints the answer and speaks its final reply.
5. Listening resumes after playback finishes; follow-ups use the same history.

The microphone is closed while the agent works, speaks or waits for approval.
Approvals remain explicitly typed and one-time; speech cannot authorize a risky
action. Evaluator feedback and approval details remain on screen, not in speech.
This phase is turn-based: interrupting playback or speaking while the agent is
working is not supported. Typed input wins if speech and text finish together.

`--text-only` disables all audio, even with a key configured. `--speak` speaks
the greeting and replies but accepts only typed input. `--voice` explicitly
requests speech input and replies. Without these flags, piped/non-interactive
input stays text-only. Existing `/help`, `/new` and `/exit` commands still work.

**Audio setup:** Allow microphone access for the application running Python
(VS Code or your terminal) under macOS **System Settings > Privacy & Security >
Microphone**. Choose your input and output devices under **Sound**. Headphones
help avoid feedback. sounddevice normally includes PortAudio on macOS; if the
library is missing, install it with `brew install portaudio`. No FFmpeg or external
audio player is needed: capture and playback use 16 kHz mono PCM audio.

If voice setup fails, the app starts in text-only mode. A transcription or input
device failure pauses the microphone but keeps pending typed input; a playback
failure disables spoken replies without resetting the agent or history. Listening
also stops after 60 seconds without a completed transcript to bound idle usage.
Restart the app to re-enable a failed or timed-out voice channel.

**Privacy and cost:** While listening, microphone audio (including silence) is
streamed to ElevenLabs. The greeting and final reply text are also sent there.
Audio is held in memory, never saved locally, and streams close after each turn
or on exit. ElevenLabs retention policies still apply; this is not a guarantee of
zero provider retention. Voice usage consumes ElevenLabs quota or credits,
separately from the OpenRouter free-model limits. Do not speak secrets or enable
spoken replies for sensitive output without reviewing the provider's policies.

### Fewer interruptions: approval policy

`APPROVAL_POLICY=balanced` is the default. Ordinary HTTP(S) navigation, going back,
waiting for page content, listing tabs, and narrowly allowlisted clicks (previous/
next page or month, opening a calendar, rejecting optional cookies) run automatically.
Click exemptions require an exact descriptive `element` label; opaque refs alone
never qualify. Typing, form filling, generic buttons, submissions, purchases,
file changes, arbitrary browser code, and unknown operations still prompt.

Set `APPROVAL_POLICY=strict` in your local dotenv configuration to restore prompts
for browser mutations, including navigation. Restart the chat after changing it.
Both modes retain one-time approvals for gated operations, without confidence bypass.

Balanced classification is a heuristic, not a security boundary: descriptive labels
are supplied by the model, and even a normal URL or navigation control can change
server state. Obvious mutation URLs, embedded credentials, local/custom schemes,
and generic confirmation buttons are not exempt. Use strict mode for sensitive tasks.

### OpenRouter model

Both the worker and evaluator default to
`nvidia/nemotron-3-ultra-550b-a55b:free` from the
[OpenRouter free-model collection](https://openrouter.ai/collections/free-models).
OpenRouter describes it as a 550B-total / 55B-active mixture-of-experts model for
reasoning, planning, and long-running agent workflows, with up to 1M-token context
and tool calling. Model size and usage ranking alone do not guarantee better
results on every task.

- Create an API key at [OpenRouter](https://openrouter.ai/settings/keys) and set
    `OPENROUTER_API_KEY` locally. Do not share or commit it.
- Optional `OPENROUTER_MODEL` changes the worker and default evaluator.
- Optional `OPENROUTER_EVALUATOR_MODEL` selects a separate evaluator model.
- Only IDs ending in `:free`, or `openrouter/free`, are accepted. There is no paid
    fallback. Choose a model supporting tools; the evaluator uses a tool schema for
    structured verdicts rather than requiring native JSON-schema output support.
- `openrouter/free` automatically selects a compatible free model, but model
    quality and availability may vary between calls.

Free routes have $0 input/output token pricing but are capacity-limited. According
to [OpenRouter's limits documentation](https://openrouter.ai/docs/api/reference/limits),
accounts with less than $10 in lifetime credit purchases are limited to 20 requests
per minute and 50 per day; purchasing at least $10 raises the daily allowance to
1,000. Every worker, evaluator, and retry request consumes quota, so a multi-step
task can use many requests. Free models may become unavailable or rate limited;
the client retries transient errors up to twice and does not switch to paid routes.

**Privacy change:** inference now runs remotely. Conversation text, browser
snapshots, and tool results sent to the model go through OpenRouter and its serving
provider. Existing PII middleware is not a guarantee that all sensitive data is
removed; review provider data policies before using private information.

### Programmatic inline approvals

Pass an async `approval_handler` to `GoogleAgent`. It receives an `ApprovalRequest`
with `action_id`, `tool_name`, `tool_input`, and `reason`, and returns an
`ApprovalDecision(approved=True/False, reason="...")`. The middleware pauses the
original tool invocation until the callback returns, serializes parallel prompts,
and logs the request, decision, and approved execution outcome. Call
`await agent.aclose()` when finished to wait for MCP shutdown.

The dictionary-based workflow below is retained for legacy integrations without
a callback. Terminal chat uses the inline callback instead; it does not require
copying action IDs or starting another turn to approve a call.

### Tests

Run `.venv/bin/python -m unittest discover -s tests -v`. Tests use fake agents and
tools, including mocked voice services and audio devices; no API credentials,
browser, microphone or network is required. For a live voice smoke test, start the
app with your own key, check the greeting, speak a task, type a follow-up, and
verify that approval prompts accept only typed decisions. Check Ctrl+C cleanup
and `/new` conversation reset as well.

## Architecture

### Two-Stage Execution Model

```
User Task
    ↓
Worker Agent (OpenRouter Nemotron 3 Ultra — free)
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

Legacy integrations without an inline callback can explicitly opt into confidence
routing. It is disabled by default and never bypasses terminal approval:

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

#### `__init__(log_approvals=True, approval_log_file=None, approval_handler=None)`
- **log_approvals** (bool): Enable approval logging
- **approval_log_file** (str, optional): Path to JSON audit log file
- **approval_handler** (async callable, optional): Receives an approval request and returns an approval decision before tool execution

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
