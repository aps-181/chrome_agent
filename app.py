"""Interactive terminal chat. Run with: uv run app.py"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from risky_action_middleware import ApprovalDecision, ApprovalRequest


HELP = "Commands: /help — help | /new — fresh conversation | /exit — quit"


async def read_input(prompt: str) -> str:
    """Wait without blocking MCP or leaving a blocked input thread on Ctrl+C."""
    loop = asyncio.get_running_loop()
    ready = loop.create_future()

    def readable():
        if not ready.done():
            ready.set_result(None)

    try:
        loop.add_reader(sys.stdin.fileno(), readable)
    except (AttributeError, NotImplementedError, OSError, ValueError):
        return await asyncio.to_thread(input, prompt)
    try:
        print(prompt, end="", flush=True)
        await ready
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        return line.rstrip("\r\n")
    finally:
        loop.remove_reader(sys.stdin.fileno())


async def request_approval(request: ApprovalRequest) -> ApprovalDecision:
    print("\n" + "=" * 64)
    print("APPROVAL REQUIRED — this tool call has not been executed")
    print(f"Tool:   {request.tool_name}\nReason: {request.reason}")
    print(f"Action: {request.action_id}")
    print(json.dumps(request.tool_input, indent=2, ensure_ascii=False, default=str))
    print("=" * 64)
    while True:
        try:
            answer = (await read_input("[a]pprove once / [r]eject (default): ")).strip().lower()
            if answer in {"a", "approve"}:
                return ApprovalDecision(True, "Approved once in terminal")
            if answer in {"", "r", "reject"}:
                reason = await read_input("Reason (optional): ")
                return ApprovalDecision(False, reason.strip() or "Rejected in terminal")
            print("Enter a to approve or r to reject. Enter alone rejects.")
        except EOFError:
            return ApprovalDecision(False, "Terminal input closed")


async def chat(agent_factory, criteria: str = "", log_file: str = None):
    agent = None
    history = []
    print("Chrome Agent — What would you like done?")
    print(HELP)
    print("Risky actions pause here for approval. Ctrl+C exits.\n")
    try:
        while True:
            try:
                message = (await read_input("You > ")).strip()
            except EOFError:
                break
            if not message:
                continue
            if message.lower() in {"/exit", "/quit"}:
                break
            if message.lower() == "/help":
                print(HELP)
                continue
            if message.lower() == "/new":
                if agent:
                    await agent.aclose()
                agent = None
                history = []
                print("Fresh conversation. Browser state and previous approvals cleared.")
                continue
            if message.startswith("/"):
                print("Unknown command. " + HELP)
                continue
            try:
                if agent is None:
                    print("Starting browser and agent…")
                    agent = agent_factory(
                        approval_handler=request_approval, approval_log_file=log_file)
                    await agent.setup()
                print("Agent > Working… (approval prompts will appear here)")
                previous_length = len(history)
                history = await agent.run_turn(message, criteria, history)
                for turn in history[previous_length:]:
                    if turn["role"] == "assistant":
                        print(f"\nAgent > {turn['content']}")
                print()
            except Exception as error:
                print(f"\nAgent error: {error}")
                print("Resetting session; external actions already performed are not undone.")
                if agent:
                    await agent.aclose()
                agent = None
                history = []
    finally:
        if agent:
            print("Closing browser and agent…")
            await agent.aclose()
    print("Goodbye.")


def main():
    parser = argparse.ArgumentParser(description="Chat with Chrome Agent in your terminal.")
    parser.add_argument("--criteria", default="", help="Optional success criteria for tasks")
    parser.add_argument("--audit-log", default=None, help="Optional approval audit JSON path")
    args = parser.parse_args()
    # --help works without initializing tools or requiring an API key.
    def agent_factory(**kwargs):
        from agent import GoogleAgent
        return GoogleAgent(**kwargs)

    try:
        asyncio.run(chat(agent_factory, args.criteria,
                         str(Path(args.audit_log).expanduser()) if args.audit_log else None))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
