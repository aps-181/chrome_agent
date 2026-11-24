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


async def read_message(voice=None) -> str:
    if voice is None or not voice.listening_enabled:
        return await read_input("You > ")
    typed = asyncio.create_task(read_input("You > "))
    spoken = asyncio.create_task(voice.listen())
    try:
        completed, _ = await asyncio.wait(
            {typed, spoken}, return_when=asyncio.FIRST_COMPLETED)
        if typed in completed:
            return typed.result()
        try:
            message = spoken.result()
        except Exception:
            voice.listening_enabled = False
            print("\nVoice input paused. Check microphone access, network and "
                  "ElevenLabs quota; type your message to continue.")
            return await typed
        print(f"\nYou (voice) > {message}")
        return message
    finally:
        for task in (typed, spoken):
            if not task.done():
                task.cancel()
        await asyncio.gather(typed, spoken, return_exceptions=True)


async def speak_reply(voice, text: str):
    if voice is None or not voice.speaking_enabled:
        return
    try:
        await voice.speak(text)
    except Exception:
        voice.speaking_enabled = False
        print("\nVoice playback unavailable. Check your output device and ElevenLabs "
              "configuration; replies will continue as text.")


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


async def chat(agent_factory, criteria: str = "", log_file: str = None, *, voice=None):
    agent = None
    history = []
    print("Chrome Agent")
    print(HELP)
    print("Risky actions pause here for approval. Ctrl+C exits.\n")
    try:
        print("Agent > How can I help you?")
        await speak_reply(voice, "How can I help you?")
        while True:
            try:
                message = (await read_message(voice)).strip()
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
                reply = None
                for turn in history[previous_length:]:
                    if turn["role"] == "assistant":
                        print(f"\nAgent > {turn['content']}")
                        content = turn["content"]
                        if isinstance(content, str) and not content.startswith("Evaluator:"):
                            reply = content
                if reply:
                    await speak_reply(voice, reply)
                print()
            except Exception as error:
                print(f"\nAgent error: {error}")
                print("Resetting session; external actions already performed are not undone.")
                if agent:
                    await agent.aclose()
                agent = None
                history = []
    finally:
        try:
            if agent:
                print("Closing browser and agent…")
                await agent.aclose()
        finally:
            if voice:
                await voice.aclose()
    print("Goodbye.")


def main():
    parser = argparse.ArgumentParser(description="Chat with Chrome Agent in your terminal.")
    parser.add_argument("--criteria", default="", help="Optional success criteria for tasks")
    parser.add_argument("--audit-log", default=None, help="Optional approval audit JSON path")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--voice", action="store_true", help="Enable speech input and replies")
    modes.add_argument("--speak", action="store_true", help="Speak replies with typed input only")
    modes.add_argument("--text-only", action="store_true", help="Disable microphone and speech")
    args = parser.parse_args()
    # --help works without initializing tools or requiring an API key.
    def agent_factory(**kwargs):
        from agent import GoogleAgent
        return GoogleAgent(**kwargs)

    async def start_chat():
        from dotenv import load_dotenv
        load_dotenv(override=True)
        voice = None
        if not args.text_only and (sys.stdin.isatty() or args.voice or args.speak):
            from voice import VoiceConfig, VoiceError, VoiceSession
            try:
                voice = VoiceSession(VoiceConfig.from_env())
                voice.listening_enabled = not args.speak
                print("Voice enabled. Audio and spoken replies are sent to ElevenLabs.")
            except VoiceError as error:
                print(f"Voice unavailable: {error} Continuing in text-only mode.")
        await chat(agent_factory, args.criteria,
                   str(Path(args.audit_log).expanduser()) if args.audit_log else None,
                   voice=voice)

    try:
        asyncio.run(start_chat())
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
