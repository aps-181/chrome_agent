"""Run the Google Agent from code, no UI. Run with: uv run app.py"""

import asyncio

from agent import GoogleAgent


async def main():
    agent = GoogleAgent()
    await agent.setup()
    try:
        history = []
        message = "What are the top 3 cheapest flight prices from Bangalore to Kochi on 21 October, I prefer evening flights?"
        success_criteria = "The answer should include the prices of the top 3 flights from Bangalore to Kochi for 21 October 2026"
        history = await agent.run_turn(message, success_criteria, history)
        for turn in history:
            print(f"[{turn['role']}] {turn['content']}\n")
    finally:
        print("Cleaning up Google Agent...")
        agent.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
