"""OpenRouter model configuration shared by the worker and evaluator."""

import os

from langchain_openai import ChatOpenAI


DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def create_openrouter_model(*, evaluator: bool = False) -> ChatOpenAI:
    """Use only free model routes; never silently fall back to a paid model."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY in your environment or .env before running a task.")

    model = os.environ.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
    if evaluator:
        model = os.environ.get("OPENROUTER_EVALUATOR_MODEL", "").strip() or model
    if not (model.endswith(":free") or model == "openrouter/free"):
        raise ValueError(
            "Choose an OpenRouter model ID ending in ':free' or 'openrouter/free'. "
            "Paid models are disabled for this agent."
        )

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=0,
        timeout=120,
        max_retries=2,
        # Chat Completions is OpenRouter's OpenAI-compatible tool-calling API.
        use_responses_api=False,
        # LangChain adds parallel_tool_calls=False for structured output, but
        # this parameter is not advertised by the free Nemotron route.
        disabled_params={"parallel_tool_calls": None},
        extra_body={"provider": {"require_parameters": True}},
    )