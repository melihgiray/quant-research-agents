"""Model selection, local model identity and secret-free failure details."""

import asyncio
import os

import httpx
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.models import Gemini
from google.genai import types
from pydantic import ValidationError

from .reporting import ReviewValidationError

LOCAL_PREFIX = "ollama_chat/"
DEFAULT_MODEL = "gemini-flash-latest"


def selected_model() -> str:
    return os.getenv("QUANT_MODEL") or DEFAULT_MODEL


def is_local(name: str) -> bool:
    return name.startswith(LOCAL_PREFIX)


def ollama_url() -> str:
    return (os.getenv("OLLAMA_API_BASE") or "http://localhost:11434").rstrip("/")


def context_tokens() -> int:
    value = int(os.getenv("QUANT_NUM_CTX") or 16384)
    if not 4096 <= value <= 262144:
        raise ValueError("QUANT_NUM_CTX must be between 4096 and 262144")
    return value


def require_model_access(name: str) -> None:
    """Fail before a run starts when its model cannot be used."""
    if is_local(name):
        try:
            import litellm  # noqa: F401
        except ImportError as error:
            raise ValueError('Local models need: pip install -e ".[local]"') from error
        context_tokens()
    elif name.startswith("ollama"):
        raise ValueError(f"Local model names must start with {LOCAL_PREFIX}")
    elif not (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() == "true"
    ):
        raise ValueError(
            "Set GOOGLE_API_KEY in your local .env before running Gemini, "
            f"or set QUANT_MODEL to a local {LOCAL_PREFIX}<model>."
        )


def build_model(name: str):
    if is_local(name):
        from google.adk.models.lite_llm import LiteLlm

        # Ollama silently drops the start of a prompt that exceeds num_ctx, and its
        # default can be smaller than a full review prompt.
        return LiteLlm(model=name, api_base=ollama_url(), num_ctx=context_tokens(), num_retries=0)
    # Up to three retries per call. They use the run timeout but not the model-call allowance.
    return Gemini(
        model=name,
        retry_options=types.HttpRetryOptions(
            attempts=4, initial_delay=4, max_delay=20, http_status_codes=[429, 503]
        ),
    )


def describe_model(name: str) -> dict:
    """Identify what will answer. A local tag can be re-pulled, so record its digest."""
    if not is_local(name):
        return {"name": name, "provider": "gemini"}
    tag = name.removeprefix(LOCAL_PREFIX)
    try:
        with httpx.Client(base_url=ollama_url(), timeout=10) as client:
            version = client.get("/api/version").raise_for_status().json()["version"]
            models = client.get("/api/tags").raise_for_status().json()["models"]
    except (httpx.HTTPError, ValueError, KeyError) as error:
        raise ValueError(f"Ollama is not answering at {ollama_url()}. Is it running?") from error
    match = next((m for m in models if m["name"] in {tag, f"{tag}:latest"}), None)
    if match is None:
        raise ValueError(f"{tag} is not downloaded. Run: ollama pull {tag}")
    details = match.get("details") or {}
    return {
        "name": name,
        "provider": "ollama",
        "digest": match.get("digest"),
        "parameter_size": details.get("parameter_size"),
        "quantization": details.get("quantization_level"),
        "ollama_version": version,
        "num_ctx": context_tokens(),
    }


def failure_details(error: BaseException) -> dict:
    """Classify an exception without saving its text, which can echo provider data."""
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    status = status if type(status) is int else None
    if isinstance(error, (LlmCallsLimitExceededError, asyncio.TimeoutError)):
        category = "limit"
    elif isinstance(error, (ReviewValidationError, ValidationError)):
        category = "invalid_output"
    elif "error parsing tool call" in str(error).lower():
        # Ollama reports a malformed tool call as HTTP 500. The model wrote it.
        category = "invalid_output"
    elif status is not None and (status in {401, 403, 404, 408, 429} or status >= 500):
        category = "provider"
    elif isinstance(error, (httpx.TransportError, ConnectionError)):
        category = "provider"
    else:
        category = "harness"
    return {"category": category, "status_code": status}
