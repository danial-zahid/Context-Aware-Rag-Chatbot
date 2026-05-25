# =====================================================
# llm.py — Ollama LLM Integration (Phase 7)
# =====================================================
# This module connects to the Ollama local LLM server.
#
# What is Ollama?
# ---------------
# Ollama lets you run Large Language Models (LLMs) locally
# on your own computer. No internet or API keys needed!
#
# Supported models:
#   - mistral (primary — fast, good quality)
#   - llama3 (fallback — Meta's model)
#   - gemma (fallback — Google's model)
#
# Prerequisites:
#   1. Install Ollama: https://ollama.ai
#   2. Pull a model: ollama pull mistral
#   3. Ollama runs as a local server on port 11434
# =====================================================

from langchain_ollama import ChatOllama

from utils.helpers import setup_logger

logger = setup_logger("llm")

# Model priority list — try each in order
# If the first model isn't available, try the next one
MODEL_PRIORITY = ["mistral", "llama3", "gemma"]

# Ollama server URL (default local)
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm(
    model_name: str = None,
    temperature: float = 0.3,
    base_url: str = OLLAMA_BASE_URL,
) -> ChatOllama:
    """
    Create and return an Ollama LLM instance.

    Temperature controls creativity:
    - 0.0 = very deterministic, factual responses
    - 0.3 = slightly creative but mostly factual (our default)
    - 1.0 = very creative, may hallucinate

    We use a low temperature (0.3) because RAG chatbots
    should give accurate, document-based answers.

    Args:
        model_name: Ollama model to use (default: tries MODEL_PRIORITY)
        temperature: Controls response randomness (0.0–1.0)
        base_url: Ollama server URL

    Returns:
        ChatOllama LLM instance

    Raises:
        ConnectionError: If Ollama server is not running
        ValueError: If no model is available
    """
    # If a specific model is requested, try just that one
    if model_name:
        models_to_try = [model_name]
    else:
        models_to_try = MODEL_PRIORITY

    # Try each model in priority order
    for model in models_to_try:
        try:
            logger.info(f"🔄 Connecting to Ollama model: {model}")

            llm = ChatOllama(
                model=model,
                temperature=temperature,
                base_url=base_url,
            )

            # Test the connection by sending a simple message
            # This verifies that Ollama is running and the model exists
            llm.invoke("Hi")

            logger.info(f"✅ Connected to model: {model}")
            return llm

        except Exception as e:
            logger.warning(f"⚠️ Model '{model}' not available: {e}")
            continue

    # If we get here, no model worked
    error_msg = (
        "❌ Could not connect to any Ollama model. "
        "Please ensure:\n"
        "  1. Ollama is installed (https://ollama.ai)\n"
        "  2. Ollama is running (start the Ollama app)\n"
        "  3. A model is pulled (run: ollama pull mistral)\n"
        f"  4. Tried models: {models_to_try}"
    )
    logger.error(error_msg)
    raise ConnectionError(error_msg)


def get_available_model_name(base_url: str = OLLAMA_BASE_URL) -> str:
    """
    Check which model is available without creating a full LLM.

    Tries each model in MODEL_PRIORITY order.

    Returns:
        Name of the first available model, or 'none' if none found
    """
    for model in MODEL_PRIORITY:
        try:
            llm = ChatOllama(model=model, base_url=base_url)
            llm.invoke("test")
            return model
        except Exception:
            continue
    return "none"


# =====================================================
# Quick Test
# =====================================================
if __name__ == "__main__":
    try:
        llm = get_llm()
        response = llm.invoke("Say hello in one sentence.")
        print(f"\n--- LLM Test ---")
        print(f"Response: {response.content}")
    except ConnectionError as e:
        print(f"\n{e}")
