"""LLM provider integrations."""

import os
import logging
from typing import Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


def get_llm_from_provider(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.7,
    **kwargs
):
    """
    Initialize and return an LLM instance based on provider.

    Supports:
    - Groq (llama, mixtral, gemma models)
    - Google (gemini models)
    - OpenRouter (various models)

    Args:
        provider: LLM provider name (reads from LLM_PROVIDER env if None)
        model_name: Model name (reads from MODEL_NAME env if None)
        temperature: Sampling temperature
        **kwargs: Additional arguments for the LLM

    Returns:
        LLM instance

    Raises:
        ValueError: If provider/model not specified or API key missing
    """
    # Get from env if not provided
    provider = provider or os.getenv("LLM_PROVIDER")
    model_name = model_name or os.getenv("MODEL_NAME")

    if not provider or not model_name:
        raise ValueError(
            "LLM_PROVIDER and MODEL_NAME must be set in .env file or provided as arguments"
        )

    logger.info(f"Initializing LLM - Provider: {provider}, Model: {model_name}")

    provider = provider.lower()

    # Groq provider
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")

        return ChatGroq(
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            **kwargs
        )

    # Google provider
    elif provider == "google":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file")

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            **kwargs
        )

    # OpenRouter provider
    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY not found in .env file")

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            **kwargs
        )

    else:
        raise ValueError(
            f"Unsupported LLM provider: {provider}. "
            f"Supported providers: groq, google, openrouter"
        )
