import logging
import random
from collections.abc import AsyncIterator
import google.generativeai as genai
from app.config import settings

logger = logging.getLogger(__name__)

if settings.GEMINI_API_KEY:
    genai.configure(api_key=settings.GEMINI_API_KEY)

# Expanded list of supported Gemini models (aligned with AIMA)
GEMINI_MODELS = [
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite"
]


def get_fallback_list(model_name: str) -> list[str]:
    """Get fallback chain for a model, prioritizing other available models."""
    chain = []
    
    # 3.1 Pro & 2.5 Pro (High-tier models)
    if model_name == "gemini-3.1-pro-preview":
        chain = ["gemini-2.5-pro", "gemini-3-flash-preview", "gemini-2.5-flash"]
    elif model_name == "gemini-2.5-pro":
        chain = ["gemini-3.1-pro-preview", "gemini-2.5-flash", "gemini-3-flash-preview"]
        
    # Gemini 3 Flash & 3.1 Flash Lite (Mid/Low-tier models)
    elif model_name == "gemini-3-flash-preview":
        chain = ["gemini-3.1-flash-lite-preview", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
    elif model_name == "gemini-3.1-flash-lite-preview":
        chain = ["gemini-2.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash"]
        
    # Gemini 2.5 Flash & 2.5 Flash Lite
    elif model_name == "gemini-2.5-flash-lite":
        chain = ["gemini-2.5-flash", "gemini-3.1-flash-lite-preview", "gemini-3-flash-preview"]
    else:  # Default/gemini-2.5-flash
        chain = ["gemini-2.5-flash-lite", "gemini-3-flash-preview", "gemini-3.1-flash-lite-preview"]
        
    return [m for m in chain if m in GEMINI_MODELS]


def _to_gemini_contents(messages: list[dict]) -> list[dict]:
    """Convert OpenAI-style message schema to Gemini content parts."""
    gemini_messages = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            continue
        gemini_role = "user" if role == "user" else "model"
        gemini_messages.append({
            "role": gemini_role,
            "parts": [msg["content"]]
        })
    return gemini_messages


async def generate_response(
    messages: list[dict],
    model_name: str = "gemini-2.5-flash",
) -> tuple[str, str]:
    """Generate content from Gemini model with auto-fallback to backup models.
    
    Returns a tuple of (response_text, actual_model_used).
    """
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in environment.")

    # Build fallback candidates
    models_to_try = [model_name] + get_fallback_list(model_name)
    last_err = None

    for current_model in models_to_try:
        try:
            logger.info(f"Attempting response generation using model: {current_model}")
            
            system_instruction = None
            for msg in messages:
                if msg["role"] == "system":
                    system_instruction = msg["content"]
                    break

            model = genai.GenerativeModel(current_model, system_instruction=system_instruction)
            contents = _to_gemini_contents(messages)
            
            response = await model.generate_content_async(contents)
            return response.text, current_model
        except Exception as e:
            logger.warning(f"Gemini model {current_model} failed: {e}. Trying fallback...")
            last_err = e

    raise last_err


async def generate_response_stream(
    messages: list[dict],
    model_name: str = "gemini-2.5-flash",
) -> AsyncIterator[dict]:
    """Stream response from Gemini with fallback support.
    
    Yields dictionary events:
    - {"type": "model_switched", "from": str, "to": str} (emitted only on fallback)
    - {"type": "chunk", "text": str}
    - {"type": "meta", "model": str}
    """
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in environment.")

    models_to_try = [model_name] + get_fallback_list(model_name)
    last_err = None

    for i, current_model in enumerate(models_to_try):
        try:
            logger.info(f"Attempting stream response using model: {current_model}")
            
            system_instruction = None
            for msg in messages:
                if msg["role"] == "system":
                    system_instruction = msg["content"]
                    break

            model = genai.GenerativeModel(current_model, system_instruction=system_instruction)
            contents = _to_gemini_contents(messages)
            
            response = await model.generate_content_async(contents, stream=True)
            
            # Emit switch event if fallback was triggered at start of stream
            if i > 0:
                logger.warning(f"Auto-fallback activated. Switched from {model_name} to {current_model}")
                yield {
                    "type": "model_switched",
                    "from": model_name,
                    "to": current_model
                }

            async for chunk in response:
                if chunk.text:
                    yield {"type": "chunk", "text": chunk.text}

            # Emit final metadata event indicating model that completed the request
            yield {"type": "meta", "model": current_model}
            return

        except Exception as e:
            logger.warning(f"Gemini stream model {current_model} failed on startup: {e}")
            last_err = e

    raise last_err
