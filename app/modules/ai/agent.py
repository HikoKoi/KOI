"""Agent runner and coordinator for KOI AI assistant.

Manages agent execution loop, conversation flows, and model generation.
"""
import logging
import uuid
from typing import AsyncIterator
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.ai.providers import generate_response, generate_response_stream
from app.modules.ai.context import retrieve_context

logger = logging.getLogger(__name__)


class KOIAgent:
    """Agent class representing KOI Assistant."""
    
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name

    async def chat(
        self,
        session: AsyncSession,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        user_message: str,
    ) -> tuple[str, str]:
        """Generate response for a chat turn using RAG context and tools."""
        # 1. Retrieve RAG context
        messages_payload = await retrieve_context(session, user_id, conversation_id, user_message)
        
        # Extract system prompt and construct history
        system_instruction = None
        history = []
        for msg in messages_payload:
            if msg["role"] == "system":
                system_instruction = msg["content"]
            else:
                history.append({
                    "role": "user" if msg["role"] == "user" else "model",
                    "parts": [msg["content"]]
                })

        from app.modules.ai.tools import TOOL_DEFINITIONS, execute_tool
        from app.modules.ai.providers import get_fallback_list
        import google.generativeai as genai
        from google.generativeai import types

        models_to_try = [self.model_name] + get_fallback_list(self.model_name)
        last_err = None

        for current_model in models_to_try:
            try:
                logger.info(f"KOIAgent: Attempting chat with model: {current_model}")
                model = genai.GenerativeModel(
                    current_model,
                    system_instruction=system_instruction,
                    tools=TOOL_DEFINITIONS
                )
                
                chat = model.start_chat(history=history)
                response = await chat.send_message_async(user_message)
                
                # Handle tools loop
                while response.function_calls:
                    for function_call in response.function_calls:
                        tool_name = function_call.name
                        tool_args = dict(function_call.args)
                        
                        tool_result = await execute_tool(
                            name=tool_name,
                            arguments=tool_args,
                            session=session,
                            user_id=user_id
                        )
                        
                        # Send result back
                        response = await chat.send_message_async(
                            types.Part.from_function_response(
                                name=tool_name,
                                response={"result": tool_result}
                            )
                        )
                
                return response.text, current_model
            except Exception as e:
                logger.warning(f"KOIAgent failed with model {current_model}: {e}")
                last_err = e

        raise last_err

    async def chat_stream(
        self,
        session: AsyncSession,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        user_message: str,
    ) -> AsyncIterator[dict]:
        """Stream response for a chat turn using RAG context."""
        messages_payload = await retrieve_context(session, user_id, conversation_id, user_message)
        messages_payload.append({"role": "user", "content": user_message})
        
        # Stream from provider
        async for event in generate_response_stream(messages_payload, model_name=self.model_name):
            yield event
