"""
LLM Wrapper for TA2 Essay Assistant.
====================================
Wraps langchain_ollama.ChatOllama to:
1. Count total LLM calls made during a run.
2. Accumulate token usage (from usage_metadata or fallback estimates).
3. Track elapsed inference time.
4. Provide safe JSON extraction for weak 3B models.
"""

import json
import re
import time
from typing import Any, Dict, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from ta2.config import MODEL_NAME


class TrackedChatOllama:
    """Wrapper around ChatOllama that tracks performance metrics."""

    def __init__(self, model: str = MODEL_NAME, temperature: float = 0.7):
        self.model_name = model
        self.temperature = temperature
        self._llm = ChatOllama(model=model, temperature=temperature)
        
        # Cumulative metrics tracked across calls
        self.call_count: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_elapsed_seconds: float = 0.0

    def invoke(self, messages: List[BaseMessage] | str) -> str:
        """Invokes the model, records metrics, and returns the response content."""
        if isinstance(messages, str):
            messages = [HumanMessage(content=messages)]
        
        start_time = time.time()
        response = self._llm.invoke(messages)
        elapsed = time.time() - start_time

        # Update metrics
        self.call_count += 1
        self.total_elapsed_seconds += elapsed

        # Extract tokens from usage_metadata if available, else estimate ~4 chars/token
        usage = getattr(response, "usage_metadata", None) or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)

        if not input_tokens and messages:
            total_chars = sum(len(str(m.content)) for m in messages)
            input_tokens = max(1, total_chars // 4)
        if not output_tokens and response.content:
            output_tokens = max(1, len(str(response.content)) // 4)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        return str(response.content).strip()

    def get_metrics(self) -> Dict[str, Any]:
        """Returns a snapshot of accumulated performance metrics."""
        return {
            "calls": self.call_count,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "elapsed_seconds": round(self.total_elapsed_seconds, 2),
        }

    def reset_metrics(self) -> None:
        """Resets the metrics counters."""
        self.call_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_elapsed_seconds = 0.0


# Shared singleton or factory
def get_llm(temperature: float = 0.7) -> TrackedChatOllama:
    """Returns a tracked ChatOllama instance."""
    return TrackedChatOllama(model=MODEL_NAME, temperature=temperature)


def parse_json_safely(text: str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Safely parses JSON from LLM output.
    Weak 3B models often wrap JSON in Markdown code blocks (```json ... ```)
    or include stray commentary. This helper extracts and parses the JSON object.
    """
    if default is None:
        default = {}

    cleaned = text.strip()

    # 1. Try direct JSON parse
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # 2. Extract content from markdown ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass

    # 3. Find the first '{' and last '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            return json.loads(snippet)
        except Exception:
            pass

    return default
