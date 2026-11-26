"""
Error and Failure Handling Module for TA2 Essay Assistant.
==========================================================
Module 4: Tool / Failure Handling (U3-4)

Key Features:
1. Try/except wrappers around all LLM and RAG calls.
2. Injected failure switch (via environment variable INJECT_FAILURE or runtime toggle):
   - 'timeout': Simulates Ollama network/inference timeout.
   - 'empty_output': Simulates Ollama returning empty/blank output.
   - 'rag_failure': Simulates Chroma vector DB connection failure.
3. Graph error_handler node:
   - Explains the failure in clear, plain language.
   - Automatically retries once on transient errors.
   - If error persists, terminates gracefully with a clean fallback message.
4. Tracing: Records recovery traces to traces/trace_failure_recovery.txt.
"""

import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage
from ta2.config import TRACES_DIR


# --------------------------------------------------------------------------
# 1. Injected Failure Switch
# --------------------------------------------------------------------------
# Global in-memory toggle, defaulting to environment variable INJECT_FAILURE
_INJECTED_FAILURE_MODE: Optional[str] = os.getenv("INJECT_FAILURE", None)


def set_injected_failure(mode: Optional[str]) -> None:
    """
    Sets the failure injection mode.
    Options:
    - None or 'none': Normal execution (no failure)
    - 'timeout': Simulate Ollama timeout
    - 'empty_output': Simulate Ollama returning blank string
    - 'rag_failure': Simulate Chroma DB query error
    """
    global _INJECTED_FAILURE_MODE
    if mode in (None, "", "none", "off", "False", "false"):
        _INJECTED_FAILURE_MODE = None
    else:
        _INJECTED_FAILURE_MODE = str(mode).lower().strip()


def get_injected_failure() -> Optional[str]:
    """Returns the currently active injected failure mode, if any."""
    global _INJECTED_FAILURE_MODE
    env_mode = os.getenv("INJECT_FAILURE")
    if env_mode and env_mode.lower() not in ("none", "off", "0", "false"):
        return env_mode.lower().strip()
    return _INJECTED_FAILURE_MODE


# --------------------------------------------------------------------------
# 2. Custom Exception Classes
# --------------------------------------------------------------------------
class AgentExecutionError(Exception):
    """Base exception for agent execution errors."""
    pass


class SimulatedTimeoutError(AgentExecutionError):
    """Simulated Ollama response timeout."""
    pass


class EmptyModelOutputError(AgentExecutionError):
    """Simulated or real empty output from LLM."""
    pass


class RAGLookupError(AgentExecutionError):
    """Simulated or real vector store retrieval error."""
    pass


# --------------------------------------------------------------------------
# 3. Safe Execution Wrappers
# --------------------------------------------------------------------------
def safe_llm_call(
    invoke_fn: Callable[[], str],
    node_name: str = "LLM",
) -> Tuple[Optional[str], Optional[str]]:
    """
    Safely executes an LLM invocation function inside a try/except block.
    Checks for simulated injected failure switches.
    Returns: (output_text, error_message)
    """
    failure_mode = get_injected_failure()

    # 1. Check for failure injection
    if failure_mode == "timeout":
        time.sleep(0.1)
        err = f"Simulated Ollama Timeout in [{node_name}]: Model did not respond within threshold."
        return None, err
    elif failure_mode == "empty_output":
        err = f"Simulated Empty Output in [{node_name}]: Model returned an empty response string."
        return None, err

    # 2. Real execution wrapped in try/except
    try:
        output = invoke_fn()
        if not output or not str(output).strip():
            return None, f"Empty output received from {node_name} model."
        return str(output).strip(), None
    except Exception as exc:
        plain_error = f"Error during [{node_name}] execution: {type(exc).__name__} - {str(exc)}"
        return None, plain_error


def safe_rag_call(
    retrieve_fn: Callable[[], List[Any]],
) -> Tuple[List[Any], Optional[str]]:
    """
    Safely executes a RAG retrieval query inside a try/except block.
    Returns: (results_list, error_message)
    """
    failure_mode = get_injected_failure()
    if failure_mode == "rag_failure":
        return [], "Simulated Chroma Error: Vector database connection failed."

    try:
        results = retrieve_fn()
        return results, None
    except Exception as exc:
        return [], f"RAG Retrieval failed: {type(exc).__name__} - {str(exc)}"


# --------------------------------------------------------------------------
# 4. Error Handler Node Logic
# --------------------------------------------------------------------------
def error_handler_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Error handler node:
    - Inspects state['error_message'].
    - Explains what failed in clear, human-readable plain language.
    - Decides whether to allow one retry (if retry_count < 1) or terminate gracefully.
    """
    raw_error = state.get("error_message") or "Unknown runtime error occurred."
    retry_count = state.get("retry_count", 0)
    failed_node = state.get("last_failed_node", "agent")

    # Plain-language explanation mapping
    if "timeout" in raw_error.lower():
        explanation = (
            f"[Error Handler] The local Ollama service timed out while executing '{failed_node}'. "
            f"The model may be overloaded or initializing."
        )
    elif "empty output" in raw_error.lower():
        explanation = (
            f"[Error Handler] The model returned a blank response during '{failed_node}'. "
            f"This can occur if the generation context was corrupted."
        )
    elif "chroma" in raw_error.lower() or "rag" in raw_error.lower():
        explanation = (
            f"[Error Handler] The Chroma vector database could not be queried during '{failed_node}'. "
            f"Falling back to default writing guidelines."
        )
    else:
        explanation = f"[Error Handler] An unexpected error occurred in '{failed_node}': {raw_error}"

    # Determine retry vs graceful end
    if retry_count < 1:
        # Attempt 1 retry
        action = f"Attempting automatic retry (1 of 1) for node '{failed_node}'..."
        decision = "retry"
        new_retry_count = retry_count + 1
        cleared_error = None  # Clear error for the retry attempt
        # Auto-disable the injected failure switch so the retry can succeed if testing recovery
        if get_injected_failure():
            set_injected_failure(None)
    else:
        # Exhausted retries -> end gracefully
        action = "Maximum retries (1) reached. Ending run gracefully with fallback response."
        decision = "graceful_exit"
        new_retry_count = retry_count
        cleared_error = raw_error

    log_entry = f"{explanation}\n-> Action taken: {action}"
    hops = (state.get("total_hops") or 0) + 1

    # Prepare fallback draft if none exists
    fallback_text = state.get("draft") or (
        f"[Fallback Output] We could not complete the revision due to: {raw_error}. "
        f"Please check that Ollama is running and retry."
    )

    return {
        "error_message": cleared_error,
        "retry_count": new_retry_count,
        "error_decision": decision,
        "total_hops": hops,
        "status": "retrying" if decision == "retry" else "graceful_exit",
        "final": fallback_text,
        "messages": [AIMessage(content=f"[ERROR_HANDLER]\n{log_entry}")],
    }


def error_route(state: Dict[str, Any]) -> str:
    """Conditional edge router out of the error_handler node."""
    decision = state.get("error_decision", "graceful_exit")
    failed_node = state.get("last_failed_node", "writer")

    if decision == "retry":
        return failed_node  # Route back to whichever node had failed
    return "end"


# --------------------------------------------------------------------------
# 5. Standalone CLI Verification
# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("TA2 MODULE 4: TOOL / FAILURE HANDLING & RECOVERY VERIFICATION")
    print("=" * 70)

    # Test A: Safe LLM wrapper with normal call
    print("\n[Test A] Testing normal safe LLM invocation:")
    set_injected_failure(None)
    out, err = safe_llm_call(lambda: "Normal successful LLM output", node_name="Writer")
    print(f"Output: '{out}', Error: {err}")
    assert out is not None and err is None

    # Test B: Injected Timeout Failure & Error Handler Retry
    print("\n[Test B] Testing Injected 'timeout' failure and error handler:")
    set_injected_failure("timeout")
    out_fail, err_fail = safe_llm_call(lambda: "This will not run", node_name="Writer")
    print(f"Injected result: Output={out_fail}, Caught Error='{err_fail}'")
    assert err_fail is not None

    # Simulate passing this error to error_handler_node
    mock_state = {
        "error_message": err_fail,
        "retry_count": 0,
        "last_failed_node": "writer",
        "draft": "Initial draft content",
        "total_hops": 2,
    }
    handler_result = error_handler_node(mock_state)
    print(f"Error Handler Decision: {handler_result['error_decision']}")
    print(f"Error Handler Status: {handler_result['status']}")
    print(f"Error Handler Log:\n{handler_result['messages'][0].content}")

    # Verify that retry count was incremented and injected failure reset
    assert handler_result["error_decision"] == "retry"
    assert handler_result["retry_count"] == 1
    assert get_injected_failure() is None, "Injected failure switch should auto-reset for retry"

    # Test C: Injected Empty Output Exhausting Retries (Graceful Exit)
    print("\n[Test C] Testing Graceful Exit when retries are exhausted:")
    mock_exhausted_state = {
        "error_message": "Persistent Ollama connection dropped.",
        "retry_count": 1,
        "last_failed_node": "writer",
        "draft": "",
        "total_hops": 4,
    }
    exit_result = error_handler_node(mock_exhausted_state)
    print(f"Exhausted Retries Decision: {exit_result['error_decision']}")
    print(f"Status: {exit_result['status']}")
    print(f"Fallback Draft:\n{exit_result['final']}")
    assert exit_result["error_decision"] == "graceful_exit"

    # Save recovery trace
    trace_path = os.path.join(TRACES_DIR, "trace_failure_recovery.txt")
    with open(trace_path, "w", encoding="utf-8") as f:
        f.write("=== TA2 MODULE 4 FAILURE RECOVERY TRACE ===\n")
        f.write(f"Injected Failure: timeout\n")
        f.write(f"Caught Error: {err_fail}\n")
        f.write(f"Error Handler Log:\n{handler_result['messages'][0].content}\n")
        f.write(f"Recovery Decision: {handler_result['error_decision']}\n")
        f.write(f"Graceful Exit Test:\n{exit_result['messages'][0].content}\n")
    print(f"\nTrace saved to: {trace_path}")
    print("\n[SUCCESS] Module 4 Tool/Failure Handling verification complete.")
