"""
TA2 Essay Assistant - LangGraph Workflow with Short-Term Memory Checkpointer
=============================================================================
Module 1: Short-Term Memory (U3-1)

Key Features:
1. Compiled with SqliteSaver checkpointer for thread-level state persistence.
2. Multi-turn follow-ups ("make it shorter", "now more formal") refer back to
   the existing draft stored in the thread's checkpoint.
3. Amnesia demonstration flag: generates a new thread_id per turn to prove the
   absence of memory side-by-side with normal memory runs.
4. Checkpoint resumption: state pauses at an interrupt() checkpoint and can be
   resumed across process calls using Command(resume=...).
"""

import os
import sqlite3
import uuid
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.types import Command, interrupt

from ta2.agents import (
    ROLE_SPECS,
    editor_role,
    guard_role,
    reviewer_role,
    supervisor_decision,
    writer_role,
)
from ta2.config import CHECKPOINTS_DB_PATH, MAX_HOPS, MAX_REVISIONS
from ta2.errors import error_handler_node, error_route, safe_llm_call, safe_rag_call
from ta2.llm import get_llm, parse_json_safely
from ta2.memory_store import get_memory_store
from ta2.rag import retrieve_rubric


# --------------------------------------------------------------------------
# 1. State Definition
# --------------------------------------------------------------------------
class EssayState(MessagesState):
    """
    Extends MessagesState to maintain workflow state across rounds and turns.
    Saved to SQLite checkpointer automatically at every step.
    """
    user_id: Optional[str]
    topic: str
    draft: str
    critique: str
    final: str
    needs_revision: bool
    revision_count: int
    total_hops: int
    user_instruction: Optional[str]
    status: str
    human_feedback: Optional[str]
    human_action: Optional[str]
    error_message: Optional[str]
    retry_count: int
    last_failed_node: Optional[str]
    error_decision: Optional[str]
    reviewer_verdict: Optional[str]
    cited_sections: Optional[List[str]]
    retrieved_rubric_previews: Optional[List[Dict[str, Any]]]
    routing_log: Optional[List[str]]
    guard_enabled: bool
    guard_passed: bool


# --------------------------------------------------------------------------
# 2. Checkpointer Initialization
# --------------------------------------------------------------------------
_db_conn: Optional[sqlite3.Connection] = None
_checkpointer: Optional[SqliteSaver] = None


def get_checkpointer(db_path: str = CHECKPOINTS_DB_PATH) -> SqliteSaver:
    """Creates or returns a persistent SQLite checkpointer."""
    global _db_conn, _checkpointer
    if _checkpointer is None:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        _db_conn = sqlite3.connect(db_path, check_same_thread=False)
        _checkpointer = SqliteSaver(_db_conn)
        _checkpointer.setup()
    return _checkpointer


# --------------------------------------------------------------------------
# 3. Graph Nodes (Role Agents)
# --------------------------------------------------------------------------
def guard_node(state: EssayState) -> Dict[str, Any]:
    return guard_role(state)


def writer_node(state: EssayState) -> Dict[str, Any]:
    return writer_role(state)


def reviewer_node(state: EssayState) -> Dict[str, Any]:
    return reviewer_role(state)


def editor_node(state: EssayState) -> Dict[str, Any]:
    return editor_role(state)


def human_approval_node(state: EssayState) -> Dict[str, Any]:
    """
    Oversight node:
    Uses LangGraph interrupt() to pause execution and await human approval.
    When resumed with Command(resume=...), continues to finalize or re-edit.
    Accepts resume value as a dict {'action': 'approve'|'reject', 'comment': '...'} or string.
    """
    decision = interrupt({
        "message": "Essay ready for human review.",
        "draft": state.get("draft", ""),
        "revisions": state.get("revision_count", 0),
    })

    hops = (state.get("total_hops") or 0) + 1

    action = "approve"
    comment = ""
    if isinstance(decision, dict):
        action = str(decision.get("action", "approve")).lower()
        comment = str(decision.get("comment", "")).strip()
    elif isinstance(decision, str):
        if "reject" in decision.lower():
            action = "reject"
            comment = decision
        else:
            action = "approve"
            comment = decision

    feedback_text = comment if comment else ("Approved by human reviewer." if action == "approve" else "Rejected without comment.")
    status = "approved" if action == "approve" else "rejected_by_human"

    return {
        "human_feedback": feedback_text,
        "human_action": action,
        "total_hops": hops,
        "status": status,
        "messages": [AIMessage(content=f"[HUMAN_OVERSIGHT: {action.upper()}]\n{feedback_text}")],
    }


# --------------------------------------------------------------------------
# 4. Supervisor & Error Routing Logic
# --------------------------------------------------------------------------
def route_guard(state: EssayState) -> Literal["writer", "end"]:
    """Routes to writer if guard inspection passes, else terminates."""
    if not state.get("guard_passed", True):
        return "end"
    return "writer"


def route_after_writer(state: EssayState) -> Literal["error_handler", "reviewer"]:
    """Routes to error_handler if writer failed, else to reviewer."""
    if state.get("error_message"):
        return "error_handler"
    return "reviewer"


def route_after_reviewer(state: EssayState) -> Literal["error_handler", "editor", "approval", "end"]:
    """Routes to error_handler if reviewer failed, else checks supervisor caps."""
    if state.get("error_message"):
        return "error_handler"
    return supervisor_route(state)


def route_after_editor(state: EssayState) -> Literal["error_handler", "reviewer"]:
    """Routes to error_handler if editor failed, else to reviewer."""
    if state.get("error_message"):
        return "error_handler"
    return "reviewer"


def supervisor_route(state: EssayState) -> Literal["editor", "approval", "error_handler", "end"]:
    """
    Supervisor routing decision:
    Evaluates state, logs an annotated decision trace, and returns next target.
    """
    target, reason = supervisor_decision(state)
    hops = state.get("total_hops", 0)
    print(f"\n[SUPERVISOR ROUTE] Hop {hops}: {reason}")
    return target


def post_approval_route(state: EssayState) -> Literal["editor", "end"]:
    """Routes based on human approval feedback. On Reject, routes to Editor."""
    action = (state.get("human_action") or "").lower()
    revisions = state.get("revision_count", 0)
    hops = state.get("total_hops", 0)

    if action == "reject" and revisions < MAX_REVISIONS and hops < MAX_HOPS:
        print(f"\n[SUPERVISOR] Human rejected draft with feedback: '{state.get('human_feedback')}'. Routing to Editor.")
        return "editor"
    return "end"


# --------------------------------------------------------------------------
# 5. Graph Builder
# --------------------------------------------------------------------------
def build_graph(checkpointer: Optional[SqliteSaver] = None):
    """Compiles the StateGraph with the SQLite checkpointer and error handler."""
    if checkpointer is None:
        checkpointer = get_checkpointer()

    builder = StateGraph(EssayState)

    builder.add_node("guard", guard_node)
    builder.add_node("writer", writer_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("editor", editor_node)
    builder.add_node("approval", human_approval_node)
    builder.add_node("error_handler", error_handler_node)

    builder.set_entry_point("guard")

    # Edge from guard
    builder.add_conditional_edges(
        "guard",
        route_guard,
        {
            "writer": "writer",
            "end": END,
        },
    )

    # Conditional edge from writer (error check)
    builder.add_conditional_edges(
        "writer",
        route_after_writer,
        {
            "error_handler": "error_handler",
            "reviewer": "reviewer",
        },
    )

    # Conditional edge from reviewer (error check & supervisor)
    builder.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {
            "error_handler": "error_handler",
            "editor": "editor",
            "approval": "approval",
            "end": END,
        },
    )

    # Conditional edge from editor (error check)
    builder.add_conditional_edges(
        "editor",
        route_after_editor,
        {
            "error_handler": "error_handler",
            "reviewer": "reviewer",
        },
    )

    # Conditional edge from error_handler (retry or graceful end)
    builder.add_conditional_edges(
        "error_handler",
        error_route,
        {
            "writer": "writer",
            "reviewer": "reviewer",
            "editor": "editor",
            "end": END,
        },
    )

    # Human approval check
    builder.add_conditional_edges(
        "approval",
        post_approval_route,
        {
            "editor": "editor",
            "end": END,
        },
    )

    return builder.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------
# 6. High-Level Helper Functions (Multi-turn, Amnesia, Resumption)
# --------------------------------------------------------------------------
def run_turn(
    user_input: str,
    thread_id: Optional[str] = None,
    user_id: str = "default_user",
    use_memory: bool = True,
    guard_enabled: bool = True,
    auto_approve: bool = True,
) -> Dict[str, Any]:
    """
    Runs one turn of the essay assistant.

    Parameters:
    - user_input: topic (turn 1) or follow-up instruction (turn 2+).
    - thread_id: conversation identifier. Re-used across turns if use_memory=True.
    - user_id: identifier for looking up long-term style preferences.
    - use_memory: If False, assigns a new random thread_id (amnesia mode).
    - guard_enabled: If True, screens user input for adversarial prompt injection.
    - auto_approve: If True, automatically resumes past the human approval interrupt.
    """
    app = build_graph()

    # Memory vs Amnesia:
    if not use_memory or not thread_id:
        active_thread_id = str(uuid.uuid4())
    else:
        active_thread_id = thread_id

    config = {"configurable": {"thread_id": active_thread_id}}

    # Check if this thread already has an active checkpoint
    existing_state = app.get_state(config)
    has_prior_state = bool(existing_state and existing_state.values.get("draft"))

    if has_prior_state:
        # Follow-up turn: modify existing draft
        input_payload = {
            "user_id": user_id,
            "user_instruction": user_input,
            "needs_revision": False,
            "error_message": None,
            "retry_count": 0,
            "last_failed_node": None,
            "error_decision": None,
            "guard_enabled": guard_enabled,
            "guard_passed": True,
            "messages": [HumanMessage(content=f"Follow-up: {user_input}")],
        }
    else:
        # Initial turn: new essay
        input_payload = {
            "user_id": user_id,
            "topic": user_input,
            "draft": "",
            "critique": "",
            "final": "",
            "needs_revision": False,
            "revision_count": 0,
            "total_hops": 0,
            "user_instruction": None,
            "status": "starting",
            "human_feedback": None,
            "error_message": None,
            "retry_count": 0,
            "last_failed_node": None,
            "error_decision": None,
            "reviewer_verdict": None,
            "cited_sections": [],
            "retrieved_rubric_previews": [],
            "routing_log": [],
            "guard_enabled": guard_enabled,
            "guard_passed": True,
            "messages": [HumanMessage(content=f"Topic: {user_input}")],
        }

    # Run graph until completion or interrupt()
    app.invoke(input_payload, config=config)

    # Handle interrupt() if paused at approval node
    state = app.get_state(config)
    if state.tasks and auto_approve:
        # Resume the paused interrupt
        app.invoke(Command(resume="Approved by reviewer"), config=config)
        state = app.get_state(config)

    return {
        "thread_id": active_thread_id,
        "state": state.values,
        "is_interrupted": bool(state.tasks),
    }


def resume_thread(thread_id: str, feedback: Any = "Approved") -> Dict[str, Any]:
    """
    Resumes an interrupted essay from its saved SQLite checkpoint with human feedback.
    feedback can be a string ('Approved' / 'Rejected: add evidence') or a dict
    {'action': 'approve'|'reject', 'comment': '...'}.
    """
    app = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    app.invoke(Command(resume=feedback), config=config)
    final_state = app.get_state(config)
    return {
        "thread_id": thread_id,
        "state": final_state.values,
        "is_interrupted": bool(final_state.tasks),
    }


# --------------------------------------------------------------------------
# 7. Verification & Standalone CLI Tester
# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("TA2 MODULE 1: SHORT-TERM MEMORY & CHECKPOINT VERIFICATION")
    print("=" * 70)

    # TEST A: Multi-turn WITH Memory (Thread preserved)
    print("\n--- TEST A: MULTI-TURN WITH MEMORY ---")
    thread_mem = f"test-mem-{uuid.uuid4().hex[:6]}"
    print(f"Turn 1 (Initial topic): 'The importance of sleep for college students' [Thread: {thread_mem}]")
    r1 = run_turn("The importance of sleep for college students", thread_id=thread_mem, use_memory=True)
    draft_1 = r1["state"].get("final", "")
    print(f"Result 1 Draft ({len(draft_1.split())} words):\n{draft_1[:200]}...\n")

    print(f"Turn 2 (Follow-up instruction): 'Make it shorter and bulleted' [Same Thread: {thread_mem}]")
    r2 = run_turn("Make it shorter and format as 3 concise bullet points", thread_id=thread_mem, use_memory=True)
    draft_2 = r2["state"].get("final", "")
    print(f"Result 2 Follow-up:\n{draft_2}\n")

    # TEST B: Multi-turn WITHOUT Memory (Amnesia Demo)
    print("\n--- TEST B: MULTI-TURN WITHOUT MEMORY (AMNESIA DEMO) ---")
    print("Turn 1 (Initial topic) in ephemeral thread:")
    r_amnesia_1 = run_turn("Photosynthesis in plants", thread_id="amnesia-demo", use_memory=False)
    print(f"Turn 1 Thread ID used: {r_amnesia_1['thread_id']}")
    print(f"Turn 1 Output preview: {r_amnesia_1['state'].get('final', '')[:120]}...\n")

    print("Turn 2 ('Make it more formal') with use_memory=False:")
    r_amnesia_2 = run_turn("Make it more formal", thread_id="amnesia-demo", use_memory=False)
    print(f"Turn 2 Thread ID used: {r_amnesia_2['thread_id']} (Fresh thread generated!)")
    print(f"Turn 2 Output:\n{r_amnesia_2['state'].get('final', '')}\n")
    print("Notice: Without memory of the prior draft, the model generates an essay from scratch on the literal prompt rather than refining the earlier draft.")

    # TEST C: Checkpoint Interruption & Resumption
    print("\n--- TEST C: CHECKPOINT PAUSE & RESUME DEMO ---")
    thread_pause = f"test-pause-{uuid.uuid4().hex[:6]}"
    print(f"Running Turn 1 with auto_approve=False on Thread: {thread_pause}")
    paused = run_turn("Quantum computing basics", thread_id=thread_pause, use_memory=True, auto_approve=False)
    print(f"Is paused at interrupt: {paused['is_interrupted']}")
    print(f"Draft waiting for human decision:\n{paused['state'].get('draft', '')[:160]}...\n")

    print("Now resuming thread using resume_thread()...")
    resumed = resume_thread(thread_pause, feedback="Approved with minor praise")
    print(f"Resumed successfully! Final status: {resumed['state'].get('status')}")
    print(f"Human feedback recorded: {resumed['state'].get('human_feedback')}")
    print("\n[SUCCESS] Module 1 Short-Term Memory verification complete.")
