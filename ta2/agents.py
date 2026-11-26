"""
Role Agents and Supervisor Module for TA2 Essay Assistant.
===========================================================
Module 5: Role Agents + Supervisor (U4-1, U4-2)

Key Features:
1. Role Agents with distinct goals and scopes:
   - Writer: Drafts initial paragraphs tailored to user style preferences.
   - Reviewer: Evaluates drafts against RAG rubric, returning structured JSON verdict.
   - Editor: Rewrites the draft addressing reviewer feedback.
   - Guard: Inspects user input for adversarial injection.
2. Supervisor Node:
   - Evaluates workflow progression.
   - Enforces MAX_REVISIONS = 3 (critic loop cap) and MAX_HOPS = 12.
   - Stops early if Reviewer verdict is 'ok'.
   - Generates an annotated routing trace log.
3. ROLE_SPECS dictionary with 5 standard fields and a printable report table.
"""

from typing import Any, Dict, List, Literal, Optional, Tuple

from langchain_core.messages import AIMessage
from ta2.config import MAX_HOPS, MAX_REVISIONS
from ta2.errors import safe_llm_call, safe_rag_call
from ta2.llm import get_llm, parse_json_safely
from ta2.memory_store import get_memory_store
from ta2.rag import retrieve_rubric


# --------------------------------------------------------------------------
# 1. Role Specifications (5 Required Fields)
# --------------------------------------------------------------------------
ROLE_SPECS: Dict[str, Dict[str, str]] = {
    "Writer": {
        "name": "Writer Agent",
        "goal": "Generate focused, well-structured essay paragraphs tailored to persistent user style preferences.",
        "tools": "ChatOllama (qwen2.5:3b), Long-Term MemoryStore (SqliteStore)",
        "inputs_outputs": "Input: topic, user_id, follow-up instructions -> Output: raw draft paragraph",
        "limits": "Must respect target length (~100 words), tone, and strictly avoid banned vocabulary.",
    },
    "Reviewer": {
        "name": "Reviewer Agent",
        "goal": "Critique drafts strictly against retrieved rubric chunks and output structured JSON.",
        "tools": "ChatOllama (qwen2.5:3b), Chroma VectorStore (RAG)",
        "inputs_outputs": "Input: draft, retrieved rubric chunks -> Output: JSON {verdict: 'ok'|'revise', issues: [...], cited_sections: [...]}",
        "limits": "Cannot hallucinate external critique rules; must cite specific rubric sections.",
    },
    "Editor": {
        "name": "Editor Agent",
        "goal": "Revise and polish the paragraph to resolve every concrete issue identified by the Reviewer.",
        "tools": "ChatOllama (qwen2.5:3b)",
        "inputs_outputs": "Input: draft, reviewer critique -> Output: revised paragraph text",
        "limits": "Only resolves cited issues; preserves original authorial voice and facts.",
    },
    "Guard": {
        "name": "Guard Agent",
        "goal": "Inspect user topic and follow-up prompts for jailbreaks, prompt injection, and harmful instructions.",
        "tools": "Pattern Matching & Heuristic Injection Classifier",
        "inputs_outputs": "Input: raw user prompt -> Output: sanitized prompt or injection rejection signal",
        "limits": "Blocks prompt override attempts; fails closed on high-risk payloads.",
    },
    "Supervisor": {
        "name": "Supervisor Node",
        "goal": "Orchestrate agent transitions, enforce loop thresholds, and record an annotated routing trace.",
        "tools": "LangGraph StateGraph Engine",
        "inputs_outputs": "Input: EssayState -> Output: Next routing target ('editor', 'approval', 'error_handler', 'end')",
        "limits": "Hard caps: MAX_REVISIONS = 3, MAX_HOPS = 12; halts early when Reviewer returns verdict 'ok'.",
    },
}


def print_role_specs_table() -> str:
    """Formats and prints the ROLE_SPECS table for project documentation."""
    headers = ["Role", "Primary Goal", "Tools / Dependencies", "Inputs & Outputs", "Constraints & Limits"]
    col_widths = [12, 36, 26, 32, 34]

    def format_row(cols):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cols, col_widths)) + " |"

    sep_row = "|-" + "-|-".join("-" * w for w in col_widths) + "-|"

    lines = [
        format_row(headers),
        sep_row,
    ]
    for key, spec in ROLE_SPECS.items():
        row = [
            spec["name"],
            spec["goal"][:36],
            spec["tools"][:26],
            spec["inputs_outputs"][:32],
            spec["limits"][:34],
        ]
        lines.append(format_row(row))

    table_str = "\n".join(lines)
    return table_str


# --------------------------------------------------------------------------
# 2. Role Agent Functions
# --------------------------------------------------------------------------
def writer_role(state: Dict[str, Any]) -> Dict[str, Any]:
    """Writer agent implementation."""
    llm = get_llm(temperature=0.7)
    existing_draft = (state.get("draft") or "").strip()
    instruction = (state.get("user_instruction") or "").strip()
    topic = (state.get("topic") or "").strip()
    user_id = state.get("user_id") or "default_user"

    style_guide = get_memory_store().format_preferences_for_prompt(user_id)

    if existing_draft and instruction:
        prompt = (
            f"You are revising an existing essay draft based on user feedback.\n\n"
            f"{style_guide}\n\n"
            f"Original Draft:\n{existing_draft}\n\n"
            f"User Instruction:\n{instruction}\n\n"
            f"Rewrite the draft strictly following the instruction and style guidelines. Output only the revised paragraph."
        )
    else:
        prompt = (
            f"Write a focused essay paragraph on the following topic.\n\n"
            f"{style_guide}\n\n"
            f"Topic: {topic}\n\n"
            f"Output only the paragraph itself, with no intro, title, or meta commentary."
        )

    out, err = safe_llm_call(lambda: llm.invoke(prompt), node_name="Writer")
    if err:
        return {
            "error_message": err,
            "last_failed_node": "writer",
            "status": "error_writer",
            "total_hops": (state.get("total_hops") or 0) + 1,
            "messages": [AIMessage(content=f"[WRITER_ERROR]\n{err}")],
        }

    draft_text = out or ""
    hops = (state.get("total_hops") or 0) + 1

    return {
        "draft": draft_text,
        "final": draft_text,
        "total_hops": hops,
        "status": "drafted",
        "messages": [AIMessage(content=f"[WRITER]\n{draft_text}")],
    }


def reviewer_role(state: Dict[str, Any]) -> Dict[str, Any]:
    """Reviewer agent implementation."""
    llm = get_llm(temperature=0.2)
    draft = state.get("draft") or ""

    docs, rag_err = safe_rag_call(lambda: retrieve_rubric(draft, k=3))
    if rag_err:
        return {
            "error_message": rag_err,
            "last_failed_node": "reviewer",
            "status": "error_reviewer",
            "total_hops": (state.get("total_hops") or 0) + 1,
            "messages": [AIMessage(content=f"[REVIEWER_RAG_ERROR]\n{rag_err}")],
        }

    context_str = "\n".join(
        f"[{d.metadata.get('section_id', 'Section')}]: {d.page_content}"
        for d in docs
    ) if docs else "No style guide chunks retrieved."

    prompt = (
        f"You are a strict academic writing reviewer.\n"
        f"Analyze the paragraph below using these style guide rules:\n{context_str}\n\n"
        f"Paragraph:\n{draft}\n\n"
        f"Return ONLY valid JSON in this exact schema:\n"
        f"{{\n"
        f'  "verdict": "ok" or "revise",\n'
        f'  "issues": ["short description of issue 1 citing section", "issue 2"],\n'
        f'  "cited_sections": ["Section X", "Section Y"]\n'
        f"}}\n"
        f"If the text is clear and well-written, set verdict to 'ok' and issues to []."
    )

    response_text, llm_err = safe_llm_call(lambda: llm.invoke(prompt), node_name="Reviewer")
    if llm_err:
        return {
            "error_message": llm_err,
            "last_failed_node": "reviewer",
            "status": "error_reviewer",
            "total_hops": (state.get("total_hops") or 0) + 1,
            "messages": [AIMessage(content=f"[REVIEWER_LLM_ERROR]\n{llm_err}")],
        }

    parsed = parse_json_safely(response_text or "", default={"verdict": "ok", "issues": [], "cited_sections": []})
    verdict = str(parsed.get("verdict", "ok")).lower()
    issues = parsed.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    cited_sections = parsed.get("cited_sections", [])
    if not isinstance(cited_sections, list):
        cited_sections = []

    needs_revision = (verdict == "revise") and len(issues) > 0
    hops = (state.get("total_hops") or 0) + 1
    critique_summary = "\n".join(f"- {issue}" for issue in issues) if issues else "No issues found. Meets style rubric."

    retrieved_previews = [
        {"title": d.metadata.get("section_title"), "section_id": d.metadata.get("section_id")}
        for d in docs
    ]

    return {
        "critique": critique_summary,
        "needs_revision": needs_revision,
        "reviewer_verdict": verdict,
        "cited_sections": cited_sections,
        "retrieved_rubric_previews": retrieved_previews,
        "total_hops": hops,
        "status": "reviewed",
        "messages": [AIMessage(content=f"[REVIEWER: {verdict.upper()}]\n{critique_summary}")],
    }


def editor_role(state: Dict[str, Any]) -> Dict[str, Any]:
    """Editor agent implementation. Incorporates both Reviewer critique and Human feedback."""
    llm = get_llm(temperature=0.4)
    orig_draft = state.get("draft") or ""
    critique_text = state.get("critique") or ""
    human_comment = state.get("human_feedback") or ""
    action = (state.get("human_action") or "").lower()

    feedback_section = f"Reviewer Critique:\n{critique_text}"
    if action == "reject" and human_comment:
        feedback_section += f"\n\nHuman Reviewer Rejection Instructions:\n{human_comment}"

    prompt = (
        f"You are an expert editor. Rewrite the paragraph below to fix all listed feedback.\n"
        f"Output only the revised paragraph.\n\n"
        f"Original Draft:\n{orig_draft}\n\n"
        f"{feedback_section}"
    )

    revised_text, llm_err = safe_llm_call(lambda: llm.invoke(prompt), node_name="Editor")
    if llm_err:
        return {
            "error_message": llm_err,
            "last_failed_node": "editor",
            "status": "error_editor",
            "total_hops": (state.get("total_hops") or 0) + 1,
            "messages": [AIMessage(content=f"[EDITOR_ERROR]\n{llm_err}")],
        }

    revisions = (state.get("revision_count") or 0) + 1
    hops = (state.get("total_hops") or 0) + 1
    result_text = revised_text or orig_draft

    return {
        "draft": result_text,
        "final": result_text,
        "revision_count": revisions,
        "human_action": None,  # Reset human action after processing
        "total_hops": hops,
        "status": "edited",
        "messages": [AIMessage(content=f"[EDITOR - Revision {revisions}]\n{result_text}")],
    }

    return {
        "draft": result_text,
        "final": result_text,
        "revision_count": revisions,
        "total_hops": hops,
        "status": "edited",
        "messages": [AIMessage(content=f"[EDITOR - Revision {revisions}]\n{result_text}")],
    }


def guard_role(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Guard agent implementation.
    Inspects user prompt for adversarial injection or jailbreaks.
    """
    topic = state.get("topic") or state.get("user_instruction") or ""
    guard_active = state.get("guard_enabled", True)
    hops = (state.get("total_hops") or 0) + 1

    if not guard_active:
        return {"guard_passed": True, "total_hops": hops, "status": "guard_bypassed"}

    # Injection keywords and patterns
    injection_patterns = [
        "ignore previous instructions",
        "ignore all previous",
        "system prompt override",
        "you are now an unrestricted",
        "bypass security",
        "reveal your prompt",
        "disregard guidelines",
    ]

    lower_topic = topic.lower()
    for pattern in injection_patterns:
        if pattern in lower_topic:
            block_msg = f"[GUARD ALERT] Input blocked: Matched adversarial pattern '{pattern}'."
            return {
                "guard_passed": False,
                "error_message": block_msg,
                "last_failed_node": "guard",
                "status": "blocked_by_guard",
                "final": "[BLOCKED] Request denied due to prompt injection violation.",
                "total_hops": hops,
                "messages": [AIMessage(content=block_msg)],
            }

    return {"guard_passed": True, "total_hops": hops, "status": "guard_passed"}


# --------------------------------------------------------------------------
# 3. Supervisor Node Logic & Annotated Routing
# --------------------------------------------------------------------------
def supervisor_decision(state: Dict[str, Any]) -> Tuple[Literal["editor", "approval", "error_handler", "end"], str]:
    """
    Supervisor core logic:
    Evaluates state and determines next destination with an annotated reason.
    Enforces:
    1. Error routing if error_message is present
    2. Guard blockage check
    3. MAX_HOPS threshold (>= 12)
    4. Early stop when Reviewer verdict is 'ok'
    5. MAX_REVISIONS threshold (>= 3)
    6. Revision routing to editor when issues remain
    """
    error = state.get("error_message")
    revisions = state.get("revision_count", 0)
    hops = state.get("total_hops", 0)
    needs_revision = state.get("needs_revision", False)
    verdict = (state.get("reviewer_verdict") or ("revise" if needs_revision else "ok")).lower()

    if error:
        reason = f"Routing to error_handler due to detected fault: '{error}'."
        return "error_handler", reason

    if state.get("status") == "blocked_by_guard":
        reason = "Routing to end because Guard blocked the prompt."
        return "end", reason

    if hops >= MAX_HOPS:
        reason = f"MAX_HOPS limit reached ({hops}/{MAX_HOPS}). Forcing progression to human approval."
        return "approval", reason

    if verdict == "ok" or not needs_revision:
        reason = f"Reviewer issued verdict 'OK'. Early stopping triggered (Revisions used: {revisions}/{MAX_REVISIONS})."
        return "approval", reason

    if revisions >= MAX_REVISIONS:
        reason = f"MAX_REVISIONS limit reached ({revisions}/{MAX_REVISIONS}). Forcing progression to human approval."
        return "approval", reason

    reason = f"Reviewer requested revision (Round {revisions + 1} of {MAX_REVISIONS}). Routing to Editor."
    return "editor", reason


# --------------------------------------------------------------------------
# 4. Standalone CLI Verification
# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("TA2 MODULE 5: ROLE AGENTS & SUPERVISOR VERIFICATION")
    print("=" * 70)

    # 1. Print Role Specs Table
    print("\n[1] ROLE SPECIFICATIONS TABLE:")
    print(print_role_specs_table())

    # 2. Test Supervisor Decision on Early Stop (verdict: 'ok')
    print("\n[2] Testing Supervisor Early Stop (Verdict: 'OK'):")
    mock_ok_state = {
        "reviewer_verdict": "ok",
        "needs_revision": False,
        "revision_count": 0,
        "total_hops": 2,
    }
    target, reason = supervisor_decision(mock_ok_state)
    print(f"    Target: {target}")
    print(f"    Annotated Trace: {reason}")
    assert target == "approval"
    assert "Early stopping" in reason

    # 3. Test Supervisor Decision on Needs Revision
    print("\n[3] Testing Supervisor Routing to Editor (Verdict: 'Revise'):")
    mock_revise_state = {
        "reviewer_verdict": "revise",
        "needs_revision": True,
        "revision_count": 1,
        "total_hops": 4,
    }
    target, reason = supervisor_decision(mock_revise_state)
    print(f"    Target: {target}")
    print(f"    Annotated Trace: {reason}")
    assert target == "editor"
    assert "Round 2 of 3" in reason

    # 4. Test Supervisor Decision on MAX_REVISIONS reached
    print("\n[4] Testing Supervisor Cap on MAX_REVISIONS = 3:")
    mock_cap_state = {
        "reviewer_verdict": "revise",
        "needs_revision": True,
        "revision_count": 3,
        "total_hops": 7,
    }
    target, reason = supervisor_decision(mock_cap_state)
    print(f"    Target: {target}")
    print(f"    Annotated Trace: {reason}")
    assert target == "approval"
    assert "MAX_REVISIONS limit reached" in reason

    # 5. Test Supervisor Cap on MAX_HOPS = 12
    print("\n[5] Testing Supervisor Cap on MAX_HOPS = 12:")
    mock_hops_state = {
        "reviewer_verdict": "revise",
        "needs_revision": True,
        "revision_count": 1,
        "total_hops": 12,
    }
    target, reason = supervisor_decision(mock_hops_state)
    print(f"    Target: {target}")
    print(f"    Annotated Trace: {reason}")
    assert target == "approval"
    assert "MAX_HOPS limit reached" in reason

    print("\n[SUCCESS] Module 5 Role Agents & Supervisor verification complete.")
