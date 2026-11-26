"""
Streamlit Web Application for Essay Assistant (redesigned UI).
===============================================================
Module 8: Streamlit UI (U4-Streamlit)

Dashboard providing:
1. Sidebar:
   - User profile management & style preferences form (saved to SQLite).
   - Thread ID management (resume saved thread, new thread).
   - Controls: Short-term memory toggle, Guardrail toggle, Failure injection selector.
2. Main View:
   - Hero header + live agent pipeline stepper (Guard -> Writer -> Reviewer -> Editor -> Approval).
   - Topic input with example chips.
   - Writer / Reviewer / Editor outputs with RAG rubric context.
3. Oversight & Interrupt:
   - Approve / Reject buttons with feedback comment box.
4. Metrics, Tracing & RAG tabs.

NOTE: Only the look and layout changed. All backend calls (run_turn, resume_thread,
memory_store, MetricsTracker, compare_k_retrieval ...) are used exactly as before.
"""

import html
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict

import streamlit as st

# Ensure base directory is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ta2.config import CHECKPOINTS_DB_PATH, MAX_HOPS, MAX_REVISIONS, TRACES_DIR
from ta2.errors import get_injected_failure, set_injected_failure
from ta2.graph import build_graph, get_checkpointer, resume_thread, run_turn
from ta2.memory_store import get_memory_store
from ta2.metrics import MetricsTracker
from ta2.rag import compare_k_retrieval, retrieve_rubric


# --------------------------------------------------------------------------
# Page Configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Essay Assistant",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #F6F7FB;
    --surface: #FFFFFF;
    --border: #E5E7EF;
    --text: #1B1F3B;
    --muted: #6B7280;
    --primary: #5B5BF0;
    --primary-soft: #EEEEFF;
    --teal: #0EA5A4;
    --teal-soft: #E0F7F6;
    --amber: #D97706;
    --amber-soft: #FEF3C7;
    --green: #15803D;
    --green-soft: #DCFCE7;
    --red: #B91C1C;
    --red-soft: #FEE2E2;
    --radius: 14px;
    --shadow: 0 1px 2px rgba(20, 24, 60, .04), 0 4px 16px rgba(20, 24, 60, .05);
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }

/* ---------- Hero ---------- */
.hero {
    background: linear-gradient(120deg, #4338CA 0%, #5B5BF0 45%, #0EA5A4 120%);
    border-radius: 20px;
    padding: 30px 36px;
    color: #fff;
    box-shadow: 0 10px 30px rgba(67, 56, 202, .25);
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute; right: -60px; top: -60px;
    width: 240px; height: 240px; border-radius: 50%;
    background: rgba(255, 255, 255, .10);
}
.hero h1 { font-size: 2rem; font-weight: 800; margin: 0 0 6px 0; color: #fff; letter-spacing: -.02em; }
.hero p { margin: 0; font-size: 1rem; opacity: .92; max-width: 760px; }
.hero .chips { margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }
.hero .chip {
    background: rgba(255, 255, 255, .16);
    border: 1px solid rgba(255, 255, 255, .28);
    padding: 4px 12px; border-radius: 999px;
    font-size: .78rem; font-weight: 600;
}

/* ---------- Pipeline stepper ---------- */
.pipeline {
    display: flex; align-items: center; gap: 0;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 18px 22px;
    box-shadow: var(--shadow); margin: 8px 0 22px 0; overflow-x: auto;
}
.step { display: flex; align-items: center; gap: 10px; flex: 0 0 auto; }
.step .dot {
    width: 38px; height: 38px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; background: #F1F2F8; border: 2px solid var(--border); color: var(--muted);
}
.step .label { font-size: .88rem; font-weight: 600; color: var(--muted); }
.step .sub { font-size: .72rem; color: var(--muted); font-weight: 500; }
.step.done .dot { background: var(--green-soft); border-color: #86EFAC; color: var(--green); }
.step.done .label { color: var(--text); }
.step.active .dot { background: var(--primary-soft); border-color: var(--primary); color: var(--primary); box-shadow: 0 0 0 4px rgba(91, 91, 240, .15); }
.step.active .label { color: var(--primary); }
.step.blocked .dot { background: var(--red-soft); border-color: #FCA5A5; color: var(--red); }
.step.blocked .label { color: var(--red); }
.connector { flex: 1 1 24px; min-width: 24px; height: 2px; background: var(--border); margin: 0 12px; }
.connector.done { background: #86EFAC; }

/* ---------- Section titles ---------- */
.section-title { font-size: 1.05rem; font-weight: 700; color: var(--text); margin: 6px 0 12px 0; letter-spacing: -.01em; }

/* ---------- Agent cards ---------- */
.agent-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 4px; }
.agent-name { font-weight: 700; font-size: .98rem; color: var(--text); }
.agent-tag { font-size: .72rem; font-weight: 600; padding: 2px 10px; border-radius: 999px; }
.tag-writer { background: var(--primary-soft); color: var(--primary); }
.tag-reviewer { background: var(--teal-soft); color: var(--teal); }
.tag-editor { background: var(--amber-soft); color: var(--amber); }

.verdict-ok { color: var(--green); font-weight: 700; background: var(--green-soft); padding: 3px 12px; border-radius: 999px; font-size: .8rem; }
.verdict-revise { color: var(--red); font-weight: 700; background: var(--red-soft); padding: 3px 12px; border-radius: 999px; font-size: .8rem; }

.route-pill {
    font-size: .85rem; font-weight: 600; padding: 10px 14px; border-radius: 10px;
    background: var(--primary-soft); color: #3730A3; border: 1px solid #DCDCFB;
}
.rubric-item {
    display: flex; gap: 10px; align-items: flex-start;
    background: var(--teal-soft); border: 1px solid #BDEBEA;
    border-radius: 10px; padding: 10px 12px; margin-bottom: 8px;
}
.rubric-item .sec { font-weight: 700; color: #0F766E; font-size: .8rem; white-space: nowrap; }
.rubric-item .ttl { color: var(--text); font-size: .85rem; }

.empty-state {
    background: var(--surface); border: 1.5px dashed #CBD0E4; border-radius: var(--radius);
    padding: 34px 24px; text-align: center; color: var(--muted);
}
.empty-state .big { font-size: 2rem; margin-bottom: 6px; }
.empty-state b { color: var(--text); }

.oversight {
    background: var(--amber-soft); border: 1px solid #FCD34D; border-radius: var(--radius);
    padding: 14px 18px; color: #92400E; font-weight: 600; margin-bottom: 12px;
}

/* ---------- Streamlit widget polish ---------- */
div[data-testid="stMetric"] {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px 18px; box-shadow: var(--shadow);
}
div[data-testid="stMetricLabel"] p { font-size: .78rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
div[data-testid="stMetricValue"] { font-weight: 800; color: var(--text); font-size: 1.5rem; }

div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); }
div[data-testid="stExpander"] {
    background: var(--surface); border: 1px solid var(--border) !important;
    border-radius: var(--radius); box-shadow: var(--shadow);
}
div[data-testid="stExpander"] summary p { font-weight: 700; }

.stButton > button {
    border-radius: 10px; font-weight: 600; border: 1px solid var(--border);
    transition: all .15s ease;
}
.stButton > button:hover { border-color: var(--primary); color: var(--primary); transform: translateY(-1px); }
.stButton > button[kind="primary"] {
    background: linear-gradient(120deg, #4F46E5, #5B5BF0); color: #fff; border: none;
    box-shadow: 0 4px 14px rgba(91, 91, 240, .35);
}
.stButton > button[kind="primary"]:hover { color: #fff; box-shadow: 0 6px 18px rgba(91, 91, 240, .45); }

textarea, input { border-radius: 10px !important; }

button[data-baseweb="tab"] { font-weight: 600; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.side-brand { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.side-brand .logo {
    width: 38px; height: 38px; border-radius: 11px;
    background: linear-gradient(135deg, #4338CA, #0EA5A4);
    display: flex; align-items: center; justify-content: center; font-size: 1.1rem;
}
.side-brand .name { font-weight: 800; color: var(--text); font-size: 1.05rem; line-height: 1.1; }
.side-brand .tag { font-size: .72rem; color: var(--muted); }
.side-label { font-size: .72rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; margin: 14px 0 6px 0; }
.fault-on { background: var(--red-soft); color: var(--red); padding: 4px 10px; border-radius: 8px; font-size: .8rem; font-weight: 600; display: inline-block; }
.fault-off { background: var(--green-soft); color: var(--green); padding: 4px 10px; border-radius: 8px; font-size: .8rem; font-weight: 600; display: inline-block; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
EXAMPLE_TOPICS = [
    "The impact of remote work on employee productivity",
    "How sleep deprivation affects college students",
    "The role of renewable energy in reducing air pollution",
]


def set_topic(value: str) -> None:
    """Callback for example chips: fills the topic box."""
    st.session_state.topic_input = value


def pipeline_html(state: Dict[str, Any], is_interrupted: bool) -> str:
    """Builds the Guard -> Writer -> Reviewer -> Editor -> Approval stepper."""
    status = (state.get("status") or "").lower()
    blocked = status == "blocked_by_guard"

    has_run = bool(state)
    guard_done = has_run and not blocked
    writer_done = bool(state.get("draft")) and not blocked
    reviewer_done = bool(state.get("reviewer_verdict")) and not blocked
    editor_done = (state.get("revision_count", 0) or 0) > 0 and not blocked
    approval_done = status == "approved"

    steps = [
        ("🛡️", "Guard", "Input check"),
        ("✍️", "Writer", "Draft"),
        ("🧐", "Reviewer", "Rubric critique"),
        ("🛠️", "Editor", "Revise"),
        ("👤", "Approval", "Human review"),
    ]
    done_flags = [guard_done, writer_done, reviewer_done, editor_done, approval_done]

    # Pick the active step (first not-done step that matters), if a run exists
    active_idx = -1
    if has_run and not blocked:
        if is_interrupted:
            active_idx = 4
        elif not approval_done:
            for i, flag in enumerate(done_flags):
                if not flag and i != 3:  # editor is optional (early stop on OK)
                    active_idx = i
                    break

    parts = []
    for i, (icon, label, sub) in enumerate(steps):
        if blocked and i == 0:
            cls = "blocked"
            icon = "⛔"
        elif done_flags[i]:
            cls = "done"
            icon = "✓"
        elif i == active_idx:
            cls = "active"
        else:
            cls = ""
        parts.append(
            f'<div class="step {cls}"><div class="dot">{icon}</div>'
            f'<div><div class="label">{label}</div><div class="sub">{sub}</div></div></div>'
        )
        if i < len(steps) - 1:
            conn_cls = "done" if done_flags[i] and done_flags[i + 1] else ""
            parts.append(f'<div class="connector {conn_cls}"></div>')

    return f'<div class="pipeline">{"".join(parts)}</div>'


def section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(text)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Session State Initialization
# --------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"

if "run_result" not in st.session_state:
    st.session_state.run_result = None

if "metrics_history" not in st.session_state:
    st.session_state.metrics_history = []

if "full_log" not in st.session_state:
    st.session_state.full_log = []

if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""


memory_store = get_memory_store()


# --------------------------------------------------------------------------
# Sidebar: User Profile & System Controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="logo">✍️</div>
            <div><div class="name">Essay Assistant</div><div class="tag">Agentic AI · TA2</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. User Profile Selector & Long-Term Memory Form
    st.markdown('<div class="side-label">👤 User style memory</div>', unsafe_allow_html=True)
    existing_users = memory_store.list_users()
    selected_user = st.selectbox("Select User Profile", options=existing_users, index=0)

    with st.expander("📝 Edit style preferences", expanded=False):
        current_prefs = memory_store.get_preferences(selected_user)
        tone_input = st.text_input("Tone", value=current_prefs.get("tone", "formal academic"))
        length_input = st.text_input("Target Length", value=current_prefs.get("target_length", "4-6 sentences"))
        audience_input = st.text_input("Audience", value=current_prefs.get("preferred_audience", "Academic faculty"))
        banned_input = st.text_area(
            "Banned Words (comma separated)",
            value=", ".join(current_prefs.get("banned_words", ["delve", "tapestry", "crucial"])),
        )

        if st.button("💾 Save to Long-Term Memory", use_container_width=True):
            banned_list = [w.strip() for w in banned_input.split(",") if w.strip()]
            memory_store.put_preferences(
                user_id=selected_user,
                prefs={
                    "tone": tone_input,
                    "target_length": length_input,
                    "preferred_audience": audience_input,
                    "banned_words": banned_list,
                },
            )
            st.success(f"Updated preferences for '{selected_user}' in SQLite.")

    # 2. Thread & Memory Management
    st.markdown('<div class="side-label">🧵 Thread & session</div>', unsafe_allow_html=True)
    st.text_input("Active Thread ID", value=st.session_state.thread_id, key="thread_display", disabled=True)
    if st.button("🔄 Start New Thread", use_container_width=True):
        st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
        st.session_state.run_result = None
        st.rerun()

    use_memory = st.toggle("Short-Term Memory", value=True, help="Preserve earlier drafts across turns within the same thread.")
    guard_enabled = st.toggle("Guard Agent Shield", value=True, help="Screen input prompts for adversarial prompt injection.")

    # 3. Injected Failure Switch
    st.markdown('<div class="side-label">🧪 Injected failure switch</div>', unsafe_allow_html=True)
    failure_options = ["None (Healthy)", "timeout", "empty_output", "rag_failure"]
    current_fail = get_injected_failure() or "None (Healthy)"
    chosen_fail = st.selectbox(
        "Inject Fault",
        options=failure_options,
        index=failure_options.index(current_fail) if current_fail in failure_options else 0,
        help="Simulate localized failures to verify automatic retry and recovery.",
    )
    if chosen_fail == "None (Healthy)":
        set_injected_failure(None)
    else:
        set_injected_failure(chosen_fail)

    active_fault = get_injected_failure()
    if active_fault:
        st.markdown(f'<span class="fault-on">⚠ Fault active: {html.escape(active_fault)}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="fault-off">● System healthy</span>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Main Panel: Hero Header & Prompt Input
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>Draft · Review · Revise</h1>
        <p>A multi-agent essay assistant with rubric-grounded critique, persistent memory
        and human-in-the-loop approval.</p>
        <div class="chips">
            <span class="chip">LangGraph</span>
            <span class="chip">RAG · Chroma</span>
            <span class="chip">SQLite memory</span>
            <span class="chip">Ollama qwen2.5:3b</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Pipeline stepper (reflects the latest run, or idle state)
_cur = st.session_state.run_result or {}
st.markdown(
    pipeline_html(_cur.get("state", {}) or {}, bool(_cur.get("is_interrupted", False))),
    unsafe_allow_html=True,
)

with st.container(border=True):
    section_title("What should the essay be about?")
    topic_input = st.text_area(
        "Enter Essay Topic or Follow-up Instruction:",
        key="topic_input",
        placeholder="e.g. 'The impact of remote work on employee productivity' or 'Make it more formal and shorter'",
        height=90,
        label_visibility="collapsed",
    )

    st.caption("Try an example:")
    chip_cols = st.columns(len(EXAMPLE_TOPICS))
    for i, ex in enumerate(EXAMPLE_TOPICS):
        with chip_cols[i]:
            st.button(ex, key=f"ex_{i}", on_click=set_topic, args=(ex,), use_container_width=True)

    col_run, col_hint = st.columns([1, 4])
    with col_run:
        run_clicked = st.button("🚀 Run Workflow", type="primary", use_container_width=True)
    with col_hint:
        st.caption(
            "First message = new essay topic. Later messages in the same thread = follow-up edits "
            "(e.g. “make it shorter”)."
        )

if run_clicked and topic_input.strip():
    with st.spinner("Executing agentic workflow (Writer → Reviewer → Editor)..."):
        start_time = time.time()
        result = run_turn(
            user_input=topic_input.strip(),
            thread_id=st.session_state.thread_id,
            user_id=selected_user,
            use_memory=use_memory,
            guard_enabled=guard_enabled,
            auto_approve=False,  # Let human interactively approve/reject below
        )
        elapsed = time.time() - start_time
        st.session_state.run_result = result

        # Record metrics snapshot
        st_val = result["state"]
        tracker = MetricsTracker()
        tracker.record_round(
            round_number=st_val.get("revision_count", 0),
            stage=st_val.get("status", "completed"),
            text=st_val.get("final") or st_val.get("draft") or "",
            issues_count=len(st_val.get("critique", "").split("\n")) if st_val.get("needs_revision") else 0,
            elapsed_seconds=elapsed,
        )
        st.session_state.metrics_history.append(tracker.rounds[-1])
        st.rerun()
elif run_clicked:
    st.warning("Please enter a topic or instruction first.")


# --------------------------------------------------------------------------
# Interactive Results & Agent Pipeline Display
# --------------------------------------------------------------------------
if st.session_state.run_result:
    res = st.session_state.run_result
    state = res.get("state", {})
    is_interrupted = res.get("is_interrupted", False)
    revisions = state.get("revision_count", 0)
    hops = state.get("total_hops", 0)
    status = state.get("status", "unknown")

    # Status banner
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Hops", f"{hops} / {MAX_HOPS}")
    with col2:
        st.metric("Revision Rounds", f"{revisions} / {MAX_REVISIONS}")
    with col3:
        st.metric("Status", status.replace("_", " ").upper())
    with col4:
        st.metric("Paused for Human", "YES" if is_interrupted else "NO")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # Guard block notice
    if status == "blocked_by_guard":
        st.error(state.get("final") or "Request blocked by the Guard Agent.")

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        section_title("📝 Draft & revision history")

        # 1. Writer Output
        with st.expander("✍️ Writer Agent Output", expanded=True):
            draft_text = state.get("draft", "No draft available.")
            st.markdown('<span class="agent-tag tag-writer">WRITER</span>', unsafe_allow_html=True)
            st.write(draft_text)
            st.caption(f"Word count: {len(draft_text.split())} words")

        # 2. Reviewer Critique
        with st.expander("🧐 Reviewer Agent Critique", expanded=True):
            critique = state.get("critique", "No critique recorded.")
            verdict = state.get("reviewer_verdict") or ("REVISE" if state.get("needs_revision") else "OK")
            badge_class = "verdict-ok" if "ok" in verdict.lower() else "verdict-revise"
            st.markdown(
                f"<span class='agent-tag tag-reviewer'>REVIEWER</span>&nbsp; "
                f"<span class='{badge_class}'>{html.escape(verdict.upper())}</span>",
                unsafe_allow_html=True,
            )
            st.write(critique)

        # 3. Final / Edited Text
        if state.get("final") and state.get("final") != state.get("draft"):
            with st.expander("🛠️ Editor Agent Revised Output", expanded=True):
                st.markdown('<span class="agent-tag tag-editor">EDITOR</span>', unsafe_allow_html=True)
                st.write(state.get("final"))
                st.caption(f"Final word count: {len(state.get('final', '').split())} words")

    with col_right:
        section_title("📚 Grounded RAG rubric chunks")
        previews = state.get("retrieved_rubric_previews", [])
        if previews:
            for p in previews:
                sec = html.escape(str(p.get("section_id", "Section")))
                ttl = html.escape(str(p.get("title", "Rubric Item")))
                st.markdown(
                    f'<div class="rubric-item"><span class="sec">{sec}</span><span class="ttl">{ttl}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No RAG chunks retrieved yet, or the guard blocked the request.")

        # Supervisor Routing Log
        section_title("🚦 Supervisor routing")
        route_text = (
            "Stopped early on OK verdict."
            if not state.get("needs_revision")
            else "Routing to Editor / Approval."
        )
        st.markdown(
            f"<div class='route-pill'>{revisions} revision(s) completed. {route_text}</div>",
            unsafe_allow_html=True,
        )

    # ----------------------------------------------------------------------
    # Human-in-the-Loop Oversight (Interrupt / Resume)
    # ----------------------------------------------------------------------
    if is_interrupted:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="oversight">⏸️ Human oversight required — the workflow is paused at the approval node.</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            human_comment = st.text_input(
                "Human Reviewer Feedback / Directive:",
                placeholder="e.g. 'Add a concrete example to sentence 2' (optional for approval)",
            )

            btn_appr, btn_rej, _ = st.columns([1, 1, 3])
            with btn_appr:
                if st.button("✅ Approve Essay", type="primary", use_container_width=True):
                    with st.spinner("Resuming workflow with Approval..."):
                        res_resume = resume_thread(
                            thread_id=st.session_state.thread_id,
                            feedback={"action": "approve", "comment": human_comment or "Approved by human"},
                        )
                        st.session_state.run_result = res_resume
                        st.success("Essay finalized and approved!")
                        st.rerun()

            with btn_rej:
                if st.button("❌ Reject & Re-Edit", use_container_width=True):
                    with st.spinner("Resuming workflow with Rejection & Comment..."):
                        res_resume = resume_thread(
                            thread_id=st.session_state.thread_id,
                            feedback={"action": "reject", "comment": human_comment or "Rejected: please polish phrasing"},
                        )
                        st.session_state.run_result = res_resume
                        st.info("Rejected draft sent back to Editor agent for another revision round.")
                        st.rerun()

    elif status == "approved":
        st.success("✅ Essay approved. Final text is shown above.")

else:
    st.markdown(
        """
        <div class="empty-state">
            <div class="big">📄</div>
            <b>No essay yet</b><br>
            Enter a topic above (or pick an example) and press <b>Run Workflow</b>.<br>
            The agents will draft, review against the rubric and revise, then ask for your approval.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Analytics, Tracing & RAG Explorer Tabs
# --------------------------------------------------------------------------
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
tab_metrics, tab_traces, tab_rag = st.tabs(["📈 Per-Round Metrics", "📜 Execution Trace", "📖 RAG Rubric Explorer"])

with tab_metrics:
    section_title("Per-round metrics")
    if st.session_state.metrics_history:
        metrics_data = [
            {
                "Round": m.round_number,
                "Stage": m.stage,
                "Issues": m.issues_found,
                "Calls": m.llm_calls,
                "Tokens": m.total_tokens,
                "Time (s)": m.elapsed_seconds,
                "Word Count": m.word_count,
                "Word Delta": m.word_count_change,
                "Score": f"{m.quality_score}/5",
                "Quality Note": m.quality_note,
            }
            for m in st.session_state.metrics_history
        ]
        st.dataframe(metrics_data, use_container_width=True, hide_index=True)

        st.caption("Word count per run")
        st.line_chart([m.word_count for m in st.session_state.metrics_history])
    else:
        st.info("Run an essay topic above to display round metrics.")

with tab_traces:
    section_title("Agent communication log")
    if st.session_state.run_result:
        raw_msgs = st.session_state.run_result.get("state", {}).get("messages", [])
        trace_str = "\n\n".join(str(m.content) for m in raw_msgs)
        st.text_area("Full Trace", value=trace_str, height=280)

        # Save trace button
        if st.button("💾 Save Trace to traces/"):
            out_file = os.path.join(TRACES_DIR, f"trace_{st.session_state.thread_id}.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(trace_str)
            st.success(f"Trace saved to `{out_file}`")
    else:
        st.info("No active run trace available.")

with tab_rag:
    section_title("Test style guide retrieval (k=1 vs k=3)")
    rag_query = st.text_input("Test Rubric Query:", value="How should transitions between paragraphs be structured?")
    if st.button("🔍 Compare Retrieval Depth"):
        comp = compare_k_retrieval(rag_query, k1=1, k2=3)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.markdown("#### k = 1 result")
                for r in comp["results_k1"]:
                    st.write(f"**{r['title']}**")
                    st.caption(r["preview"])
        with c2:
            with st.container(border=True):
                st.markdown("#### k = 3 results")
                for r in comp["results_k2"]:
                    st.write(f"**{r['title']}**")
                    st.caption(r["preview"])
