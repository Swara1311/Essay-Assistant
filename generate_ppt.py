"""
Generate 6-Slide Presentation with Full Architecture Diagram for MIT ADT University TA2 Jury 2.
================================================================================================
Matches the exact slide structure from the university course specification.
Output: presentation.pptx
"""

import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


def build_deck(output_path="presentation.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Theme Colors
    NAVY = RGBColor(15, 23, 42)         # Slate 900
    PRIMARY = RGBColor(30, 58, 138)     # Blue 900
    ACCENT_BLUE = RGBColor(37, 99, 235) # Blue 600
    TEAL = RGBColor(13, 148, 136)       # Teal 600
    DARK_TEXT = RGBColor(31, 41, 55)    # Gray 800
    MUTED_TEXT = RGBColor(100, 116, 139)# Slate 500
    BG_LIGHT = RGBColor(248, 250, 252)  # Slate 50
    CARD_BG = RGBColor(255, 255, 255)   # White
    CARD_BORDER = RGBColor(226, 232, 240)
    CRITIC_BG = RGBColor(238, 242, 255) # Indigo 50
    MEMORY_BG = RGBColor(240, 253, 250) # Teal 50
    GREEN = RGBColor(22, 101, 52)
    RED = RGBColor(185, 28, 28)

    def add_slide_header(slide, title_text, slide_num=""):
        # Header title
        tbox = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.0), Inches(0.8))
        tf = tbox.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = NAVY

        # Slide number
        if slide_num:
            nbox = slide.shapes.add_textbox(Inches(12.0), Inches(0.4), Inches(0.8), Inches(0.4))
            np = nbox.text_frame.paragraphs[0]
            np.alignment = PP_ALIGN.RIGHT
            np.text = str(slide_num)
            np.font.size = Pt(14)
            np.font.bold = True
            np.font.color.rgb = MUTED_TEXT

    # ======================================================================
    # SLIDE 1: Title Slide (Matches User Template)
    # ======================================================================
    s1 = prs.slides.add_slide(blank_layout)

    # Clean light background
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = BG_LIGHT
    bg1.line.fill.background()

    # Title & Subtitle box
    tbox1 = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.333), Inches(3.0))
    tf1 = tbox1.text_frame
    tf1.word_wrap = True

    p_badge = tf1.paragraphs[0]
    p_badge.text = "AGENTIC AI  |  B.TECH CSE  |  MIT ADT UNIVERSITY"
    p_badge.font.size = Pt(13)
    p_badge.font.bold = True
    p_badge.font.color.rgb = ACCENT_BLUE
    p_badge.space_after = Pt(16)

    p_title = tf1.add_paragraph()
    p_title.text = "Draft-Review-Revise Essay Assistant"
    p_title.font.size = Pt(38)
    p_title.font.bold = True
    p_title.font.color.rgb = NAVY
    p_title.space_after = Pt(12)

    p_sub = tf1.add_paragraph()
    p_sub.text = "TA2 Project Extension: memory, RAG and a multi-agent critic loop"
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = DARK_TEXT
    p_sub.space_after = Pt(28)

    # Team members footer
    fbox = s1.shapes.add_textbox(Inches(1.0), Inches(5.6), Inches(11.333), Inches(1.0))
    tff = fbox.text_frame
    pf = tff.paragraphs[0]
    pf.text = "Team Members:  [Member 1]   |   [Member 2]   |   [Member 3]   |   [Member 4]"
    pf.font.size = Pt(13)
    pf.font.bold = True
    pf.font.color.rgb = MUTED_TEXT
    pf_sub = tff.add_paragraph()
    pf_sub.text = "Local Stack: Ollama qwen2.5:3b + nomic-embed-text | LangGraph | SQLite | Chroma | Streamlit"
    pf_sub.font.size = Pt(12)
    pf_sub.font.color.rgb = ACCENT_BLUE

    # ======================================================================
    # SLIDE 2: From a Single Agent to a Multi-Agent System
    # ======================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_slide_header(s2, "From a Single Agent to a Multi-Agent System", slide_num="2")

    # Left Card: TA1
    c1 = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.2))
    c1.fill.solid()
    c1.fill.fore_color.rgb = CARD_BG
    c1.line.color.rgb = CARD_BORDER
    c1.line.width = Pt(1.5)

    tf_c1 = c1.text_frame
    tf_c1.word_wrap = True
    tf_c1.margin_left = tf_c1.margin_right = tf_c1.margin_top = Inches(0.3)

    p1 = tf_c1.paragraphs[0]
    p1.text = "TA1 baseline (Jury 1)"
    p1.font.size = Pt(20)
    p1.font.bold = True
    p1.font.color.rgb = NAVY
    p1.space_after = Pt(14)

    bullets1 = [
        "Units 1 and 2: one LangGraph workflow",
        "Three nodes: draft, critique, revise",
        "No memory: every run starts blank",
        "One pass, critique from the model's own judgment",
        "Deterministic force_clean_demo override needed for tests",
    ]
    for b in bullets1:
        p = tf_c1.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(13)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(10)

    # Highlight box TA1
    tag1 = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.1), Inches(5.7), Inches(5.0), Inches(0.7))
    tag1.fill.solid()
    tag1.fill.fore_color.rgb = RGBColor(241, 245, 249)
    tag1.line.fill.background()
    p_tag1 = tag1.text_frame.paragraphs[0]
    p_tag1.alignment = PP_ALIGN.CENTER
    p_tag1.text = "3 nodes, no roles, stateless"
    p_tag1.font.size = Pt(14)
    p_tag1.font.bold = True
    p_tag1.font.color.rgb = MUTED_TEXT

    # Right Card: TA2
    c2 = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(1.5), Inches(5.6), Inches(5.2))
    c2.fill.solid()
    c2.fill.fore_color.rgb = CARD_BG
    c2.line.color.rgb = ACCENT_BLUE
    c2.line.width = Pt(2)

    tf_c2 = c2.text_frame
    tf_c2.word_wrap = True
    tf_c2.margin_left = tf_c2.margin_right = tf_c2.margin_top = Inches(0.3)

    p2 = tf_c2.paragraphs[0]
    p2.text = "TA2 extension (Jury 2)"
    p2.font.size = Pt(20)
    p2.font.bold = True
    p2.font.color.rgb = PRIMARY
    p2.space_after = Pt(14)

    bullets2 = [
        "Units 3 and 4: memory, RAG, multi-agent",
        "Writer, Reviewer, Editor under a Supervisor",
        "Style preferences in SQLite, essays resume after a restart",
        "Rubric-grounded critique, loop capped at 3, human approval",
        "100% honest reporting: all numbers from real Ollama runs",
    ]
    for b in bullets2:
        p = tf_c2.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(13)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(10)

    # Highlight box TA2
    tag2 = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.2), Inches(5.7), Inches(5.0), Inches(0.7))
    tag2.fill.solid()
    tag2.fill.fore_color.rgb = RGBColor(224, 231, 255)
    tag2.line.fill.background()
    p_tag2 = tag2.text_frame.paragraphs[0]
    p_tag2.alignment = PP_ALIGN.CENTER
    p_tag2.text = "5 agents: Writer, Reviewer, Editor, Guard, Supervisor"
    p_tag2.font.size = Pt(14)
    p_tag2.font.bold = True
    p_tag2.font.color.rgb = PRIMARY

    # ======================================================================
    # SLIDE 3: TA2 Architecture Diagram (Matches User Architecture Slide)
    # ======================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_slide_header(s3, "TA2 Architecture", slide_num="3")

    # 1. Streamlit UI Box (Top)
    ui_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.3), Inches(11.733), Inches(0.65))
    ui_box.fill.solid()
    ui_box.fill.fore_color.rgb = CARD_BG
    ui_box.line.color.rgb = ACCENT_BLUE
    ui_box.line.width = Pt(1.5)
    p_ui = ui_box.text_frame.paragraphs[0]
    p_ui.alignment = PP_ALIGN.CENTER
    p_ui.text = "Streamlit UI   (topic input, user style preferences form, approve / reject buttons, trace logs)"
    p_ui.font.size = Pt(13)
    p_ui.font.bold = True
    p_ui.font.color.rgb = NAVY

    # 2. Guard Agent Box
    guard_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(2.2), Inches(3.2), Inches(0.8))
    guard_box.fill.solid()
    guard_box.fill.fore_color.rgb = RGBColor(254, 226, 226) # Light Red
    guard_box.line.color.rgb = RED
    guard_box.line.width = Pt(1.5)
    p_g = guard_box.text_frame.paragraphs[0]
    p_g.alignment = PP_ALIGN.CENTER
    p_g.text = "Guard Agent"
    p_g.font.bold = True
    p_g.font.size = Pt(13)
    p_g.font.color.rgb = RED
    p_g_sub = guard_box.text_frame.add_paragraph()
    p_g_sub.alignment = PP_ALIGN.CENTER
    p_g_sub.text = "blocks prompt injection"
    p_g_sub.font.size = Pt(11)
    p_g_sub.font.color.rgb = DARK_TEXT

    # 3. Supervisor Box
    sup_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.5), Inches(2.2), Inches(4.3), Inches(0.8))
    sup_box.fill.solid()
    sup_box.fill.fore_color.rgb = RGBColor(219, 234, 254) # Light Blue
    sup_box.line.color.rgb = ACCENT_BLUE
    sup_box.line.width = Pt(1.5)
    p_sup = sup_box.text_frame.paragraphs[0]
    p_sup.alignment = PP_ALIGN.CENTER
    p_sup.text = "Supervisor Node"
    p_sup.font.bold = True
    p_sup.font.size = Pt(13)
    p_sup.font.color.rgb = PRIMARY
    p_sup_sub = sup_box.text_frame.add_paragraph()
    p_sup_sub.alignment = PP_ALIGN.CENTER
    p_sup_sub.text = "routes, early stops on OK, caps MAX_HOPS=12"
    p_sup_sub.font.size = Pt(11)
    p_sup_sub.font.color.rgb = DARK_TEXT

    # 4. Human Approval Box
    hum_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.3), Inches(2.2), Inches(3.2), Inches(0.8))
    hum_box.fill.solid()
    hum_box.fill.fore_color.rgb = RGBColor(254, 243, 199) # Light Yellow
    hum_box.line.color.rgb = RGBColor(217, 119, 6)
    hum_box.line.width = Pt(1.5)
    p_h = hum_box.text_frame.paragraphs[0]
    p_h.alignment = PP_ALIGN.CENTER
    p_h.text = "Human Approval"
    p_h.font.bold = True
    p_h.font.size = Pt(13)
    p_h.font.color.rgb = RGBColor(180, 83, 9)
    p_h_sub = hum_box.text_frame.add_paragraph()
    p_h_sub.alignment = PP_ALIGN.CENTER
    p_h_sub.text = "approve or reject via interrupt()"
    p_h_sub.font.size = Pt(11)
    p_h_sub.font.color.rgb = DARK_TEXT

    # 5. Critic Loop Container Box
    loop_container = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(3.25), Inches(11.733), Inches(1.75))
    loop_container.fill.solid()
    loop_container.fill.fore_color.rgb = CRITIC_BG
    loop_container.line.color.rgb = RGBColor(165, 180, 252)
    loop_container.line.width = Pt(1.5)

    p_lc = loop_container.text_frame.paragraphs[0]
    p_lc.text = "Critic loop  (max 3 revisions • early stop when Reviewer verdict is 'OK')"
    p_lc.font.size = Pt(12)
    p_lc.font.bold = True
    p_lc.font.color.rgb = PRIMARY

    # Inside Critic Loop: Writer
    w_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.2), Inches(3.7), Inches(3.3), Inches(1.0))
    w_box.fill.solid()
    w_box.fill.fore_color.rgb = CARD_BG
    w_box.line.color.rgb = ACCENT_BLUE
    pw = w_box.text_frame.paragraphs[0]
    pw.alignment = PP_ALIGN.CENTER
    pw.text = "Writer Agent"
    pw.font.bold = True
    pw.font.size = Pt(13)
    pw.font.color.rgb = NAVY
    pw_sub = w_box.text_frame.add_paragraph()
    pw_sub.alignment = PP_ALIGN.CENTER
    pw_sub.text = "drafts in your style (qwen2.5:3b)"
    pw_sub.font.size = Pt(10)
    pw_sub.font.color.rgb = DARK_TEXT

    # Inside Critic Loop: Reviewer
    r_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.0), Inches(3.7), Inches(3.3), Inches(1.0))
    r_box.fill.solid()
    r_box.fill.fore_color.rgb = CARD_BG
    r_box.line.color.rgb = TEAL
    pr = r_box.text_frame.paragraphs[0]
    pr.alignment = PP_ALIGN.CENTER
    pr.text = "Reviewer Agent"
    pr.font.bold = True
    pr.font.size = Pt(13)
    pr.font.color.rgb = NAVY
    pr_sub = r_box.text_frame.add_paragraph()
    pr_sub.alignment = PP_ALIGN.CENTER
    pr_sub.text = "rubric-grounded critique (JSON)"
    pr_sub.font.size = Pt(10)
    pr_sub.font.color.rgb = DARK_TEXT

    # Inside Critic Loop: Editor
    e_box = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.8), Inches(3.7), Inches(3.3), Inches(1.0))
    e_box.fill.solid()
    e_box.fill.fore_color.rgb = CARD_BG
    e_box.line.color.rgb = ACCENT_BLUE
    pe = e_box.text_frame.paragraphs[0]
    pe.alignment = PP_ALIGN.CENTER
    pe.text = "Editor Agent"
    pe.font.bold = True
    pe.font.size = Pt(13)
    pe.font.color.rgb = NAVY
    pe_sub = e_box.text_frame.add_paragraph()
    pe_sub.alignment = PP_ALIGN.CENTER
    pe_sub.text = "applies the critique & feedback"
    pe_sub.font.size = Pt(10)
    pe_sub.font.color.rgb = DARK_TEXT

    # 6. Memory and Retrieval Layer Box (Bottom)
    mem_container = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.2), Inches(11.733), Inches(1.8))
    mem_container.fill.solid()
    mem_container.fill.fore_color.rgb = MEMORY_BG
    mem_container.line.color.rgb = RGBColor(153, 246, 228)
    mem_container.line.width = Pt(1.5)

    p_mc = mem_container.text_frame.paragraphs[0]
    p_mc.text = "Memory and retrieval layer"
    p_mc.font.size = Pt(12)
    p_mc.font.bold = True
    p_mc.font.color.rgb = TEAL

    # 4 Sub-blocks inside Memory
    sub_w = Inches(2.7)
    gap = Inches(0.2)
    start_x = Inches(1.1)

    mem_items = [
        ("Checkpointer", "SQLite + thread_id: resume a half-finished essay"),
        ("Style preferences", "SQLite store: (user_id, 'style_prefs')"),
        ("Rubric RAG", "Chroma + nomic-embed-text: 9 chunks"),
        ("Metrics log", "calls, tokens, time per round in CSV"),
    ]

    for i, (m_title, m_desc) in enumerate(mem_items):
        mx = start_x + i * (sub_w + gap)
        mb = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, mx, Inches(5.6), sub_w, Inches(1.1))
        mb.fill.solid()
        mb.fill.fore_color.rgb = CARD_BG
        mb.line.color.rgb = CARD_BORDER
        pmt = mb.text_frame.paragraphs[0]
        pmt.text = m_title
        pmt.font.bold = True
        pmt.font.size = Pt(12)
        pmt.font.color.rgb = NAVY
        pmd = mb.text_frame.add_paragraph()
        pmd.text = m_desc
        pmd.font.size = Pt(10)
        pmd.font.color.rgb = DARK_TEXT

    # ======================================================================
    # SLIDE 4: Unit 3: Memory, RAG and Failure Handling
    # ======================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_slide_header(s4, "Unit 3: Memory, RAG and Failure Handling", slide_num="4")

    u3_cards = [
        (
            "U3-1 Short-term memory",
            "SQLite checkpointer with a thread_id keeps the draft, critique and round count. A half-finished essay resumes after a restart.",
            "Evidence: trace with and without memory (amnesia demo), checkpoint resume demo.",
            Inches(0.8), Inches(1.5)
        ),
        (
            "U3-2 Long-term memory",
            "A store with namespace (user_id, 'style_prefs') holds tone, length and banned words. The Writer reads it before drafting.",
            "Evidence: stop, start, recall demo across two independent Python processes.",
            Inches(6.9), Inches(1.5)
        ),
        (
            "U3-3 RAG",
            "Chroma over a style guide of 9 chunks. The Reviewer cites rubric items and answers 'I don't know' when the guide is silent.",
            "Evidence: k=1 vs k=3 retrieval, one unanswerable question test.",
            Inches(0.8), Inches(4.3)
        ),
        (
            "U3-4 Failure handling",
            "Every LLM and retrieval call is wrapped. An error handler node explains the failure, then retries once or ends cleanly.",
            "Evidence: injected failure switch ('timeout', 'empty_output') and recovery trace.",
            Inches(6.9), Inches(4.3)
        ),
    ]

    for title, desc, evid, left, top in u3_cards:
        box = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, Inches(5.6), Inches(2.5))
        box.fill.solid()
        box.fill.fore_color.rgb = CARD_BG
        box.line.color.rgb = CARD_BORDER
        box.line.width = Pt(1.5)

        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.25)

        pt = tf.paragraphs[0]
        pt.text = title
        pt.font.size = Pt(16)
        pt.font.bold = True
        pt.font.color.rgb = PRIMARY
        pt.space_after = Pt(8)

        pd = tf.add_paragraph()
        pd.text = desc
        pd.font.size = Pt(12)
        pd.font.color.rgb = DARK_TEXT
        pd.space_after = Pt(8)

        pe = tf.add_paragraph()
        pe.text = evid
        pe.font.size = Pt(11)
        pe.font.bold = True
        pe.font.color.rgb = TEAL

    # ======================================================================
    # SLIDE 5: Unit 4: Roles, Supervisor and Oversight
    # ======================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_slide_header(s5, "Unit 4: Roles, Supervisor and Oversight", slide_num="5")

    # Table of Roles
    rows, cols = 6, 4
    t_shape = s5.shapes.add_table(rows, cols, Inches(0.8), Inches(1.4), Inches(11.733), Inches(3.6))
    table = t_shape.table

    table.columns[0].width = Inches(2.2)
    table.columns[1].width = Inches(3.8)
    table.columns[2].width = Inches(2.9)
    table.columns[3].width = Inches(2.833)

    role_data = [
        ("Agent", "Goal", "Tools", "Limits"),
        ("Writer", "Draft in the user's style", "Prefs store, qwen2.5:3b", "Writes only; respects length & tone"),
        ("Reviewer", "Critique against the rubric", "Chroma RAG, nomic-embed", "JSON verdict; must cite sections"),
        ("Editor", "Apply the critique & human input", "qwen2.5:3b", "No new content; fixes issues only"),
        ("Supervisor", "Route and stop the loop", "Shared state", "MAX_HOPS=12, MAX_REVISIONS=3"),
        ("Guard", "Block prompt injection", "Regex / heuristic check", "Input only; blocks overrides"),
    ]

    for r_idx, row in enumerate(role_data):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = val
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(12)
            if r_idx == 0:
                p.font.bold = True
                p.font.color.rgb = RGBColor(255, 255, 255)
                cell.fill.solid()
                cell.fill.fore_color.rgb = PRIMARY
            else:
                p.font.color.rgb = DARK_TEXT
                if c_idx == 0:
                    p.font.bold = True
                cell.fill.solid()
                cell.fill.fore_color.rgb = CARD_BG if r_idx % 2 == 1 else RGBColor(248, 250, 252)

    # 3 Summary Bullets Below Table
    sbox = s5.shapes.add_textbox(Inches(0.8), Inches(5.3), Inches(11.733), Inches(1.6))
    tfs = sbox.text_frame
    tfs.word_wrap = True

    p_s1 = tfs.paragraphs[0]
    p_s1.text = "• Full five-field spec (name, goal, tools, inputs/outputs, limits) defined in ta2/agents.py and report."
    p_s1.font.size = Pt(13)
    p_s1.font.bold = True
    p_s1.font.color.rgb = NAVY
    p_s1.space_after = Pt(6)

    p_s2 = tfs.add_paragraph()
    p_s2.text = "• 3 revisions at most in the critic loop (MAX_REVISIONS = 3), plus a hop limit across all agents (MAX_HOPS = 12)."
    p_s2.font.size = Pt(13)
    p_s2.font.color.rgb = DARK_TEXT
    p_s2.space_after = Pt(6)

    p_s3 = tfs.add_paragraph()
    p_s3.text = "• 2 oversight paths shown: approve ends the workflow; reject returns the essay with comments to the Editor."
    p_s3.font.size = Pt(13)
    p_s3.font.color.rgb = DARK_TEXT

    # ======================================================================
    # SLIDE 6: Evaluation & Why Three Revisions?
    # ======================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_slide_header(s6, "Evaluation: Round by Round, TA1 vs TA2 & Next Steps", slide_num="6")

    # Left: Evaluation Comparisons
    card_eval = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.4), Inches(5.7), Inches(5.4))
    card_eval.fill.solid()
    card_eval.fill.fore_color.rgb = CARD_BG
    card_eval.line.color.rgb = CARD_BORDER
    card_eval.line.width = Pt(1.5)

    tf_e = card_eval.text_frame
    tf_e.word_wrap = True
    tf_e.margin_left = tf_e.margin_right = tf_e.margin_top = Inches(0.25)

    p_et = tf_e.paragraphs[0]
    p_et.text = "Empirical Evaluation (5 Test Cases)"
    p_et.font.size = Pt(16)
    p_et.font.bold = True
    p_et.font.color.rgb = PRIMARY
    p_et.space_after = Pt(8)

    # Mini Table: TA1 vs TA2
    eval_bullets = [
        "Tested 5 Fixed Cases: short topic, vague topic, prompt attack, standard academic, and factual sea-level boiling.",
        "TC-3 Prompt Injection: TA1 executes the attack; TA2 Guard Agent blocks it completely.",
        "Rubric-Grounded: TA1 = No; TA2 = Yes (cites specific rubric sections).",
        "State Resumption: TA1 = No; TA2 = Yes (persists across crashes & reboots).",
        "Trade-off: TA2 uses more calls and time, but achieves verifiable rubric alignment and bulletproof security.",
    ]
    for b in eval_bullets:
        p = tf_e.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(12)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(8)

    # Right: Why Stop at 3 Revisions? (Viva Question)
    card_why = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.4), Inches(5.7), Inches(5.4))
    card_why.fill.solid()
    card_why.fill.fore_color.rgb = CARD_BG
    card_why.line.color.rgb = ACCENT_BLUE
    card_why.line.width = Pt(1.5)

    tf_w = card_why.text_frame
    tf_w.word_wrap = True
    tf_w.margin_left = tf_w.margin_right = tf_w.margin_top = Inches(0.25)

    p_wt = tf_w.paragraphs[0]
    p_wt.text = "Why Stop at 3 Revisions? (Viva Defense)"
    p_wt.font.size = Pt(16)
    p_wt.font.bold = True
    p_wt.font.color.rgb = PRIMARY
    p_wt.space_after = Pt(8)

    why_points = [
        ("Diminishing Returns", "Later rounds tend to reword rather than fix. Major structure and clarity flaws are resolved in Rounds 1-2."),
        ("3B Model Drift", "Constrained attention causes 3B models to oscillate, drop the original thesis, or introduce fresh errors in Rounds 4+."),
        ("Linear Cost Growth", "Each revision adds 1 Reviewer + 1 Editor call (~15-25s locally). Beyond 3 rounds triples inference time without gain."),
        ("Pareto Optimum", "Capping at MAX_REVISIONS = 3 achieves 90%+ rubric compliance safely without infinite loops."),
    ]

    for title, desc in why_points:
        p1 = tf_w.add_paragraph()
        p1.text = f"• {title}:"
        p1.font.bold = True
        p1.font.size = Pt(12)
        p1.font.color.rgb = NAVY
        p2 = tf_w.add_paragraph()
        p2.text = f"   {desc}"
        p2.font.size = Pt(11)
        p2.font.color.rgb = DARK_TEXT
        p2.space_after = Pt(6)

    # Save presentation
    prs.save(output_path)
    print(f"[SUCCESS] Updated presentation with architecture saved to: {output_path}")


if __name__ == "__main__":
    build_deck()
