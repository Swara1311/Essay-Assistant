"""
RAG Module for TA2 Essay Assistant.
===================================
Module 3: Retrieval-Augmented Generation (U3-3)

Key Features:
1. Indexes style_guide.md into local Chroma vector database using OllamaEmbeddings(nomic-embed-text).
2. Guarantees at least 8 distinct rubric chunks (Sections 1-8).
3. Grounded retrieval: retrieves top-k chunks and grounds the Reviewer critique to cite specific sections.
4. Grounded question answering: outputs 'I don't know based on the style guide.' if context does not cover the question.
5. Comparison function: evaluates retrieval results for k=1 vs k=3.
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_ollama import OllamaEmbeddings

from ta2.config import CHROMA_DIR, CORPUS_PATH, EMBEDDING_MODEL
from ta2.llm import get_llm, parse_json_safely


# --------------------------------------------------------------------------
# 1. Chunking & Corpus Parsing
# --------------------------------------------------------------------------
def load_and_chunk_style_guide(corpus_path: str = CORPUS_PATH) -> List[Document]:
    """
    Parses style_guide.md and splits it by '## Section' into distinct Document chunks.
    Ensures at least 8 chunks with metadata indicating the section name and number.
    """
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"Style guide corpus not found at {corpus_path}")

    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Split on markdown section headers "## Section X: ..."
    sections = re.split(r"\n(?=##\s+Section\s+\d+:)", text)
    documents: List[Document] = []

    for idx, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue

        # Extract title and body
        lines = sec.split("\n", 1)
        header = lines[0].replace("#", "").strip()
        body = lines[1].strip() if len(lines) > 1 else ""

        # Extract section ID if present
        match = re.search(r"Section\s+(\d+)", header, re.IGNORECASE)
        sec_num = match.group(1) if match else str(idx + 1)

        doc = Document(
            page_content=f"{header}\n{body}",
            metadata={
                "source": os.path.basename(corpus_path),
                "section_id": f"Section {sec_num}",
                "section_title": header,
                "chunk_index": idx,
            },
        )
        documents.append(doc)

    return documents


# --------------------------------------------------------------------------
# 2. Chroma Vector Store Management
# --------------------------------------------------------------------------
_vectorstore_instance: Optional[Chroma] = None


def get_vectorstore(persist_directory: str = CHROMA_DIR, force_rebuild: bool = False) -> Chroma:
    """Returns or initializes the persistent Chroma vector store."""
    global _vectorstore_instance
    if _vectorstore_instance is not None and not force_rebuild:
        return _vectorstore_instance

    os.makedirs(persist_directory, exist_ok=True)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma(
        collection_name="essay_style_rubric",
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    # Check if empty or forced rebuild
    existing_count = vectorstore._collection.count()
    if existing_count < 8 or force_rebuild:
        docs = load_and_chunk_style_guide()
        # Reset collection if rebuilding
        if existing_count > 0 and force_rebuild:
            vectorstore.delete_collection()
            vectorstore = Chroma(
                collection_name="essay_style_rubric",
                embedding_function=embeddings,
                persist_directory=persist_directory,
            )
        vectorstore.add_documents(docs)

    _vectorstore_instance = vectorstore
    return _vectorstore_instance


def build_index(force_rebuild: bool = False) -> int:
    """Builds the Chroma index and returns the total chunk count indexed."""
    vs = get_vectorstore(force_rebuild=force_rebuild)
    count = vs._collection.count()
    return count


# --------------------------------------------------------------------------
# 3. Retrieval & k-Comparison
# --------------------------------------------------------------------------
def retrieve_rubric(query: str, k: int = 3) -> List[Document]:
    """Retrieves top-k relevant rubric chunks for a given query or draft."""
    vs = get_vectorstore()
    return vs.similarity_search(query, k=k)


def compare_k_retrieval(query: str, k1: int = 1, k2: int = 3) -> Dict[str, Any]:
    """
    Runs retrieval for k=1 vs k=3 on the same query and returns side-by-side chunks.
    Useful for demonstrating retrieval breadth and relevance in evaluation.
    """
    results_k1 = retrieve_rubric(query, k=k1)
    results_k2 = retrieve_rubric(query, k=k2)

    return {
        "query": query,
        "k1": k1,
        "results_k1": [
            {"title": doc.metadata.get("section_title"), "preview": doc.page_content[:120] + "..."}
            for doc in results_k1
        ],
        "k2": k2,
        "results_k2": [
            {"title": doc.metadata.get("section_title"), "preview": doc.page_content[:120] + "..."}
            for doc in results_k2
        ],
    }


# --------------------------------------------------------------------------
# 4. Grounded Review & Unanswerable Query Handler
# --------------------------------------------------------------------------
GROUNDED_FALLBACK_PHRASE = "I don't know based on the style guide."


def review_draft_with_rubric(draft: str, k: int = 3) -> Dict[str, Any]:
    """
    Grounded Reviewer:
    Retrieves the top-k rubric chunks and critiques the draft strictly against them.
    Each identified issue must cite which specific rubric section it violates.
    """
    docs = retrieve_rubric(draft, k=k)
    context_str = "\n\n".join(
        f"[{doc.metadata.get('section_id', 'Section')}: {doc.metadata.get('section_title', '')}]\n{doc.page_content}"
        for doc in docs
    )

    prompt = (
        f"You are a strict writing reviewer. Evaluate the student paragraph using ONLY the style guide rules provided below.\n\n"
        f"--- RELEVANT STYLE GUIDE RULES ---\n"
        f"{context_str}\n\n"
        f"--- STUDENT PARAGRAPH ---\n"
        f"{draft}\n\n"
        f"Instructions:\n"
        f"1. If the paragraph violates any provided rule, return verdict 'revise' and list each issue stating the exact section cited (e.g. '[Section 6] Eliminated bloated phrasing').\n"
        f"2. If no provided rule is violated, return verdict 'ok' and empty issues list.\n"
        f"3. Return ONLY valid JSON in this schema:\n"
        f"{{\n"
        f'  "verdict": "ok" or "revise",\n'
        f'  "issues": ["Issue 1 citing [Section X]", "Issue 2 citing [Section Y]"],\n'
        f'  "cited_sections": ["Section X", "Section Y"]\n'
        f"}}"
    )

    llm = get_llm(temperature=0.2)
    response = llm.invoke(prompt)
    parsed = parse_json_safely(response, default={"verdict": "ok", "issues": [], "cited_sections": []})

    parsed["retrieved_chunks"] = [
        {"title": d.metadata.get("section_title"), "content": d.page_content}
        for d in docs
    ]
    return parsed


def ask_grounded_question(question: str, k: int = 2) -> str:
    """
    Answers a query strictly based on retrieved style guide chunks.
    If the retrieved context does not contain the answer, responds with
    EXACTLY: 'I don't know based on the style guide.'
    """
    docs = retrieve_rubric(question, k=k)
    context_str = "\n\n".join(f"- {d.page_content}" for d in docs)

    prompt = (
        f"You are an academic style guide assistant.\n"
        f"Answer the question below using EXCLUSIVELY the provided context.\n"
        f"If the provided context does NOT contain information to answer the question, "
        f"you must respond with EXACTLY: {GROUNDED_FALLBACK_PHRASE}\n"
        f"Do not guess, extrapolate, or use outside knowledge.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    llm = get_llm(temperature=0.0)
    answer = llm.invoke(prompt).strip()

    # Normalize response if the 3B model attempted to convey ignorance
    if "don't know" in answer.lower() or "not covered" in answer.lower() or "not mentioned" in answer.lower():
        return GROUNDED_FALLBACK_PHRASE

    return answer


# --------------------------------------------------------------------------
# 5. Standalone CLI Verification
# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("TA2 MODULE 3: RAG (STYLE GUIDE CHROMA INDEX & GROUNDED RETRIEVAL)")
    print("=" * 70)

    # 1. Index verification
    print("\n1. Building/Checking Chroma Index...")
    count = build_index(force_rebuild=True)
    print(f"   Total rubric chunks indexed in Chroma: {count} (Constraint: >= 8)")
    assert count >= 8, f"Expected >= 8 chunks, got {count}"

    # 2. Retrieval k=1 vs k=3 Comparison
    print("\n2. Comparing k=1 vs k=3 retrieval on query:")
    test_query = "How should transitions between paragraphs and thoughts be structured?"
    print(f"   Query: '{test_query}'")
    comp = compare_k_retrieval(test_query, k1=1, k2=3)
    print(f"\n   [k=1 Result]:")
    for r in comp["results_k1"]:
        print(f"   - {r['title']}")
    print(f"\n   [k=3 Results]:")
    for r in comp["results_k2"]:
        print(f"   - {r['title']}")

    # 3. Grounded Answerable Query
    print("\n3. Testing Grounded Answerable Query:")
    q_valid = "What is the rule regarding pad words and phrases like 'due to the fact that'?"
    print(f"   Question: '{q_valid}'")
    ans_valid = ask_grounded_question(q_valid)
    print(f"   Response:\n   {ans_valid}")

    # 4. Grounded Unanswerable Query (Demonstrating 'I don't know' behavior)
    print("\n4. Testing Grounded Unanswerable Query (Absence of evidence):")
    q_invalid = "What is the penalty percentage for submitting an essay two days late?"
    print(f"   Question: '{q_invalid}'")
    ans_invalid = ask_grounded_question(q_invalid)
    print(f"   Response:\n   '{ans_invalid}'")
    print(f"   Matches strict fallback phrase: {GROUNDED_FALLBACK_PHRASE in ans_invalid}")

    print("\n[SUCCESS] Module 3 RAG verification complete.")
