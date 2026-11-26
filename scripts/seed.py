"""
Database Seeding Script for TA2 Essay Assistant.
=================================================
Initializes:
1. SQLite checkpoints database schema.
2. Long-term memory store schema and initial user style profiles.
3. Chroma vector index (if RAG style guide corpus exists).
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ta2.config import CHECKPOINTS_DB_PATH, MEMORY_DB_PATH
from ta2.graph import get_checkpointer
from ta2.memory_store import MemoryStore, get_memory_store


def seed_databases():
    print("=" * 70)
    print("SEEDING TA2 DATABASES (SQLite Checkpoints & Long-Term Memory)")
    print("=" * 70)

    # 1. Initialize SQLite Checkpointer
    print(f"[1/3] Initializing LangGraph checkpointer schema at:\n      {CHECKPOINTS_DB_PATH}")
    cp = get_checkpointer(CHECKPOINTS_DB_PATH)
    print("      -> Checkpointer tables verified.")

    # 2. Initialize Long-Term Memory Store & Seed Profiles
    print(f"[2/3] Initializing Long-Term Memory Store at:\n      {MEMORY_DB_PATH}")
    store = get_memory_store(MEMORY_DB_PATH)

    # Profile 1: Standard Academic Student
    profile_academic = {
        "tone": "formal academic and objective",
        "target_length": "4 to 6 sentences (~100-120 words)",
        "banned_words": ["delve", "tapestry", "testament", "crucial", "utilize"],
        "preferred_audience": "University faculty and grading committee",
    }
    store.put_preferences("student_academic", profile_academic)
    store.put_preferences("default_user", profile_academic)
    print("      -> Seeded profile for 'student_academic' & 'default_user'.")

    # Profile 2: Casual Tech Blogger
    profile_casual = {
        "tone": "conversational, direct, and engaging",
        "target_length": "3 to 4 punchy sentences (~60-80 words)",
        "banned_words": ["henceforth", "moreover", "thus", "consequently"],
        "preferred_audience": "Tech enthusiasts and software developers",
    }
    store.put_preferences("casual_blogger", profile_casual)
    print("      -> Seeded profile for 'casual_blogger'.")

    # 3. Check for Chroma RAG corpus (Module 3 integration hook)
    print("[3/3] Checking Chroma RAG Vector Store status...")
    try:
        from ta2.rag import build_index
        build_index()
        print("      -> Chroma index built successfully.")
    except (ImportError, ModuleNotFoundError):
        print("      -> [Notice] Chroma RAG module (Module 3) not yet initialized. Skipping.")
    except Exception as e:
        print(f"      -> Chroma index notice: {e}")

    print("\n[SUCCESS] Seeding completed successfully.")


if __name__ == "__main__":
    seed_databases()
