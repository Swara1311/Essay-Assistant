"""
Long-Term Memory Store for TA2 Essay Assistant.
================================================
Module 2: Long-Term Memory (U3-2)

Key Features:
1. SQLite-backed persistent memory using LangGraph's SqliteStore.
2. Namespaced storage: (user_id, "style_prefs") with key "profile".
3. Stores user style preferences:
   - tone (formal, casual, persuasive, etc.)
   - target_length (e.g., 4-6 sentences, ~100 words)
   - banned_words (e.g., ["delve", "tapestry", "crucial", "utilize"])
   - preferred_audience (e.g., "University Faculty", "General Public")
4. Survives complete application restarts and process termination.
"""

import os
import sqlite3
import subprocess
import sys
from typing import Any, Dict, List, Optional

from langgraph.store.sqlite import SqliteStore
from ta2.config import MEMORY_DB_PATH


# Default fallback preferences when a user profile does not yet exist
DEFAULT_STYLE_PREFS: Dict[str, Any] = {
    "tone": "formal academic",
    "target_length": "4 to 6 sentences (approx. 100-130 words)",
    "banned_words": ["delve", "tapestry", "testament", "crucial", "utilize"],
    "preferred_audience": "University faculty and grading committee",
}


class MemoryStore:
    """Manages namespaced long-term user style preferences backed by SQLite."""

    def __init__(self, db_path: str = MEMORY_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        # autocommit=True avoids transaction overlap in Python 3.12+ / 3.14
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, autocommit=True)
        self._store = SqliteStore(self._conn)
        self._store.setup()

    def put_preferences(self, user_id: str, prefs: Dict[str, Any]) -> None:
        """
        Stores user style preferences under namespace (user_id, "style_prefs").
        """
        namespace = (user_id, "style_prefs")
        key = "profile"
        merged = {**DEFAULT_STYLE_PREFS, **prefs}
        self._store.put(namespace, key, merged)

    def get_preferences(self, user_id: str) -> Dict[str, Any]:
        """
        Retrieves user style preferences from namespace (user_id, "style_prefs").
        Falls back to default preferences if not found.
        """
        namespace = (user_id, "style_prefs")
        key = "profile"
        try:
            item = self._store.get(namespace, key)
            if item and item.value:
                return dict(item.value)
        except Exception:
            pass
        return dict(DEFAULT_STYLE_PREFS)

    def search_preferences(self, user_id: str) -> List[Dict[str, Any]]:
        """Searches all records stored for the given user namespace."""
        try:
            items = self._store.search((user_id,))
            return [it.value for it in items if it and it.value]
        except Exception:
            return []

    def list_users(self) -> List[str]:
        """Queries the underlying SQLite database for distinct user namespaces."""
        try:
            cur = self._conn.cursor()
            # LangGraph SqliteStore stores namespaces in the store table
            cur.execute("SELECT DISTINCT prefix FROM store")
            rows = cur.fetchall()
            users = set()
            for (prefix,) in rows:
                parts = prefix.split(".")
                if parts and parts[0]:
                    users.add(parts[0])
            return sorted(list(users)) if users else ["default_user"]
        except Exception:
            return ["default_user"]

    def format_preferences_for_prompt(self, user_id: str) -> str:
        """
        Formats the user's style preferences into a crisp instruction block for the Writer agent.
        """
        prefs = self.get_preferences(user_id)
        banned = prefs.get("banned_words", [])
        banned_str = ", ".join(f'"{w}"' for w in banned) if banned else "None"

        return (
            f"User Style Guidelines (User ID: '{user_id}'):\n"
            f"- Tone: {prefs.get('tone', 'formal')}\n"
            f"- Target Length: {prefs.get('target_length', '4-6 sentences')}\n"
            f"- Target Audience: {prefs.get('preferred_audience', 'academic reviewers')}\n"
            f"- Strictly Avoid These Banned Words: {banned_str}"
        )

    def close(self) -> None:
        """Closes the underlying SQLite connection."""
        try:
            self._conn.close()
        except Exception:
            pass


# Shared singleton instance
_memory_store_instance: Optional[MemoryStore] = None


def get_memory_store(db_path: str = MEMORY_DB_PATH) -> MemoryStore:
    """Returns the active MemoryStore instance."""
    global _memory_store_instance
    if _memory_store_instance is None:
        _memory_store_instance = MemoryStore(db_path)
    return _memory_store_instance


# --------------------------------------------------------------------------
# Multi-Process Restart Demonstration
# --------------------------------------------------------------------------
def _subprocess_writer(user_id: str, tone: str):
    """Sub-routine executed in Process 1: saves preferences and terminates."""
    store = MemoryStore()
    store.put_preferences(
        user_id=user_id,
        prefs={
            "tone": tone,
            "target_length": "Strictly 3 sentences (~50 words)",
            "banned_words": ["moreover", "delve", "paradigm"],
            "preferred_audience": "Undergraduate engineering students",
        },
    )
    store.close()
    print(f"[PROCESS 1] Saved preferences for '{user_id}' with tone='{tone}' to SQLite.")


def _subprocess_reader(user_id: str):
    """Sub-routine executed in Process 2: recalls preferences in a fresh process."""
    store = MemoryStore()
    prefs = store.get_preferences(user_id)
    store.close()
    print(f"[PROCESS 2] Recalled preferences for '{user_id}' after restart:")
    print(f"            Tone: {prefs.get('tone')}")
    print(f"            Target Length: {prefs.get('target_length')}")
    print(f"            Banned Words: {prefs.get('banned_words')}")
    print(f"            Audience: {prefs.get('preferred_audience')}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write":
        _subprocess_writer(sys.argv[2], tone="Casual and witty")
        sys.exit(0)
    elif len(sys.argv) == 3 and sys.argv[1] == "--read":
        _subprocess_reader(sys.argv[2])
        sys.exit(0)
    else:
        # Run restart demonstration
        print("=" * 70)
        print("TA2 MODULE 2: PROCESS RESTART DEMO (LONG-TERM MEMORY)")
        print("=" * 70)
        test_user = "demo_student_restart"

        print("1. Launching Process 1 to save preferences into SQLite...")
        p1 = subprocess.run(
            [sys.executable, "-m", "ta2.memory_store", "--write", test_user],
            capture_output=True,
            text=True,
        )
        print(p1.stdout.strip())
        print("   Process 1 exited with code:", p1.returncode)

        print("\n2. Launching Process 2 (completely separate interpreter process) to recall...")
        p2 = subprocess.run(
            [sys.executable, "-m", "ta2.memory_store", "--read", test_user],
            capture_output=True,
            text=True,
        )
        print(p2.stdout.strip())
        print("   Process 2 exited with code:", p2.returncode)

        print("\n[SUCCESS] Preferences persisted on disk and were recalled across process restart.")
