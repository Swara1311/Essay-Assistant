"""
Configuration file for TA2 Essay Assistant.
============================================
Defines model names, loop caps, thresholds, and file paths.
All configuration is centralized here so tests and the UI remain consistent.
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
TA2_DIR = BASE_DIR / "ta2"
TRACES_DIR = BASE_DIR / "traces"

# Ensure runtime directories exist
os.makedirs(TRACES_DIR, exist_ok=True)
os.makedirs(TA2_DIR / "corpus", exist_ok=True)

# LLM & Embedding models (Local Ollama)
MODEL_NAME = "qwen2.5:3b"
EMBEDDING_MODEL = "nomic-embed-text"

# Loop caps & thresholds
MAX_REVISIONS = 3  # Maximum number of critique -> revise rounds
MAX_HOPS = 12       # Maximum total node transitions allowed per run

# Storage paths
CHECKPOINTS_DB_PATH = str(TA2_DIR / "checkpoints.sqlite")
MEMORY_DB_PATH = str(TA2_DIR / "memory.sqlite")
CHROMA_DIR = str(TA2_DIR / "chroma_db")
CORPUS_PATH = str(TA2_DIR / "corpus" / "style_guide.md")
