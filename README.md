# Draft-Review-Revise Essay Assistant (TA2)

## Run it (step by step)

1. Install Python 3.12 or newer (the memory store uses `sqlite3.connect(autocommit=True)`).
2. Install Ollama from https://ollama.com and, in a terminal, pull both models:
       ollama pull qwen2.5:3b
       ollama pull nomic-embed-text
3. Open a terminal INSIDE this folder (the one containing `ta2/` and `ui/`).
4. Create and activate a virtual environment, then install packages:
   Windows:
       python -m venv venv
       venv\Scripts\activate
   Mac/Linux:
       python3 -m venv venv
       source venv/bin/activate
   then:
       pip install -r requirements.txt
5. Seed the databases (creates the SQLite files and builds the Chroma index):
       python scripts/seed.py
6. Start the app:
       streamlit run ui/app.py

## Other scripts
- `python -m ta2.graph`          short-term memory demo
- `python -m ta2.memory_store`   restart demo for long-term memory
- `python -m ta2.rag`            RAG demo (k=1 vs k=3)
- `python -m ta2.errors`         failure handling demo
- `python -m ta2.agents`         supervisor tests
- `python -m ta2.guard`          guard tests
- `python scripts/evaluate.py`   TA1 vs TA2 comparison (needs your `ta1/essay_assistant.py`, not included here)
- `python generate_ppt.py`       builds presentation.pptx

Run all of these from this folder, not from inside `ta2/` or `ui/`.
