from pathlib import Path

OLLAMA_BASE_URL = "http://localhost:11434"
CHAT_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = DATA_DIR / "episodic.faiss"
EPISODES_PATH = DATA_DIR / "episodes.json"
FACTS_DB_PATH = DATA_DIR / "facts.db"

CONSOLIDATION_BATCH_SIZE = 20
TOP_K = 5
BM25_WEIGHT = 0.3
FAISS_WEIGHT = 0.7
RRF_K = 60
