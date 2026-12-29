"""Central configuration for Highwatch Drive RAG."""
import os

# Storage paths
DATA_DIR = os.getenv("DATA_DIR", "data")
SYNC_STATE_FILE = os.getenv("SYNC_STATE_FILE", os.path.join(DATA_DIR, "sync_state.json"))
LOCAL_CACHE_DIR = os.getenv("LOCAL_CACHE_DIR", os.path.join(DATA_DIR, "docs"))
INDEX_DIR = os.getenv("INDEX_DIR", os.path.join(DATA_DIR, "index"))

# Google Drive connector settings
GDRIVE_AUTH_MODE = os.getenv("GDRIVE_AUTH_MODE", "mock")  # "service_account" | "oauth" | "mock"
GDRIVE_CREDENTIALS_FILE = os.getenv("GDRIVE_CREDENTIALS_FILE", "credentials/service_account.json")
GDRIVE_TOKEN_FILE = os.getenv("GDRIVE_TOKEN_FILE", "credentials/token.json")
GDRIVE_FOLDER_ID = os.getenv("GDRIVE_FOLDER_ID", "")
MOCK_DRIVE_DIR = os.getenv("MOCK_DRIVE_DIR", "sample_docs")

# Processing / chunking
CHUNK_TARGET_WORDS = int(os.getenv("CHUNK_TARGET_WORDS", "180"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "35"))
MIN_TEXT_CHARS = int(os.getenv("MIN_TEXT_CHARS", "10"))

# Embedding provider: "sentence_transformers" | "ollama" | "openai" | "fake"
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "sentence_transformers")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")

# LLM provider: "ollama" | "openai" | "fake"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Retrieval settings
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.25"))
ENABLE_HYBRID_SEARCH = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() in ("1", "true", "yes")
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.70"))  # weight for vector sim; (1 - alpha) for lexical
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "128"))

# Optional default folder exclusions (comma-separated, e.g. "Archive,Restricted")
DEFAULT_EXCLUDE_FOLDERS = [
    f.strip() for f in os.getenv("DEFAULT_EXCLUDE_FOLDERS", "").split(",") if f.strip()
]
