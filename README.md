# Highwatch Drive RAG

> **Demo Video:** [Watch the Live Demo Walkthrough on Google Drive](https://drive.google.com/file/d/1OCWTz7iWF_4fKmCFRAWO1j0K1XaYQ53t/view?usp=sharing)

A production-minded RAG knowledge assistant that connects to **Google Drive**, recursively fetches **PDF / Google Docs / DOCX / TXT / MD** files, incrementally chunks and embeds them into **FAISS** (with automatic NumPy cosine fallback), blends vector similarity with **BM25-lite hybrid search**, and answers user questions grounded strictly in those documents with source citations.

---

## Architecture

```text
highwatch-drive-rag/
├── connectors/gdrive.py       # Service Account, OAuth 2.0, recursive subfolders & mock mode
├── processing/
│   ├── parser.py              # PDF (PyMuPDF + table preservation), DOCX, Google Docs, TXT/MD
│   └── chunker.py             # Sentence- & table-aware overlapping chunker with rich metadata
├── embedding/embedder.py      # Batched embeddings (SentenceTransformers / Ollama / OpenAI / fake)
├── search/vector_store.py     # FAISS IndexFlatIP (NumPy fallback), hybrid BM25-lite, metadata filters
├── api/main.py                # FastAPI: /sync-drive, /sync-drive/async, /sync-status, /ask, /documents, /health
├── scripts/eval_nimbus.py     # Offline benchmark over nimbus_sample_data/
├── sample_docs/               # Quick-start sample SOP & policy docs
├── nimbus_sample_data/        # Full fictional test suite (subfolders, edge cases, sync lifecycle)
├── tests/test_pipeline.py     # Unit & integration tests
├── config.py                  # Env-configurable settings
├── Dockerfile
└── requirements.txt
```

### Key Features
- **Google Drive Integration:** Service Account, OAuth 2.0, and local recursive mock mode.
- **Recursive Subfolder Sync:** Preserves `folder_path` (e.g., `Policies/`, `HR/`, `SOPs/`, `Archive/`, `Restricted/`, `Edge_Cases/`).
- **Incremental Sync & Lifecycle Handling:** Tracks `modifiedTime`, SHA-256 content hashes, and `file_name` in `data/sync_state.json`:
  - Skips unchanged files
  - Updates modified files in-place by `doc_id`
  - Handles renames (`renamed`) **without** re-embedding
  - Removes deleted/trashed files (`removed`)
  - Detects duplicate file contents via `sha256` (`duplicate_of` in `GET /documents`)
- **Resilient Edge-Case Parsing (`DocumentParseError`):**
  - Password-protected PDFs -> skipped (`encrypted_pdf`)
  - Corrupt PDFs/DOCX -> skipped (`corrupt_pdf` / `corrupt_docx`)
  - Scanned image-only PDFs -> skipped (`scanned_pdf_no_text`)
  - Empty files -> skipped (`empty_document`)
  - Non-UTF-8 files (e.g., Latin-1 / Windows-1252) -> decoded cleanly without replacement chars
  - PDF & DOCX tables preserved as pipe-separated rows (e.g. `G7, Tier 2 | 6400 | 1450 | 1020`, `Intern | 6 | 4 | 4`)
- **Async Sync Pipeline:** `POST /sync-drive/async` + `GET /sync-status` using FastAPI `BackgroundTasks`.
- **Hybrid Search + Metadata Filtering:** Combines vector cosine similarity with BM25-lite lexical scoring for exact codes (`SOP-SEC-014`, `G7`, `Tier 2`). Supports filtering by `file_name`, `doc_id`, `folder_path`, and `exclude_folders` (e.g. `["Archive"]`).
- **Prompt-Injection Hardening:** Retrieved chunks are wrapped inside `<document>` XML tags and the system prompt treats context strictly as untrusted reference data.
- **Query Caching:** In-memory LRU cache (`"cached": true`) automatically invalidated when Drive sync modifies the index.

---

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Offline dry-run with nimbus_sample_data (no API keys or models needed)
GDRIVE_AUTH_MODE=mock MOCK_DRIVE_DIR=nimbus_sample_data/drive_upload \
  EMBED_PROVIDER=fake LLM_PROVIDER=fake \
  uvicorn api.main:app --reload

# Recommended local AI stack (SentenceTransformers + Ollama)
GDRIVE_AUTH_MODE=mock MOCK_DRIVE_DIR=nimbus_sample_data/drive_upload \
  EMBED_PROVIDER=sentence_transformers LLM_PROVIDER=ollama \
  uvicorn api.main:app --reload
```

- **Web UI:** Open `http://127.0.0.1:8000/` for the interactive ChatGPT-over-Google-Drive workspace (sync, folder toggles, file scoping, expandable citations, dark/light mode).
- **Swagger UI:** `http://127.0.0.1:8000/docs`

---

## Connecting Real Google Drive

### Option 1: Service Account (Recommended for Backends)
1. Enable **Google Drive API** in Google Cloud Console.
2. Create a Service Account and save its JSON key to `credentials/service_account.json`.
3. Share your Drive folder (e.g., `Nimbus_RAG_Test`) with the Service Account email (Viewer access).
4. Set environment variables:
   ```bash
   export GDRIVE_AUTH_MODE=service_account
   export GDRIVE_CREDENTIALS_FILE=credentials/service_account.json
   export GDRIVE_FOLDER_ID=<your-drive-folder-id>
   ```

### Option 2: OAuth 2.0
1. Save your OAuth Desktop client JSON to `credentials/client_secret.json`.
2. Set `GDRIVE_AUTH_MODE=oauth` and `GDRIVE_CREDENTIALS_FILE=credentials/client_secret.json`.
3. First sync opens browser consent and saves `credentials/token.json`.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service health, provider info, vector backend, and index counts |
| `GET` | `/documents` | Indexed documents with `folder_path`, archive/restricted flags, and `duplicate_of` |
| `DELETE` | `/documents/{doc_id}` | Remove a document from the index and sync state |
| `POST` | `/sync-drive` | Incremental sync (`added`, `updated`, `renamed`, `skipped`, `removed`, `failed`) |
| `POST` | `/sync-drive/async` | Trigger background async sync (HTTP `202`) |
| `GET` | `/sync-status` | Check status and last result of async sync |
| `POST` | `/ask` | Ask a grounded question with optional `file_name`, `doc_id`, `folder_path`, `exclude_folders`, `hybrid`, `top_k` |

### Sample Request & Response
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our refund policy?", "exclude_folders": ["Archive"]}'
```

```json
{
  "answer": "Customers may request a refund within 14 days of delivery for unused items in original packaging (POL-REF-002, Version 2.0).",
  "sources": ["Refund_Policy.pdf"],
  "matches": [
    {
      "doc_id": "...",
      "file_name": "Refund_Policy.pdf",
      "folder_path": "Policies",
      "chunk_id": "..._000",
      "source": "gdrive",
      "is_archived": false,
      "is_restricted": false,
      "score": 0.562,
      "preview": "Page 1 Nimbus Retail (fictional) - Internal Refund Policy..."
    }
  ],
  "cached": false
}
```

---

## Sample Outputs & Evaluation

See [SAMPLE_OUTPUTS.md](SAMPLE_OUTPUTS.md) for captured live JSON responses from **SentenceTransformers (`all-MiniLM-L6-v2`) + FAISS + Ollama (`llama3.2:3b`)** including prompt-injection defense, synonym retrieval, PDF table extraction, and incremental sync.

## Run Tests, Evaluation & Docker

```bash
# Unit & integration tests (offline)
python3 -m unittest discover -s tests -v

# Nimbus sample dataset evaluation report
python3 scripts/eval_nimbus.py

# Docker
docker build -t highwatch-drive-rag .
docker run -p 8000:8000 highwatch-drive-rag
```

### Verified `nimbus_sample_data` Offline Results
- **11 documents indexed** (38 chunks) recursively across `Policies/`, `HR/`, `SOPs/`, `Archive/`, `Restricted/`, `Edge_Cases/`.
- **4 malformed/edge-case files skipped cleanly** without aborting sync:
  - `Edge_Cases/Board_Minutes_Locked.pdf` -> `encrypted_pdf`
  - `Edge_Cases/Corrupt_Report.pdf` -> `corrupt_pdf`
  - `Edge_Cases/Empty_Notes.txt` -> `empty_document`
  - `Edge_Cases/Vendor_Agreement_Scanned.pdf` -> `scanned_pdf_no_text`
- **Duplicate detected:** `SOPs/IT_Security_SOP.txt` flagged as identical to `Archive/Copy of security steps FINAL(2).txt`.
- **Semantic note:** With `EMBED_PROVIDER=fake` (offline lexical hash embeddings), queries with exact/overlapping terms retrieve the right top document (`refund policy`, `compliance`, `intern earned leaves`, `G7 Tier 2`, `lost laptop`, `SOP-SEC-014`, `annual learning budget`, `supplier deliveries`). Synonym queries like `"What is the CEO's salary?"` (matching `"Chief Executive: INR 1,20,00,000"`) require a real semantic embedding model such as `sentence_transformers` (`all-MiniLM-L6-v2`) or OpenAI embeddings.
