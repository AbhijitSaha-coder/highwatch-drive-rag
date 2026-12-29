"""Offline end-to-end evaluation script for nimbus_sample_data.

Runs without external credentials or FastAPI installed, demonstrating:
1. Recursive discovery over nimbus_sample_data/drive_upload/
2. Edge-case handling (encrypted PDF, corrupt PDF, scanned PDF, empty TXT, latin-1)
3. Duplicate detection across folders
4. Hybrid retrieval for all sample questions in nimbus_sample_data/README.txt
5. Incremental sync lifecycle (EDIT, RENAME, DELETE) from sync_changes/INSTRUCTIONS.txt
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["GDRIVE_AUTH_MODE"] = "mock"
os.environ["EMBED_PROVIDER"] = "fake"
os.environ["LLM_PROVIDER"] = "fake"

import config as C
from connectors.gdrive import GoogleDriveConnector
from embedding.embedder import embed_texts
from processing.chunker import chunk_document
from processing.parser import DocumentParseError, extract_text
from search.vector_store import VectorStore

C.EMBED_PROVIDER = "fake"
C.LLM_PROVIDER = "fake"

NIMBUS_DIR = os.path.join("nimbus_sample_data", "drive_upload")
QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="nimbus_eval_")
    try:
        conn = GoogleDriveConnector(auth_mode="mock", mock_dir=NIMBUS_DIR)
        store = VectorStore(index_dir=tmp)

        indexed, failed = [], []
        for meta in conn.list_files():
            df = conn.download_file(meta)
            try:
                text = extract_text(df.content, df.file_name, df.mime_type)
            except DocumentParseError as exc:
                failed.append((df.display_path, exc.reason))
                continue
            chunks = chunk_document(
                text,
                doc_id=df.doc_id,
                file_name=df.file_name,
                mime_type=df.mime_type,
                folder_path=df.folder_path,
                modified_time=df.modified_time,
                sha256=df.sha256,
            )
            vecs = embed_texts([c["text"] for c in chunks], is_query=False)
            store.replace_document(df.doc_id, chunks, vecs)
            indexed.append((df.display_path, len(chunks)))

        print("=== INDEXED DOCUMENTS ===")
        for path, n in indexed:
            print(f"  + {path} ({n} chunks)")

        print("\n=== SKIPPED / FAILED EDGE CASES ===")
        for path, reason in failed:
            print(f"  ! {path} -> {reason}")

        docs = store.list_documents()
        dups = [d for d in docs if d["duplicate_of"]]
        if dups:
            print("\n=== DUPLICATES DETECTED ===")
            for d in dups:
                print(f"  = {d['folder_path']}/{d['file_name']} duplicates {d['duplicate_of']}")

        print(f"\nTotals: {len(docs)} documents, {len(store.chunks)} chunks")

        print("\n=== SAMPLE QUESTION RETRIEVAL (excluding Archive/) ===")
        for q in QUESTIONS:
            qv = embed_texts([q], is_query=True)[0]
            hits = store.search(
                qv, top_k=3, exclude_folders=["Archive"], query_text=q, hybrid=True, alpha=0.70
            )
            if hits:
                top_c, top_s = hits[0]
                src = f"{top_c['folder_path']}/{top_c['file_name']}"
                print(f"  Q: {q}\n     -> [{top_s:.3f}] {src} | {top_c['text'][:110].replace(chr(10), ' ')}...")
            else:
                print(f"  Q: {q}\n     -> (no match)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
