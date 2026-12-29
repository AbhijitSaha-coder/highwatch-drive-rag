"""Vector store using FAISS (with automatic NumPy cosine fallback), hybrid BM25-lite search, and metadata filtering."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter

import numpy as np
import config as C

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "does", "did", "can", "may",
    "our", "your", "their", "have", "has", "had", "will", "would", "should",
    "is", "in", "on", "at", "to", "of", "by", "an", "as", "it", "be", "or",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) >= 2]


class VectorStore:
    """Stores chunk metadata, normalized embeddings, and persists to disk."""

    def __init__(self, index_dir: str | None = None) -> None:
        self.index_dir = index_dir or C.INDEX_DIR
        self.chunks: list[dict] = []
        self.vectors: np.ndarray = np.zeros((0, 0), dtype="float32")
        self._faiss_index = None
        self.load()

    @property
    def _chunks_path(self) -> str:
        return os.path.join(self.index_dir, "chunks.json")

    @property
    def _vectors_path(self) -> str:
        return os.path.join(self.index_dir, "vectors.npy")

    @property
    def _faiss_path(self) -> str:
        return os.path.join(self.index_dir, "index.faiss")

    def _rebuild_faiss(self) -> None:
        if not HAS_FAISS or self.vectors.size == 0:
            self._faiss_index = None
            return
        dim = self.vectors.shape[1]
        index = faiss.IndexFlatIP(dim)  # inner product on L2-normalised vectors == cosine
        index.add(self.vectors.astype("float32"))
        self._faiss_index = index

    def save(self) -> None:
        os.makedirs(self.index_dir, exist_ok=True)
        with open(self._chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        np.save(self._vectors_path, self.vectors)
        if HAS_FAISS and self._faiss_index is not None:
            faiss.write_index(self._faiss_index, self._faiss_path)

    def load(self) -> None:
        if not (os.path.exists(self._chunks_path) and os.path.exists(self._vectors_path)):
            return
        with open(self._chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.vectors = np.load(self._vectors_path)
        if HAS_FAISS and os.path.exists(self._faiss_path):
            self._faiss_index = faiss.read_index(self._faiss_path)
        else:
            self._rebuild_faiss()

    def replace_document(self, doc_id: str, new_chunks: list[dict], new_vectors: np.ndarray) -> None:
        """Remove any existing chunks for doc_id and append updated chunks/vectors."""
        keep_idx = [i for i, c in enumerate(self.chunks) if c.get("doc_id") != doc_id]
        kept_chunks = [self.chunks[i] for i in keep_idx]
        if keep_idx and self.vectors.size > 0:
            kept_vecs = self.vectors[keep_idx]
            self.vectors = np.vstack([kept_vecs, new_vectors]) if new_vectors.size else kept_vecs
        else:
            self.vectors = (
                new_vectors.copy() if new_vectors.size else np.zeros((0, 0), dtype="float32")
            )
        self.chunks = kept_chunks + new_chunks
        self._rebuild_faiss()

    def rename_document(
        self,
        doc_id: str,
        new_file_name: str,
        new_folder_path: str | None = None,
        new_modified_time: str | None = None,
    ) -> int:
        """Update document name/folder metadata in-place without re-embedding."""
        updated = 0
        for c in self.chunks:
            if c.get("doc_id") == doc_id:
                c["file_name"] = new_file_name
                if new_folder_path is not None:
                    c["folder_path"] = new_folder_path
                    parts = {p.lower() for p in new_folder_path.replace("\\", "/").split("/") if p}
                    c["is_archived"] = "archive" in parts
                    c["is_restricted"] = "restricted" in parts
                if new_modified_time is not None:
                    c["modified_time"] = new_modified_time
                updated += 1
        return updated

    def delete_document(self, doc_id: str) -> None:
        keep_idx = [i for i, c in enumerate(self.chunks) if c.get("doc_id") != doc_id]
        self.chunks = [self.chunks[i] for i in keep_idx]
        if keep_idx and self.vectors.size > 0:
            self.vectors = self.vectors[keep_idx]
        else:
            self.vectors = np.zeros((0, 0), dtype="float32")
        self._rebuild_faiss()

    def _passes_filters(
        self,
        chunk: dict,
        filters: dict[str, str] | None,
        exclude_folders: set[str],
    ) -> bool:
        if exclude_folders:
            parts = {
                p.lower()
                for p in str(chunk.get("folder_path", "")).replace("\\", "/").split("/")
                if p
            }
            if parts & exclude_folders:
                return False
        if not filters:
            return True
        return all(
            str(chunk.get(k, "")).lower() == str(v).lower() for k, v in filters.items()
        )

    def _lexical_scores(self, query_text: str, candidate_indices: list[int]) -> np.ndarray:
        """Compute normalized BM25-lite IDF-weighted overlap scores across candidates."""
        q_tokens = _tokenize(query_text)
        if not q_tokens or not candidate_indices:
            return np.zeros(len(candidate_indices), dtype="float32")

        n_docs = len(candidate_indices)
        doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        doc_lens: list[int] = []

        for idx in candidate_indices:
            c = self.chunks[idx]
            # Include file_name and folder_path lightly so queries mentioning "SOP-SEC-014" match renamed files
            text = f"{c.get('file_name', '')} {c.get('text', '')}"
            toks = _tokenize(text)
            tf = Counter(toks)
            doc_tfs.append(tf)
            doc_lens.append(max(len(toks), 1))
            for tok in set(toks):
                df[tok] += 1

        avg_len = sum(doc_lens) / max(n_docs, 1)
        k1, b = 1.5, 0.75
        scores = np.zeros(n_docs, dtype="float32")

        for i, tf in enumerate(doc_tfs):
            dl = doc_lens[i]
            s = 0.0
            for tok in q_tokens:
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
                denom = freq + k1 * (1.0 - b + b * dl / avg_len)
                s += idf * (freq * (k1 + 1.0)) / denom
            scores[i] = s

        max_s = float(scores.max()) if scores.size else 0.0
        if max_s > 0:
            scores = scores / max_s
        return scores

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 4,
        filters: dict[str, str] | None = None,
        exclude_folders: list[str] | None = None,
        query_text: str | None = None,
        hybrid: bool = False,
        alpha: float = 0.70,
    ) -> list[tuple[dict, float]]:
        """Return top-K (chunk_dict, score) pairs matching optional metadata filters.

        When hybrid=True and query_text is provided, blends vector cosine similarity
        with normalized BM25-lite lexical scoring for stronger exact-term recall
        (e.g. policy codes like SOP-SEC-014, grades like G7, or rare handbook facts).
        """
        if not self.chunks or self.vectors.size == 0:
            return []

        q = query_vec.reshape(1, -1).astype("float32")
        excl = {f.strip().lower() for f in (exclude_folders or []) if f and f.strip()}

        # Fast FAISS path for pure vector search with no filters
        if not filters and not excl and not hybrid and self._faiss_index is not None:
            k = min(top_k, len(self.chunks))
            scores, indices = self._faiss_index.search(q, k)
            return [
                (self.chunks[int(idx)], float(score))
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]

        valid_indices = [
            i for i, c in enumerate(self.chunks) if self._passes_filters(c, filters, excl)
        ]
        if not valid_indices:
            return []

        vec_sims = (self.vectors[valid_indices] @ q[0]).astype("float32")
        if hybrid and query_text:
            lex_scores = self._lexical_scores(query_text, valid_indices)
            final_scores = alpha * vec_sims + (1.0 - alpha) * lex_scores
        else:
            final_scores = vec_sims

        order = np.argsort(-final_scores)[:top_k]
        return [(self.chunks[valid_indices[int(pos)]], float(final_scores[int(pos)])) for pos in order]

    def list_documents(self) -> list[dict]:
        """Summarize indexed documents by doc_id, including duplicate detection."""
        docs: dict[str, dict] = {}
        seen_hashes: dict[str, str] = {}
        for c in self.chunks:
            doc_id = c["doc_id"]
            if doc_id not in docs:
                sha = c.get("sha256", "")
                dup_of = seen_hashes.get(sha) if sha else None
                if sha and sha not in seen_hashes:
                    seen_hashes[sha] = c["file_name"]
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "file_name": c["file_name"],
                    "folder_path": c.get("folder_path", ""),
                    "mime_type": c["mime_type"],
                    "source": c["source"],
                    "modified_time": c.get("modified_time", ""),
                    "is_archived": bool(c.get("is_archived", False)),
                    "is_restricted": bool(c.get("is_restricted", False)),
                    "duplicate_of": dup_of,
                    "chunks": 0,
                }
            docs[doc_id]["chunks"] += 1
        return list(docs.values())
