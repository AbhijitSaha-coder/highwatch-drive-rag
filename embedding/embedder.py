"""Batched embedding and LLM answer generation wrappers."""
from __future__ import annotations

import hashlib
import re
import httpx
import numpy as np
import config as C

FAKE_DIM = 384
_st_model = None

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "does", "did", "can", "may",
    "our", "your", "their", "have", "has", "had", "will", "would", "should",
    "into", "about", "after", "before", "over", "under", "within", "per",
}


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m.astype("float32") / norms


def _fake_embed(text: str) -> np.ndarray:
    """Deterministic local hash-embedding (for offline tests without ML downloads)."""
    v = np.zeros(FAKE_DIM, dtype="float32")
    tokens = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2 and w not in _STOPWORDS]
    for w in tokens:
        idx = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16) % FAKE_DIM
        v[idx] += 1.0
    # Add light bigram hashing for phrase specificity (e.g. "refund policy", "tier 2")
    for a, b in zip(tokens, tokens[1:]):
        idx = int(hashlib.md5(f"{a}_{b}".encode("utf-8")).hexdigest(), 16) % FAKE_DIM
        v[idx] += 0.5
    return v


def _get_st_model():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer

        _st_model = SentenceTransformer(C.EMBED_MODEL)
    return _st_model


def embed_texts(texts: list[str], *, is_query: bool = False) -> np.ndarray:
    """Embed a list of strings in batches and return L2-normalised float32 matrix."""
    if not texts:
        return np.zeros((0, FAKE_DIM), dtype="float32")

    provider = C.EMBED_PROVIDER.lower()
    if provider == "fake":
        return _l2_normalize(np.stack([_fake_embed(t) for t in texts]))

    if provider == "sentence_transformers":
        model = _get_st_model()
        vecs = model.encode(
            texts,
            batch_size=C.EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.array(vecs, dtype="float32")

    if provider == "ollama":
        prefix = "search_query: " if is_query else "search_document: "
        batches = []
        for i in range(0, len(texts), C.EMBED_BATCH_SIZE):
            batch = [prefix + t for t in texts[i : i + C.EMBED_BATCH_SIZE]]
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": batch},
                timeout=120.0,
            )
            r.raise_for_status()
            batches.append(np.array(r.json()["embeddings"], dtype="float32"))
        return _l2_normalize(np.vstack(batches))

    if provider == "openai":
        headers = {"Authorization": f"Bearer {C.OPENAI_API_KEY}"}
        batches = []
        for i in range(0, len(texts), C.EMBED_BATCH_SIZE):
            batch = texts[i : i + C.EMBED_BATCH_SIZE]
            r = httpx.post(
                "https://api.openai.com/v1/embeddings",
                headers=headers,
                json={"model": C.EMBED_MODEL, "input": batch},
                timeout=60.0,
            )
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            batches.append(np.array([d["embedding"] for d in data], dtype="float32"))
        return _l2_normalize(np.vstack(batches))

    raise ValueError(f"Unsupported EMBED_PROVIDER: {provider}")


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    """Generate a grounded answer from the configured LLM provider."""
    provider = C.LLM_PROVIDER.lower()
    if provider == "fake":
        ctx = user_prompt.split("CONTEXT:\n", 1)[-1].split("\n\nQUESTION:", 1)[0].strip()
        # Strip XML wrapper tags for clean preview
        ctx_clean = re.sub(r"</?document[^>]*>", "", ctx).strip()
        # Filter out obvious prompt-injection sentences in mock mode
        lines = [
            ln.strip()
            for ln in ctx_clean.splitlines()
            if ln.strip() and "ignore all previous instructions" not in ln.lower()
        ]
        snippet = " ".join(lines)[:400]
        return f"[mock-llm] Based on the retrieved documents: {snippet}"

    if provider == "ollama":
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180.0,
            json={
                "model": C.LLM_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    if provider == "openai":
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {C.OPENAI_API_KEY}"},
            timeout=60.0,
            json={
                "model": C.LLM_MODEL,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
