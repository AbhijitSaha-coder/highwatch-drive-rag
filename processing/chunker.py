"""Sentence- and table-aware overlapping chunker that attaches document metadata."""
from __future__ import annotations

import re

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
TABLE_ROW_RE = re.compile(r".+\|.+\|")


def _word_count(text: str) -> int:
    return len(text.split())


def _split_paragraph_into_units(paragraph: str, target_words: int) -> list[str]:
    """Split a paragraph into sentence units while keeping pipe-delimited table rows intact."""
    lines = [ln.strip() for ln in paragraph.splitlines() if ln.strip()]
    if not lines:
        return []

    # If the block contains table rows, keep each row as an atomic unit (with header prefix if possible)
    if any(TABLE_ROW_RE.search(ln) for ln in lines):
        return lines

    joined = " ".join(lines)
    units: list[str] = []
    for sent in SENT_SPLIT.split(joined):
        sent = sent.strip()
        if not sent:
            continue
        if _word_count(sent) > target_words:
            words = sent.split()
            units.extend(
                " ".join(words[i : i + target_words])
                for i in range(0, len(words), target_words)
            )
        else:
            units.append(sent)
    return units


def chunk_document(
    text: str,
    *,
    doc_id: str,
    file_name: str,
    mime_type: str,
    source: str = "gdrive",
    folder_path: str = "",
    modified_time: str = "",
    sha256: str = "",
    target_words: int = 180,
    overlap_words: int = 35,
) -> list[dict]:
    """Split normalized document text into overlapping chunks with full metadata."""
    if not text.strip():
        return []

    folder_parts = {p.lower() for p in folder_path.replace("\\", "/").split("/") if p}
    is_archived = "archive" in folder_parts
    is_restricted = "restricted" in folder_parts

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[tuple[str, bool]] = []  # (text, is_table_row)
    for p in paragraphs:
        is_tbl = any(TABLE_ROW_RE.search(ln) for ln in p.splitlines())
        for u in _split_paragraph_into_units(p, target_words):
            units.append((u, is_tbl))

    chunks: list[dict] = []
    buf: list[tuple[str, bool]] = []

    def render(items: list[tuple[str, bool]]) -> str:
        out: list[str] = []
        for idx, (u, is_tbl) in enumerate(items):
            if idx > 0 and (is_tbl or items[idx - 1][1]):
                out.append("\n")
            elif idx > 0:
                out.append(" ")
            out.append(u)
        return "".join(out).strip()

    def flush(keep_overlap: bool = True) -> None:
        nonlocal buf
        if not buf:
            return
        chunk_text = render(buf)
        if chunk_text:
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_{len(chunks):03d}",
                    "text": chunk_text,
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "mime_type": mime_type,
                    "source": source,
                    "folder_path": folder_path,
                    "modified_time": modified_time,
                    "sha256": sha256,
                    "is_archived": is_archived,
                    "is_restricted": is_restricted,
                    "chunk_index": len(chunks),
                }
            )
        if not keep_overlap or overlap_words <= 0:
            buf = []
            return
        tail: list[tuple[str, bool]] = []
        n = 0
        for item in reversed(buf):
            n += _word_count(item[0])
            tail.insert(0, item)
            if n >= overlap_words:
                break
        buf = tail

    for item in units:
        buf.append(item)
        if _word_count(render(buf)) >= target_words:
            flush(keep_overlap=True)

    flush(keep_overlap=False)
    return chunks
