"""Document parsing and text normalization for PDF, Google Docs, DOCX, TXT, and MD.

Handles real-world edge cases cleanly via DocumentParseError:
- Encrypted / password-protected PDFs
- Corrupt PDFs or DOCX archives
- Scanned / image-only PDFs with no extractable text
- Empty files
- Non-UTF-8 encodings (cp1252 / latin-1 fallback)
- Tabular data in PDFs and DOCX files preserved as pipe-separated rows
"""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile

DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed into usable text."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail or reason
        super().__init__(f"{reason}: {self.detail}" if detail else reason)


def normalize_text(text: str) -> str:
    """Clean whitespace, hyphenated line breaks, and repeated blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join hyphenated line wraps
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode_text_bytes(content: bytes) -> str:
    """Decode plain text bytes with UTF-8 first, then Windows-1252 / Latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _extract_pdf(content: bytes, min_chars: int = 10) -> str:
    import pymupdf

    if not content:
        raise DocumentParseError("empty_document", "PDF file is empty (0 bytes).")

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentParseError("corrupt_pdf", f"Failed to open PDF: {exc}") from exc

    try:
        if doc.needs_pass:
            raise DocumentParseError("encrypted_pdf", "PDF is password-protected.")

        parts: list[str] = []
        for page in doc:
            page_text = _extract_pdf_page_with_tables(page)
            if page_text.strip():
                parts.append(page_text)

        text = normalize_text("\n\n".join(parts))
        if len(text) < min_chars:
            raise DocumentParseError(
                "scanned_pdf_no_text",
                "PDF contains no extractable text (possibly a scanned image PDF).",
            )
        return text
    finally:
        doc.close()


def _extract_pdf_page_with_tables(page) -> str:
    """Extract PDF page text while preserving table rows as pipe-separated lines."""
    try:
        finder = page.find_tables()
        tables = list(finder.tables) if finder else []
    except Exception:
        tables = []

    if not tables:
        return page.get_text("text")

    # Collect text outside tables and format table rows cleanly
    table_rects = [t.bbox for t in tables]
    blocks = page.get_text("blocks")
    output_items: list[tuple[float, str]] = []

    for b in blocks:
        bx0, by0, bx1, by1, btext = b[0], b[1], b[2], b[3], b[4]
        if not btext or not btext.strip():
            continue
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        inside_table = any(
            tx0 - 2 <= cx <= tx1 + 2 and ty0 - 2 <= cy <= ty1 + 2
            for tx0, ty0, tx1, ty1 in table_rects
        )
        if not inside_table:
            output_items.append((by0, btext.strip()))

    for t in tables:
        rows = t.extract() or []
        formatted_rows: list[str] = []
        for row in rows:
            cells = [re.sub(r"\s+", " ", (c or "").strip()) for c in row]
            if any(cells):
                formatted_rows.append(" | ".join(cells))
        if formatted_rows:
            output_items.append((t.bbox[1], "\n".join(formatted_rows)))

    output_items.sort(key=lambda item: item[0])
    return "\n\n".join(text for _, text in output_items)


def _extract_docx(content: bytes, min_chars: int = 10) -> str:
    """Extract paragraphs and tables in document order from a DOCX archive."""
    if not content:
        raise DocumentParseError("empty_document", "DOCX file is empty (0 bytes).")

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            xml_bytes = zf.read("word/document.xml")
    except Exception as exc:
        raise DocumentParseError("corrupt_docx", f"Failed to read DOCX archive: {exc}") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DocumentParseError("corrupt_docx", f"Malformed DOCX XML: {exc}") from exc

    body = root.find(f"{W_NS}body")
    if body is None:
        raise DocumentParseError("empty_document", "DOCX body is empty.")

    blocks: list[str] = []
    for child in body:
        if child.tag == f"{W_NS}p":
            para = "".join(t.text or "" for t in child.findall(f".//{W_NS}t")).strip()
            if para:
                blocks.append(para)
        elif child.tag == f"{W_NS}tbl":
            rows: list[str] = []
            for row in child.findall(f"{W_NS}tr"):
                cells = [
                    re.sub(r"\s+", " ", "".join(t.text or "" for t in cell.findall(f".//{W_NS}t")).strip())
                    for cell in row.findall(f"{W_NS}tc")
                ]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append("\n".join(rows))

    text = normalize_text("\n\n".join(blocks))
    if len(text) < min_chars:
        raise DocumentParseError("empty_document", "DOCX contains insufficient extractable text.")
    return text


def extract_text(content: bytes, file_name: str, mime_type: str, min_chars: int = 10) -> str:
    """Extract and normalize plain text from raw document bytes."""
    ext = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""

    if mime_type == "application/pdf" or ext == "pdf":
        return _extract_pdf(content, min_chars=min_chars)

    if mime_type == DOCX_MIME_TYPE or ext == "docx":
        return _extract_docx(content, min_chars=min_chars)

    if not content:
        raise DocumentParseError("empty_document", "File is empty (0 bytes).")

    text = normalize_text(_decode_text_bytes(content))
    if len(text) < min_chars:
        raise DocumentParseError("empty_document", "Document contains no usable text.")
    return text
