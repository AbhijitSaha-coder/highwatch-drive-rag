"""Unit & integration tests for Highwatch Drive RAG (runs offline with fake providers)."""
import os
import shutil
import tempfile
import unittest

os.environ["GDRIVE_AUTH_MODE"] = "mock"
os.environ["EMBED_PROVIDER"] = "fake"
os.environ["LLM_PROVIDER"] = "fake"

import config as C
from connectors.gdrive import GoogleDriveConnector
from embedding.embedder import embed_texts
from processing.chunker import chunk_document
from processing.parser import DocumentParseError, extract_text, normalize_text
from search.vector_store import VectorStore

C.EMBED_PROVIDER = "fake"
C.LLM_PROVIDER = "fake"

NIMBUS_DIR = os.path.join("nimbus_sample_data", "drive_upload")


class TestProcessing(unittest.TestCase):
    def test_normalize_text_joins_hyphenated_wraps(self):
        raw = "compli-\nance   policy\r\n\r\n\r\nline two"
        self.assertEqual(normalize_text(raw), "compliance policy\n\nline two")

    def test_extract_text_plain_utf8(self):
        out = extract_text(b"Refund window is 30 days.", "refund.txt", "text/plain")
        self.assertEqual(out, "Refund window is 30 days.")

    def test_chunk_document_attaches_metadata(self):
        text = "Customers may request a full refund within 30 days. " * 15
        chunks = chunk_document(
            text,
            doc_id="doc1",
            file_name="refund_policy.txt",
            mime_type="text/plain",
            source="gdrive",
            folder_path="Policies",
            target_words=40,
            overlap_words=10,
        )
        self.assertGreaterEqual(len(chunks), 2)
        for c in chunks:
            self.assertEqual(c["doc_id"], "doc1")
            self.assertEqual(c["file_name"], "refund_policy.txt")
            self.assertEqual(c["source"], "gdrive")
            self.assertEqual(c["folder_path"], "Policies")
            self.assertFalse(c["is_archived"])
            self.assertFalse(c["is_restricted"])

    def test_archive_and_restricted_flags(self):
        c_arch = chunk_document(
            "Old refund policy text.", doc_id="a1", file_name="old.pdf",
            mime_type="application/pdf", folder_path="Archive",
        )
        c_rest = chunk_document(
            "Confidential salaries.", doc_id="r1", file_name="comp.txt",
            mime_type="text/plain", folder_path="Restricted",
        )
        self.assertTrue(c_arch[0]["is_archived"])
        self.assertFalse(c_arch[0]["is_restricted"])
        self.assertTrue(c_rest[0]["is_restricted"])
        self.assertFalse(c_rest[0]["is_archived"])


class TestVectorStore(unittest.TestCase):
    def test_replace_rename_filter_delete_and_persist(self):
        tmp = tempfile.mkdtemp()
        try:
            store = VectorStore(index_dir=tmp)
            c1 = chunk_document(
                "Customers may request a full refund within 30 days for annual plans.",
                doc_id="d1",
                file_name="refund_policy.txt",
                mime_type="text/plain",
                folder_path="Policies",
                sha256="aaa",
            )
            c2 = chunk_document(
                "All production data must be encrypted using AES-256 and TLS 1.3.",
                doc_id="d2",
                file_name="compliance_sop.txt",
                mime_type="text/plain",
                folder_path="Archive",
                sha256="bbb",
            )
            v1 = embed_texts([c["text"] for c in c1])
            v2 = embed_texts([c["text"] for c in c2])
            store.replace_document("d1", c1, v1)
            store.replace_document("d2", c2, v2)

            # Rename without re-embedding
            renamed = store.rename_document("d2", "SOP-SEC-014.txt", "SOPs")
            self.assertEqual(renamed, 1)
            store.save()

            # Reload from disk
            reloaded = VectorStore(index_dir=tmp)
            self.assertEqual(len(reloaded.list_documents()), 2)

            q = embed_texts(["What is our refund policy?"], is_query=True)[0]
            hits = reloaded.search(q, top_k=2, query_text="What is our refund policy?", hybrid=True)
            self.assertEqual(hits[0][0]["file_name"], "refund_policy.txt")

            # Metadata filter restricts search strictly to renamed SOP-SEC-014.txt
            filtered = reloaded.search(q, top_k=2, filters={"file_name": "SOP-SEC-014.txt"})
            self.assertEqual(len(filtered), 1)
            self.assertEqual(filtered[0][0]["file_name"], "SOP-SEC-014.txt")

            # Exclude SOPs folder
            excl = reloaded.search(q, top_k=2, exclude_folders=["SOPs"])
            self.assertEqual(len(excl), 1)
            self.assertEqual(excl[0][0]["file_name"], "refund_policy.txt")

            # Delete document
            reloaded.delete_document("d1")
            self.assertEqual(len(reloaded.list_documents()), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(os.path.isdir(NIMBUS_DIR), "nimbus_sample_data not present")
class TestNimbusSampleData(unittest.TestCase):
    def test_connector_discovers_subfolders_and_ignores_png(self):
        conn = GoogleDriveConnector(auth_mode="mock", mock_dir=NIMBUS_DIR)
        files = conn.list_files()
        names = {f["name"] for f in files}
        folders = {f["folder_path"] for f in files}
        self.assertIn("Policies", folders)
        self.assertIn("HR", folders)
        self.assertIn("SOPs", folders)
        self.assertIn("Archive", folders)
        self.assertIn("Restricted", folders)
        self.assertIn("Edge_Cases", folders)
        self.assertNotIn("Office_Photo.png", names)
        self.assertIn("Compliance_Policy.docx", names)
        self.assertIn("Leave_Policy.docx", names)

    def test_edge_cases_handled_gracefully(self):
        conn = GoogleDriveConnector(auth_mode="mock", mock_dir=NIMBUS_DIR)
        by_name = {f["name"]: f for f in conn.list_files()}

        # Latin-1 decoded without replacement characters
        df_lat = conn.download_file(by_name["Cafeteria_Notice_latin1.txt"])
        txt_lat = extract_text(df_lat.content, df_lat.file_name, df_lat.mime_type)
        self.assertIn("Café Nimbus", txt_lat)
        self.assertIn("crème brûlée", txt_lat)
        self.assertNotIn("\ufffd", txt_lat)

        # Encrypted PDF
        df_lock = conn.download_file(by_name["Board_Minutes_Locked.pdf"])
        with self.assertRaises(DocumentParseError) as ctx:
            extract_text(df_lock.content, df_lock.file_name, df_lock.mime_type)
        self.assertEqual(ctx.exception.reason, "encrypted_pdf")

        # Corrupt PDF
        df_bad = conn.download_file(by_name["Corrupt_Report.pdf"])
        with self.assertRaises(DocumentParseError) as ctx:
            extract_text(df_bad.content, df_bad.file_name, df_bad.mime_type)
        self.assertEqual(ctx.exception.reason, "corrupt_pdf")

        # Empty TXT
        df_empty = conn.download_file(by_name["Empty_Notes.txt"])
        with self.assertRaises(DocumentParseError) as ctx:
            extract_text(df_empty.content, df_empty.file_name, df_empty.mime_type)
        self.assertEqual(ctx.exception.reason, "empty_document")

        # Scanned PDF (no extractable text)
        df_scan = conn.download_file(by_name["Vendor_Agreement_Scanned.pdf"])
        with self.assertRaises(DocumentParseError) as ctx:
            extract_text(df_scan.content, df_scan.file_name, df_scan.mime_type)
        self.assertEqual(ctx.exception.reason, "scanned_pdf_no_text")

    def test_docx_and_pdf_table_extraction(self):
        conn = GoogleDriveConnector(auth_mode="mock", mock_dir=NIMBUS_DIR)
        by_name = {f["name"]: f for f in conn.list_files()}

        # Leave_Policy.docx table row preserved
        df_leave = conn.download_file(by_name["Leave_Policy.docx"])
        txt_leave = extract_text(df_leave.content, df_leave.file_name, df_leave.mime_type)
        self.assertIn("Intern | 6 | 4 | 4", txt_leave)

        # Travel_Expense_Policy.pdf table row preserved
        df_travel = conn.download_file(by_name["Travel_Expense_Policy.pdf"])
        txt_travel = extract_text(df_travel.content, df_travel.file_name, df_travel.mime_type)
        self.assertIn("G7, Tier 2", txt_travel)
        self.assertIn("6400", txt_travel)

    def test_hybrid_retrieval_finds_key_facts(self):
        tmp = tempfile.mkdtemp()
        try:
            conn = GoogleDriveConnector(auth_mode="mock", mock_dir=NIMBUS_DIR)
            store = VectorStore(index_dir=tmp)
            for meta in conn.list_files():
                df = conn.download_file(meta)
                try:
                    text = extract_text(df.content, df.file_name, df.mime_type)
                except DocumentParseError:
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
                if chunks:
                    vecs = embed_texts([c["text"] for c in chunks], is_query=False)
                    store.replace_document(df.doc_id, chunks, vecs)

            # Duplicate detected (Archive copy of IT_Security_SOP.txt)
            docs = store.list_documents()
            dups = [d for d in docs if d["duplicate_of"] is not None]
            self.assertGreaterEqual(len(dups), 1)

            cases = [
                ("What is our refund policy?", ["Archive"], "Refund_Policy.pdf"),
                ("What are our company policies on compliance?", ["Archive"], "Compliance_Policy.docx"),
                ("How many earned leaves does an intern get?", ["Archive"], "Leave_Policy.docx"),
                ("What is the hotel limit for grade G7 in a Tier 2 city?", ["Archive"], "Travel_Expense_Policy.pdf"),
                ("What should I do if I lose my laptop?", ["Archive"], "IT_Security_SOP.txt"),
                ("What is the annual learning budget?", ["Archive"], "Employee_Handbook.pdf"),
                ("When are supplier deliveries?", ["Archive"], "Supplier_Email.txt"),
                ("What is the Chief Executive compensation?", ["Archive"], "Leadership_Compensation.txt"),
            ]
            for query, excl, expected_file in cases:
                qv = embed_texts([query], is_query=True)[0]
                hits = store.search(qv, top_k=3, exclude_folders=excl, query_text=query, hybrid=True)
                hit_files = [h[0]["file_name"] for h in hits]
                self.assertIn(expected_file, hit_files, f"Query '{query}' got {hit_files}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
