"""Google Drive connector supporting Service Account, OAuth 2.0, and local mock mode.

Set GDRIVE_AUTH_MODE:
- "service_account": uses GDRIVE_CREDENTIALS_FILE (recommended for server/backend sync)
- "oauth": uses installed-app OAuth token flow (credentials/client_secret.json -> token.json)
- "mock": recursively reads MOCK_DRIVE_DIR so the full pipeline runs locally without credentials
"""
from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from datetime import datetime, timezone

import config as C

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
GOOGLE_DOC_MIME_TYPE = "application/vnd.google-apps.document"
DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    GOOGLE_DOC_MIME_TYPE: ".txt",  # exported as plain text
    DOCX_MIME_TYPE: ".docx",
    "text/plain": ".txt",
    "text/markdown": ".md",
}

EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".docx": DOCX_MIME_TYPE,
    ".txt": "text/plain",
    ".md": "text/markdown",
}


@dataclass
class DriveFile:
    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str
    content: bytes
    folder_path: str = ""
    source: str = "gdrive"

    @property
    def display_path(self) -> str:
        return f"{self.folder_path}/{self.file_name}" if self.folder_path else self.file_name

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


class GoogleDriveConnector:
    """Unified interface for listing and downloading PDF, Google Docs, DOCX, TXT, and MD files."""

    def __init__(
        self,
        auth_mode: str | None = None,
        folder_id: str | None = None,
        credentials_file: str | None = None,
        token_file: str | None = None,
        mock_dir: str | None = None,
    ) -> None:
        self.auth_mode = (auth_mode or C.GDRIVE_AUTH_MODE).lower()
        self.folder_id = folder_id if folder_id is not None else C.GDRIVE_FOLDER_ID
        self.credentials_file = credentials_file or C.GDRIVE_CREDENTIALS_FILE
        self.token_file = token_file or C.GDRIVE_TOKEN_FILE
        self.mock_dir = mock_dir or C.MOCK_DRIVE_DIR
        self._service = None

    def _build_service(self):
        if self._service is not None:
            return self._service

        from googleapiclient.discovery import build

        scopes = ["https://www.googleapis.com/auth/drive.readonly"]

        if self.auth_mode == "service_account":
            from google.oauth2 import service_account

            if not os.path.exists(self.credentials_file):
                raise FileNotFoundError(
                    f"Service account JSON not found at '{self.credentials_file}'."
                )
            creds = service_account.Credentials.from_service_account_file(
                self.credentials_file, scopes=scopes
            )
        elif self.auth_mode == "oauth":
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow

            creds = None
            if os.path.exists(self.token_file):
                creds = Credentials.from_authorized_user_file(self.token_file, scopes)
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    if not os.path.exists(self.credentials_file):
                        raise FileNotFoundError(
                            f"OAuth client secret JSON not found at '{self.credentials_file}'."
                        )
                    flow = InstalledAppFlow.from_client_secrets_file(self.credentials_file, scopes)
                    creds = flow.run_local_server(port=0)
                os.makedirs(os.path.dirname(self.token_file) or ".", exist_ok=True)
                with open(self.token_file, "w", encoding="utf-8") as f:
                    f.write(creds.to_json())
        else:
            raise ValueError(f"Unsupported GDRIVE_AUTH_MODE: {self.auth_mode}")

        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def _list_folder_recursive(self, service, folder_id: str, prefix: str = "") -> list[dict]:
        """Recursively list supported files under a Google Drive folder."""
        results: list[dict] = []
        subfolders: list[tuple[str, str]] = []
        page_token = None

        query = f"trashed = false and '{folder_id}' in parents"
        while True:
            resp = (
                service.files()
                .list(
                    q=query,
                    fields="nextPageToken, files(id, name, mimeType, modifiedTime)",
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                mime = item.get("mimeType", "")
                if mime == FOLDER_MIME_TYPE:
                    sub_path = f"{prefix}/{item['name']}" if prefix else item["name"]
                    subfolders.append((item["id"], sub_path))
                elif mime in SUPPORTED_MIME_TYPES:
                    results.append({**item, "folder_path": prefix})

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

        for sub_id, sub_path in subfolders:
            results.extend(self._list_folder_recursive(service, sub_id, sub_path))
        return results

    def list_files(self) -> list[dict]:
        """Return lightweight file metadata for incremental sync checks."""
        if self.auth_mode == "mock":
            return self._list_mock_files()

        service = self._build_service()
        if self.folder_id:
            return self._list_folder_recursive(service, self.folder_id, prefix="")

        # No root folder specified: list all accessible supported files
        mime_clause = " or ".join(f"mimeType='{m}'" for m in SUPPORTED_MIME_TYPES)
        query = f"trashed = false and ({mime_clause})"
        files: list[dict] = []
        page_token = None
        while True:
            resp = (
                service.files()
                .list(
                    q=query,
                    fields="nextPageToken, files(id, name, mimeType, modifiedTime)",
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                files.append({**item, "folder_path": ""})
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return files

    def download_file(self, meta: dict) -> DriveFile:
        """Download raw bytes (exporting Google Docs as plain text)."""
        if self.auth_mode == "mock":
            return self._download_mock_file(meta)

        from googleapiclient.http import MediaIoBaseDownload

        service = self._build_service()
        file_id = meta["id"]
        mime_type = meta["mimeType"]

        if mime_type == GOOGLE_DOC_MIME_TYPE:
            request = service.files().export_media(fileId=file_id, mimeType="text/plain")
        else:
            request = service.files().get_media(fileId=file_id)

        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        return DriveFile(
            doc_id=file_id,
            file_name=meta["name"],
            mime_type=mime_type,
            modified_time=meta.get("modifiedTime", ""),
            content=buf.getvalue(),
            folder_path=meta.get("folder_path", ""),
            source="gdrive",
        )

    def _list_mock_files(self) -> list[dict]:
        if not os.path.isdir(self.mock_dir):
            return []
        items: list[dict] = []
        for root, dirs, files in os.walk(self.mock_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            rel_dir = os.path.relpath(root, self.mock_dir)
            folder_path = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")

            for name in sorted(files):
                if name.startswith("."):
                    continue
                ext = os.path.splitext(name)[1].lower()
                mime = EXT_TO_MIME.get(ext)
                if not mime:
                    continue
                path = os.path.join(root, name)
                stat = os.stat(path)
                mod = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
                rel_key = f"{folder_path}/{name}" if folder_path else name
                doc_id = hashlib.md5(rel_key.encode("utf-8")).hexdigest()[:12]
                items.append(
                    {
                        "id": doc_id,
                        "name": name,
                        "mimeType": mime,
                        "modifiedTime": mod,
                        "folder_path": folder_path,
                        "_path": path,
                    }
                )
        return items

    def _download_mock_file(self, meta: dict) -> DriveFile:
        path = meta["_path"]
        with open(path, "rb") as f:
            content = f.read()
        return DriveFile(
            doc_id=meta["id"],
            file_name=meta["name"],
            mime_type=meta["mimeType"],
            modified_time=meta.get("modifiedTime", ""),
            content=content,
            folder_path=meta.get("folder_path", ""),
            source="gdrive",
        )
