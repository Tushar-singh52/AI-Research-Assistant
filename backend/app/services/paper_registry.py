"""
SQLite-backed paper registry.

Persists paper metadata across backend restarts while keeping the exact same
get/save/list_all/delete/all_ready_ids interface.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime

from app.core.config import get_settings
from app.models.schemas import Paper, PaperStatus

_lock = threading.Lock()
_DB_PATH = os.path.join(os.path.dirname(get_settings().VECTOR_STORE_DIR), "papers.db")


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS papers (
            paper_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            title TEXT,
            num_pages INTEGER NOT NULL DEFAULT 0,
            num_chunks INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            error TEXT
        )
        """
    )
    conn.commit()
    return conn


def _row_to_paper(row: sqlite3.Row) -> Paper:
    return Paper(
        paper_id=row["paper_id"],
        filename=row["filename"],
        title=row["title"],
        num_pages=row["num_pages"],
        num_chunks=row["num_chunks"],
        status=PaperStatus(row["status"]),
        uploaded_at=datetime.fromisoformat(row["uploaded_at"]),
        error=row["error"],
    )


def save(paper: Paper) -> None:
    with _lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO papers (paper_id, filename, title, num_pages, num_chunks, status, uploaded_at, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                filename=excluded.filename,
                title=excluded.title,
                num_pages=excluded.num_pages,
                num_chunks=excluded.num_chunks,
                status=excluded.status,
                uploaded_at=excluded.uploaded_at,
                error=excluded.error
            """,
            (
                paper.paper_id,
                paper.filename,
                paper.title,
                paper.num_pages,
                paper.num_chunks,
                paper.status.value if isinstance(paper.status, PaperStatus) else str(paper.status),
                paper.uploaded_at.isoformat(),
                paper.error,
            ),
        )
        conn.commit()


def get(paper_id: str) -> Paper | None:
    with _lock, _connect() as conn:
        row = conn.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
        return _row_to_paper(row) if row else None


def get_by_filename(filename: str) -> Paper | None:
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM papers WHERE filename = ? AND status = ? ORDER BY uploaded_at DESC LIMIT 1",
            (filename, PaperStatus.READY.value),
        ).fetchone()
        return _row_to_paper(row) if row else None


def list_all() -> list[Paper]:
    with _lock, _connect() as conn:
        rows = conn.execute("SELECT * FROM papers ORDER BY uploaded_at DESC").fetchall()
        return [_row_to_paper(r) for r in rows]


def delete(paper_id: str) -> None:
    with _lock, _connect() as conn:
        conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        conn.commit()


def all_ready_ids() -> list[str]:
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT paper_id FROM papers WHERE status = ?", (PaperStatus.READY.value,)
        ).fetchall()
        return [r["paper_id"] for r in rows]
