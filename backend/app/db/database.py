from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize(path: Path) -> None:
    with connect(path) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                quality_score REAL NOT NULL,
                quality_label TEXT NOT NULL,
                issues_json TEXT NOT NULL,
                image_stats_json TEXT NOT NULL,
                defect_json TEXT NOT NULL,
                model_version TEXT NOT NULL,
                defect_model_version TEXT NOT NULL
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS analyses_created_at ON analyses(created_at DESC)")
