from __future__ import annotations

import json
from pathlib import Path
from .database import connect


def save(path: Path, record: dict) -> None:
    with connect(path) as db:
        db.execute("""
            INSERT INTO analyses (
                id, created_at, original_filename, content_type, width, height,
                quality_score, quality_label, issues_json, image_stats_json,
                defect_json, model_version, defect_model_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["id"], record["created_at"], record["original_filename"], record["content_type"],
            record["image_stats"]["width"], record["image_stats"]["height"],
            record["quality_score"], record["quality_label"], json.dumps(record["issues"]),
            json.dumps(record["image_stats"]), json.dumps(record["defect"]),
            record["model_version"], record["defect_model_version"],
        ))


def get(path: Path, analysis_id: str) -> dict | None:
    with connect(path) as db:
        row = db.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if row is None:
        return None
    result = dict(row)
    return {
        "id": result["id"], "created_at": result["created_at"],
        "original_filename": result["original_filename"], "content_type": result["content_type"],
        "quality_score": result["quality_score"], "quality_label": result["quality_label"],
        "issues": json.loads(result["issues_json"]), "image_stats": json.loads(result["image_stats_json"]),
        "defect": json.loads(result["defect_json"]), "model_version": result["model_version"],
        "defect_model_version": result["defect_model_version"],
    }


def list_recent(path: Path, limit: int, offset: int) -> dict:
    with connect(path) as db:
        total = int(db.execute("SELECT count(*) FROM analyses").fetchone()[0])
        rows = db.execute("""
            SELECT id, created_at, original_filename, quality_score, quality_label
            FROM analyses ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?
        """, (limit, offset)).fetchall()
    return {"items": [dict(row) for row in rows], "limit": limit, "offset": offset, "total": total}
