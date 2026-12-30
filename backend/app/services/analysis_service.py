from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from PIL import Image

from app.ml.quality_model import QualityModel
from app.ml.defect_model import DefectModel


def analyze(image: Image.Image, filename: str, content_type: str, quality: QualityModel, defect: DefectModel) -> dict:
    scores, issues, stats = quality.predict(image)
    defect_result = defect.predict(image)
    score = quality.score(scores, issues)
    if defect_result["status"] == "detected":
        score = round(max(0.0, score - 20.0), 1)
        label = "POTENTIALLY_DEFECTIVE"
    elif issues or score < quality.acceptable_boundary:
        label = "DEGRADED"
    else:
        label = "ACCEPTABLE"
    return {
        "id": str(uuid4()), "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "original_filename": filename, "content_type": content_type,
        "quality_score": score, "quality_label": label, "issues": issues,
        "image_stats": stats, "defect": defect_result,
        "model_version": quality.version, "defect_model_version": defect.version,
    }
