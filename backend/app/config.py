from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    database_path: Path
    quality_artifact_path: Path
    defect_artifact_path: Path
    max_upload_bytes: int
    max_image_pixels: int
    cors_origin: str


def get_settings() -> Settings:
    return Settings(
        database_path=Path(os.getenv("DATABASE_PATH", "data/analyses.sqlite3")),
        quality_artifact_path=Path(os.getenv("QUALITY_ARTIFACT_PATH", "ml/artifacts/quality.joblib")),
        defect_artifact_path=Path(os.getenv("DEFECT_ARTIFACT_PATH", "ml/artifacts/defect.joblib")),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", "10485760")),
        max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "40000000")),
        cors_origin=os.getenv("CORS_ORIGIN", "http://localhost:5173"),
    )
