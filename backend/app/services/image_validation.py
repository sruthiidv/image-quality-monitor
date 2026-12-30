from __future__ import annotations

from io import BytesIO
import re

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings

SUPPORTED = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


class AnalysisError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def safe_filename(raw: str | None) -> str:
    name = (raw or "upload").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w. -]", "_", name, flags=re.UNICODE).strip(" .")
    return name[:120] or "upload"


async def validate_image(upload: UploadFile, settings: Settings) -> tuple[Image.Image, str, str]:
    data = await upload.read(settings.max_upload_bytes + 1)
    if not data:
        raise AnalysisError(400, "empty_upload", "The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise AnalysisError(413, "file_too_large", "The uploaded file exceeds the configured byte limit.")
    try:
        with Image.open(BytesIO(data)) as source:
            image_format = source.format
            if image_format not in SUPPORTED:
                raise AnalysisError(400, "unsupported_image", "Use a JPEG, PNG, or WebP image.")
            width, height = source.size
            if width * height > settings.max_image_pixels:
                raise AnalysisError(413, "image_dimensions_too_large", "The decoded image exceeds the pixel limit.")
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except AnalysisError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise AnalysisError(400, "image_decode_failed", "The uploaded file could not be decoded as a supported image.") from exc
    return image, SUPPORTED[image_format], safe_filename(upload.filename)
