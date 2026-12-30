from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest

import app.main as main


class StubQuality:
    version = "test-quality"
    acceptable_boundary = 70

    def __init__(self, _):
        pass

    def predict(self, image):
        return [0, 0, 0, 0, 0], [], {"width": image.width, "height": image.height, "brightness_mean": 0.5}

    def score(self, *_):
        return 90.0


class StubDefect:
    version = "test-defect"

    def __init__(self, _):
        pass

    def predict(self, _):
        return {"status": "not_detected", "type": None, "confidence": 0.01, "heatmap": "data:image/png;base64,AAAA"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "analyses.sqlite3"))
    monkeypatch.setattr(main, "QualityModel", StubQuality)
    monkeypatch.setattr(main, "DefectModel", StubDefect)
    with TestClient(main.app) as client:
        yield client


def _png() -> bytes:
    data = BytesIO()
    Image.new("RGB", (40, 30), "navy").save(data, format="PNG")
    return data.getvalue()


def test_upload_history_detail_and_defect_result(client):
    assert client.get("/api/v1/health").status_code == 200
    response = client.post("/api/v1/analyses", files={"file": ("../../demo.png", _png(), "image/png")})
    assert response.status_code == 201
    item = response.json()
    assert item["quality_label"] == "ACCEPTABLE"
    assert item["quality_score"] == 90
    assert item["defect"]["status"] == "not_detected"
    assert item["defect"]["heatmap"].startswith("data:image/png;base64,")
    assert item["original_filename"] == "demo.png"
    assert client.get(f"/api/v1/analyses/{item['id']}").json() == item
    page = client.get("/api/v1/analyses").json()
    assert page["total"] == 1


def test_invalid_upload_does_not_persist(client):
    response = client.post("/api/v1/analyses", files={"file": ("bad.png", b"not an image", "image/png")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "image_decode_failed"
    assert client.get("/api/v1/analyses").json()["total"] == 0


def test_missing_required_artifacts_report_unready(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "analyses.sqlite3"))
    monkeypatch.setenv("QUALITY_ARTIFACT_PATH", str(tmp_path / "missing-quality.joblib"))
    monkeypatch.setenv("DEFECT_ARTIFACT_PATH", str(tmp_path / "missing-defect.joblib"))
    monkeypatch.setattr(main, "QualityModel", __import__("app.ml.quality_model", fromlist=["QualityModel"]).QualityModel)
    monkeypatch.setattr(main, "DefectModel", __import__("app.ml.defect_model", fromlist=["DefectModel"]).DefectModel)
    with TestClient(main.app) as client:
        assert client.get("/api/v1/health").status_code == 503
        response = client.post("/api/v1/analyses", files={"file": ("test.png", _png(), "image/png")})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "model_not_ready"
