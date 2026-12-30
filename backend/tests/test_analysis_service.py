from PIL import Image

from app.services.analysis_service import analyze


class Quality:
    version = "quality-test"
    acceptable_boundary = 70

    def predict(self, _):
        return [0] * 5, [], {"width": 10, "height": 10}

    def score(self, *_):
        return 90.0


class Defect:
    version = "defect-test"

    def predict(self, _):
        return {"status": "detected", "type": "visual_defect", "confidence": 0.8,
                "heatmap": "data:image/png;base64,AAAA"}


def test_detected_defect_changes_score_and_label():
    result = analyze(Image.new("RGB", (10, 10)), "photo.png", "image/png", Quality(), Defect())
    assert result["quality_score"] == 70.0
    assert result["quality_label"] == "POTENTIALLY_DEFECTIVE"
    assert result["defect"]["heatmap"].startswith("data:image/png;base64,")
