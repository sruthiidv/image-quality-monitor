from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
from PIL import Image

from .features import FEATURE_NAMES, FEATURE_VERSION, OUTPUTS, aggregate_scores, extract_quality_features


class QualityModel:
    def __init__(self, artifact_path: Path):
        artifact = joblib.load(artifact_path)
        metadata = artifact["metadata"]
        if metadata["feature_version"] != FEATURE_VERSION or tuple(metadata["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Quality artifact feature schema does not match runtime")
        if tuple(metadata["outputs"]) != OUTPUTS:
            raise ValueError("Quality artifact outputs do not match runtime")
        self.estimators = artifact["estimators"]
        self.thresholds = np.asarray(metadata["thresholds"], dtype=float)
        self.severity_cutoffs = np.asarray(metadata["severity_cutoffs"], dtype=float)
        self.weights = np.asarray(metadata["weights"], dtype=float)
        if any(len(x) != len(OUTPUTS) for x in (self.estimators, self.thresholds, self.severity_cutoffs, self.weights)):
            raise ValueError("Quality artifact metadata has invalid length")
        self.version = metadata["model_version"]
        self.acceptable_boundary = float(metadata["acceptable_boundary"])

    def predict(self, image: Image.Image) -> tuple[np.ndarray, list[dict], dict]:
        features, stats = extract_quality_features(image)
        patch_scores = np.column_stack([
            estimator.predict_proba(features)[:, list(estimator.classes_).index(1)]
            if 1 in estimator.classes_ else np.zeros(len(features), dtype=float)
            for estimator in self.estimators
        ])
        scores = aggregate_scores(patch_scores)
        issues = []
        for index, name in enumerate(OUTPUTS):
            if scores[index] < self.thresholds[index]:
                continue
            severity = ("low" if scores[index] < self.severity_cutoffs[index][0]
                        else "medium" if scores[index] < self.severity_cutoffs[index][1] else "high")
            issues.append({"type": name, "severity": severity, "confidence": round(float(scores[index]), 4)})
        return scores, issues, stats

    def score(self, scores: np.ndarray, issues: list[dict]) -> float:
        issue_names = {issue["type"] for issue in issues}
        penalty = sum(float(self.weights[i]) * float(scores[i]) for i, name in enumerate(OUTPUTS) if name in issue_names)
        return round(float(np.clip(100 - penalty, 0, 100)), 1)
