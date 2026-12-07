"""A Detector that loads no model and returns fixed results.

Lives in tests/, not app/, so the service can never serve made-up detections.
"""

import time
from typing import Dict, List, Optional, Tuple

# (class id, confidence, bbox), highest confidence first
_RESULTS = [
    (15, 0.95, [10.0, 10.0, 50.0, 50.0]),
    (0, 0.60, [5.0, 5.0, 30.0, 40.0]),
    (15, 0.30, [20.0, 20.0, 60.0, 60.0]),
    (0, 0.10, [1.0, 1.0, 8.0, 8.0]),
]


class FakeDetector:
    model_name = "fake-model"
    sha256 = "0123456789ab"
    runtime = "fake 1.0"
    device = "cpu"
    uses_iou = True

    def __init__(self, model_path: str = ""):
        self.calls: List[dict] = []  # arguments of every predict() call

    @property
    def names(self) -> Dict[int, str]:
        return {0: "person", 15: "cat", 16: "dog"}

    def predict(
        self,
        image,
        conf: float = 0.25,
        iou: float = 0.45,
        classes: Optional[List[int]] = None,
        max_det: int = 100,
    ) -> Tuple[List[dict], float]:
        self.calls.append(
            {"conf": conf, "iou": iou, "classes": classes, "max_det": max_det}
        )
        kept = [
            {"class": self.names[cls_id], "confidence": score, "bbox": list(bbox)}
            for cls_id, score, bbox in _RESULTS
            if score >= conf and (classes is None or cls_id in classes)
        ]
        return kept[:max_det], 1.0


class SlowLoadingDetector(FakeDetector):
    """Takes measurable time to build, like a real model."""

    def __init__(self, model_path: str = ""):
        super().__init__(model_path)
        time.sleep(0.02)
