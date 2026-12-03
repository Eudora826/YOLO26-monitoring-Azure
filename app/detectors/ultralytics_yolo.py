import hashlib
import os
import time
from typing import Dict, List, Optional, Tuple

import ultralytics
from ultralytics import YOLO


class UltralyticsDetector:
    """YOLOv8 on PyTorch, through the ultralytics package."""

    def __init__(self, model_path: str = "yolov8n.pt"):
        # yolov8n is the smallest model; weights download on first use.
        self.model_name = os.path.basename(model_path)
        self.runtime_version = ultralytics.__version__
        self.model = YOLO(model_path)
        # A file name is only a label: the same name can hold different
        # weights after a re-export. The content hash identifies them.
        self.sha256 = _file_sha256(model_path)
        self.device = str(self.model.device or "cpu")

    @property
    def names(self) -> Dict[int, str]:
        return self.model.names

    def predict(
        self,
        image,  # PIL.Image or BGR numpy array, both accepted by ultralytics
        conf: float = 0.25,
        iou: float = 0.45,
        classes: Optional[List[int]] = None,
        max_det: int = 100,
    ) -> Tuple[List[dict], float]:
        """Run detection. Returns (detections, inference_time_ms)."""
        t0 = time.perf_counter()
        results = self.model.predict(
            image, conf=conf, iou=iou, classes=classes, max_det=max_det,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append({
                    "class": self.names[int(box.cls)],
                    "confidence": round(float(box.conf), 4),
                    "bbox": [round(float(x), 2) for x in box.xyxy[0]],
                })
        return detections, elapsed_ms


def _file_sha256(path: str, length: int = 12) -> str:
    """Short SHA-256 of a weights file, or "unknown" if it is not on disk."""
    if not os.path.isfile(path):
        return "unknown"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]
