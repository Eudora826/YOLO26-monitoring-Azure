"""The contract every Detector must meet, run against each implementation.

The real model is skipped when its weights are not on disk. The check comes
before loading because ultralytics would otherwise download them.
"""

from pathlib import Path

import cv2
import pytest
from PIL import Image

from app.detectors import class_ids_for, create_detector
from tests.fake_detector import FakeDetector

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = {"ultralytics": ROOT / "yolov8n.pt", "onnx": ROOT / "yolo26n.onnx"}


@pytest.fixture(scope="module", params=["fake", "ultralytics", "onnx"])
def detector(request):
    if request.param == "fake":
        return FakeDetector()
    weights = WEIGHTS[request.param]
    if not weights.is_file():
        pytest.skip("{} is not on disk".format(weights.name))
    if request.param == "ultralytics":
        pytest.importorskip("ultralytics")
    return create_detector(str(weights))


@pytest.fixture(scope="module")
def image():
    with Image.open(ROOT / "cat.jpg") as img:
        return img.convert("RGB")


def test_metadata(detector):
    for value in (detector.model_name, detector.sha256,
                  detector.runtime, detector.device):
        assert isinstance(value, str) and value
    assert isinstance(detector.uses_iou, bool)
    assert "cat" in detector.names.values()


def test_detection_format(detector, image):
    detections, elapsed_ms = detector.predict(image)
    assert elapsed_ms > 0
    assert "cat" in [d["class"] for d in detections]
    for det in detections:
        assert set(det) == {"class", "confidence", "bbox"}
        assert det["class"] in detector.names.values()
        assert 0.25 <= det["confidence"] <= 1.0
        x1, y1, x2, y2 = det["bbox"]
        assert x1 < x2 and y1 < y2


def test_accepts_bgr_array(detector):
    detections, _ = detector.predict(cv2.imread(str(ROOT / "cat.jpg")))
    assert "cat" in [d["class"] for d in detections]


def test_conf_filter(detector, image):
    detections, _ = detector.predict(image, conf=0.5)
    assert all(d["confidence"] >= 0.5 for d in detections)
    assert detector.predict(image, conf=1.0)[0] == []


def test_class_filter(detector, image):
    cat = class_ids_for(detector, ["cat"])
    detections, _ = detector.predict(image, classes=cat)
    assert {d["class"] for d in detections} == {"cat"}


def test_max_det(detector, image):
    detections, _ = detector.predict(image, conf=0.01, max_det=1)
    assert len(detections) == 1


def test_unknown_class_name(detector):
    with pytest.raises(ValueError, match="dragon"):
        class_ids_for(detector, ["cat", "dragon"])
