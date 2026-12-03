"""Object detection: one interface, one place that picks the implementation."""

from app.detectors.base import Detector, class_ids_for

__all__ = ["Detector", "class_ids_for", "create_detector"]


def create_detector(model_path: str) -> Detector:
    """Load the model. Slow, so callers keep the result."""
    # Imported here so that importing the app (tests included) does not load
    # PyTorch.
    from app.detectors.ultralytics_yolo import UltralyticsDetector

    return UltralyticsDetector(model_path)
