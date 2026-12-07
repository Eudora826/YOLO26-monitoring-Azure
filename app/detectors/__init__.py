"""Object detection: one interface, one place that picks the implementation."""

from app.detectors.base import Detector, class_ids_for

__all__ = ["Detector", "class_ids_for", "create_detector"]


def create_detector(model_path: str) -> Detector:
    """Load the model; the file extension picks the backend. Slow, so callers
    keep the result."""
    # Imported here so that each backend's libraries load only when used.
    if model_path.lower().endswith(".onnx"):
        from app.detectors.onnx_yolo import OnnxDetector

        return OnnxDetector(model_path)

    from app.detectors.ultralytics_yolo import UltralyticsDetector

    return UltralyticsDetector(model_path)
