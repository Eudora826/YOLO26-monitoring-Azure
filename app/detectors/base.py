"""The detector interface every model backend implements.

Callers deal in images and plain dicts, never in model-library objects, so
the backend can change (PyTorch, ONNX Runtime) without any change to the
code that uses it.
"""

import hashlib
import os
from typing import Dict, List, Optional, Protocol, Tuple, Union

import numpy as np
from PIL import Image

# An RGB PIL image (uploads) or a BGR numpy array (OpenCV video frames).
ImageInput = Union[Image.Image, np.ndarray]


class Detector(Protocol):
    """Structural interface: any class with these members is a Detector.

    A Protocol rather than an ABC, like app.storage.Storage, so a test double
    needs no base class; the shared contract tests in tests/test_detector.py
    check every implementation.
    """

    model_name: str  # label for humans, e.g. the weights file name
    sha256: str  # first 12 hex chars of the weights hash, or "unknown"
    runtime: str  # library that runs the model, with its version
    device: str
    uses_iou: bool  # False when the model needs no NMS and ignores iou

    @property
    def names(self) -> Dict[int, str]:
        """Class id -> class name."""
        ...

    def predict(
        self,
        image: ImageInput,
        conf: float = 0.25,
        iou: float = 0.45,
        classes: Optional[List[int]] = None,
        max_det: int = 100,
    ) -> Tuple[List[dict], float]:
        """Run detection. Returns (detections, inference_time_ms).

        Each detection is {"class": name, "confidence": float,
        "bbox": [x1, y1, x2, y2]}, in pixels of the input image.
        """
        ...


def class_ids_for(detector: Detector, class_names: List[str]) -> List[int]:
    """Map class names to class ids. Raises ValueError on unknown names.

    A function, not an interface method: it is the same for every backend.
    """
    by_name = {name: cls_id for cls_id, name in detector.names.items()}
    unknown = [n for n in class_names if n not in by_name]
    if unknown:
        raise ValueError(
            "unknown class name(s): {}".format(", ".join(sorted(unknown)))
        )
    return [by_name[n] for n in class_names]


def file_sha256(path: str, length: int = 12) -> str:
    """Short SHA-256 of a weights file, or "unknown" if it is not on disk."""
    if not os.path.isfile(path):
        return "unknown"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]
