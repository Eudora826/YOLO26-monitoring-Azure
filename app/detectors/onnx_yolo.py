"""YOLO26 on ONNX Runtime, without PyTorch or ultralytics.

The model is exported by tools/export_onnx.py. Preparing the image and
mapping boxes back are done here, the same way ultralytics does them;
tools/compare_detector.py checks that the results agree.
"""

import ast
import os
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from app.detectors.base import ImageInput, file_sha256

PAD_VALUE = 114  # the gray that YOLO models are trained with


class Letterbox(NamedTuple):
    """How an image was scaled and padded, needed to map boxes back."""

    gain_x: float
    gain_y: float
    left: int
    top: int


class OnnxDetector:
    uses_iou = False  # the model gives one box per object, so there is no NMS

    def __init__(self, model_path: str):
        self.model_name = os.path.basename(model_path)
        self.runtime = "onnxruntime " + ort.__version__
        self.device = "cpu"
        self._session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.sha256 = file_sha256(model_path)

        model_input = self._session.get_inputs()[0]
        output_shape = self._session.get_outputs()[0].shape
        # A model that still needs NMS has another output shape. Its numbers
        # would be misread as boxes, so refuse to load it.
        if len(output_shape) != 3 or output_shape[2] != 6:
            raise ValueError(
                "{} must have output [1, N, 6], got {}".format(model_path, output_shape)
            )
        self._input_name = model_input.name
        self._size: int = model_input.shape[2]
        metadata = self._session.get_modelmeta().custom_metadata_map
        self._names: Dict[int, str] = ast.literal_eval(metadata["names"])

    @property
    def names(self) -> Dict[int, str]:
        return self._names

    def predict(
        self,
        image: ImageInput,
        conf: float = 0.25,
        iou: float = 0.45,  # accepted but unused, see uses_iou
        classes: Optional[List[int]] = None,
        max_det: int = 100,
    ) -> Tuple[List[dict], float]:
        t0 = time.perf_counter()
        rgb = to_rgb(image)
        tensor, box = preprocess(rgb, self._size)
        rows = self._session.run(None, {self._input_name: tensor})[0][0]
        rows = select(rows, conf, classes, max_det)
        boxes = to_image_coords(rows[:, :4], box, rgb.shape[:2])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections = [
            {
                "class": self._names[int(row[5])],
                "confidence": round(float(row[4]), 4),
                "bbox": [round(float(v), 2) for v in xyxy],
            }
            for row, xyxy in zip(rows, boxes, strict=True)
        ]
        return detections, elapsed_ms


def to_rgb(image: ImageInput) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess(rgb: np.ndarray, size: int) -> Tuple[np.ndarray, Letterbox]:
    """Scale to fit a size x size square, pad with gray, return the model input."""
    height, width = rgb.shape[:2]
    ratio = min(size / height, size / width)
    # max(): a very thin image would otherwise round down to 0 pixels.
    new_w, new_h = max(round(width * ratio), 1), max(round(height * ratio), 1)
    if (new_w, new_h) != (width, height):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    left = round((size - new_w) / 2 - 0.1)
    top = round((size - new_h) / 2 - 0.1)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = rgb

    # HWC bytes -> NCHW floats in 0..1
    tensor = canvas.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0
    return tensor, Letterbox(new_w / width, new_h / height, left, top)


def select(rows: np.ndarray, conf: float, classes: Optional[List[int]],
           max_det: int) -> np.ndarray:
    """Keep the best max_det rows that pass the filters, best score first."""
    keep = rows[:, 4] >= conf
    if classes is not None:
        keep &= np.isin(rows[:, 5].astype(int), classes)
    rows = rows[keep]
    return rows[np.argsort(-rows[:, 4], kind="stable")][:max_det]


def to_image_coords(boxes: np.ndarray, box: Letterbox,
                    image_shape: Tuple[int, int]) -> np.ndarray:
    """Undo the letterbox and clip the boxes to the image."""
    height, width = image_shape
    result = boxes.copy()
    result[:, [0, 2]] = ((result[:, [0, 2]] - box.left) / box.gain_x).clip(0, width)
    result[:, [1, 3]] = ((result[:, [1, 3]] - box.top) / box.gain_y).clip(0, height)
    return result
