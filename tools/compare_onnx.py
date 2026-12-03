"""Check that yolo26n.onnx detects the same objects as yolo26n.pt.

Run from the repo root in the export environment, after export_onnx.py:
    .venv-export/Scripts/python tools/compare_onnx.py [image ...]

ultralytics prepares the image for both models, so this checks the export
only, not the preprocessing the service will do itself. Exits with 1 when
the results differ.
"""

import os
import sys
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"

from ultralytics import YOLO  # noqa: E402

MODELS = ("yolo26n.pt", "yolo26n.onnx")
DEFAULT_IMAGES = ["cat.jpg", "cat2.jpg"]
CONF = 0.25
MAX_SCORE_DIFF = 0.01
MAX_BOX_DIFF = 2.0  # pixels of the original image
DUPLICATE_IOU = 0.7


def detect(model, image: str) -> list:
    """Return [(class name, score, [x1, y1, x2, y2])], best score first."""
    # rect=False pads to 640x640 for both; the .pt model would otherwise get
    # a smaller input on images that are not square. nms=False makes the .pt
    # model use the one-to-one head, the one that was exported.
    result = model.predict(
        image, imgsz=640, conf=CONF, rect=False, nms=False, device="cpu",
        verbose=False,
    )[0]
    found = [
        (result.names[int(b.cls)], float(b.conf), b.xyxy[0].tolist())
        for b in result.boxes
    ]
    return sorted(found, key=lambda d: -d[1])


def iou(a: list, b: list) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def compare(expected: list, actual: list) -> list:
    """Return a list of differences; empty means the results agree."""
    problems = []
    left = list(actual)
    for name, score, box in expected:
        same_class = [d for d in left if d[0] == name]
        if not same_class:
            problems.append("missing: {} {:.3f}".format(name, score))
            continue
        match = max(same_class, key=lambda d: iou(box, d[2]))
        left.remove(match)
        score_diff = abs(score - match[1])
        box_diff = max(abs(p - q) for p, q in zip(box, match[2], strict=True))
        if score_diff > MAX_SCORE_DIFF or box_diff > MAX_BOX_DIFF:
            problems.append("{}: score differs by {:.4f}, box by {:.2f} px".format(
                name, score_diff, box_diff))
    problems += ["extra: {} {:.3f}".format(d[0], d[1]) for d in left]
    return problems


def duplicates(detections: list) -> int:
    """Pairs of same-class boxes that overlap a lot, possible duplicates."""
    return sum(
        1
        for i, a in enumerate(detections)
        for b in detections[i + 1:]
        if a[0] == b[0] and iou(a[2], b[2]) > DUPLICATE_IOU
    )


def main() -> None:
    images = sys.argv[1:] or DEFAULT_IMAGES
    for path in [*MODELS, *images]:
        if not Path(path).is_file():
            sys.exit("{} not found".format(path))

    pytorch, onnx = (YOLO(path, task="detect") for path in MODELS)
    total, failed = 0, False
    for image in images:
        expected, actual = detect(pytorch, image), detect(onnx, image)
        total += len(expected)
        print("{}: PyTorch {}, ONNX {}, possible duplicates {}".format(
            image, len(expected), len(actual), duplicates(actual)))
        for name, score, box in actual:
            print("  {} {:.3f} {}".format(name, score, [round(v, 1) for v in box]))
        for problem in compare(expected, actual):
            failed = True
            print("  DIFFERENT - " + problem)

    if total == 0:
        sys.exit("FAILED: nothing was detected, so nothing was compared")
    if failed:
        sys.exit("FAILED: the results differ")
    print("OK: the results agree")


if __name__ == "__main__":
    main()
