"""Check that the service's OnnxDetector agrees with ultralytics.

compare_onnx.py checks the exported file; this checks our own image
preparation and box mapping on top of it. Run from the repo root:
    .venv-export/Scripts/python tools/compare_detector.py [image ...]
"""

import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Also sets YOLO_AUTOINSTALL, so it must come before ultralytics.
from compare_onnx import CONF, DEFAULT_IMAGES, compare, detect  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from app.detectors.onnx_yolo import OnnxDetector  # noqa: E402

MODEL = "yolo26n.onnx"


def main() -> None:
    images = sys.argv[1:] or DEFAULT_IMAGES
    for path in [MODEL, *images]:
        if not Path(path).is_file():
            sys.exit("{} not found".format(path))

    reference, ours = YOLO(MODEL, task="detect"), OnnxDetector(MODEL)
    total, failed = 0, False
    for image in images:
        expected = detect(reference, image)
        total += len(expected)
        # Both input types the service uses: uploads (PIL) and video frames.
        with Image.open(image) as img:
            inputs = {"PIL": img.convert("RGB"), "OpenCV": cv2.imread(image)}
        for kind, data in inputs.items():
            found = [(d["class"], d["confidence"], d["bbox"])
                     for d in ours.predict(data, conf=CONF)[0]]
            problems = compare(expected, found)
            print("{} ({}): ultralytics {}, OnnxDetector {}".format(
                image, kind, len(expected), len(found)))
            for problem in problems:
                failed = True
                print("  DIFFERENT - " + problem)

    if total == 0:
        sys.exit("FAILED: nothing was detected, so nothing was compared")
    if failed:
        sys.exit("FAILED: the results differ")
    print("OK: the results agree")


if __name__ == "__main__":
    main()
