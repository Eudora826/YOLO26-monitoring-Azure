"""Export yolo26n.pt to ONNX with fixed settings.

Run from the repo root in the export environment (requirements-export.txt):
    .venv-export/Scripts/python tools/export_onnx.py
"""

import hashlib
import os
import sys
from pathlib import Path

# Fail on a missing package instead of installing one mid-run. Must be set
# before ultralytics is imported.
os.environ["YOLO_AUTOINSTALL"] = "false"

import onnx  # noqa: E402
from ultralytics import YOLO  # noqa: E402

WEIGHTS = Path("yolo26n.pt")
# From https://github.com/ultralytics/assets/releases/tag/v8.4.0
WEIGHTS_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"

IMAGE_SIZE = 640
OPSET = 17
EXPECTED_INPUT = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
# Up to 300 boxes, each x1, y1, x2, y2, score, class. This shape shows that
# the one-to-one head was exported; the one-to-many head gives [1, 84, 8400].
EXPECTED_OUTPUT = [1, 300, 6]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape(value) -> list:
    return [d.dim_value for d in value.type.tensor_type.shape.dim]


def main() -> None:
    # Checked before loading: ultralytics downloads a missing file by itself,
    # and loading a .pt file can run code.
    if not WEIGHTS.is_file():
        sys.exit("{} not found; download it first".format(WEIGHTS))
    if sha256(WEIGHTS) != WEIGHTS_SHA256:
        sys.exit("{} has an unexpected SHA-256".format(WEIGHTS))

    # nms=False selects the one-to-one head, which needs no NMS. The default
    # (None) exports the one-to-many head and expects NMS to run afterwards.
    output = Path(YOLO(str(WEIGHTS)).export(
        format="onnx", imgsz=IMAGE_SIZE, opset=OPSET, dynamic=False,
        simplify=True, nms=False, device="cpu",
    ))

    model = onnx.load(str(output))
    onnx.checker.check_model(model)
    inputs, outputs = shape(model.graph.input[0]), shape(model.graph.output[0])
    if inputs != EXPECTED_INPUT or outputs != EXPECTED_OUTPUT:
        sys.exit("unexpected shapes: input {}, output {}".format(inputs, outputs))

    print("file:   {}".format(output))
    print("size:   {} bytes".format(output.stat().st_size))
    print("input:  {}".format(inputs))
    print("output: {}".format(outputs))
    # Exporting again gives another hash: ultralytics stores the date inside.
    print("sha256: {}".format(sha256(output)))


if __name__ == "__main__":
    main()
