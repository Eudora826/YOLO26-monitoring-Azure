"""The image and box arithmetic of OnnxDetector. Needs no model file."""

import numpy as np
import pytest

from app.detectors.onnx_yolo import preprocess, select, to_image_coords


@pytest.mark.parametrize("height, width", [
    (640, 640), (480, 640), (1080, 1920), (1920, 1080), (64, 64), (333, 777),
    (1, 5000), (5000, 1),
])
def test_boxes_survive_the_round_trip(height, width):
    tensor, box = preprocess(np.zeros((height, width, 3), np.uint8), 640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32

    original = np.array([[0, 0, width, height]], dtype=np.float32)
    scale = np.array([box.gain_x, box.gain_y] * 2, dtype=np.float32)
    offset = np.array([box.left, box.top] * 2, dtype=np.float32)
    restored = to_image_coords(original * scale + offset, box, (height, width))
    np.testing.assert_allclose(restored, original, rtol=1e-3, atol=0.05)


def test_padding_is_gray_and_image_is_centered():
    tensor, box = preprocess(np.full((320, 640, 3), 255, np.uint8), 640)
    assert (box.left, box.top) == (0, 160)
    assert tensor[0, 0, 0, 0] == pytest.approx(114 / 255)
    assert tensor[0, 0, 320, 320] == 1.0
    assert tensor[0, 0, 639, 0] == pytest.approx(114 / 255)


def test_channel_order_is_kept():
    red = np.zeros((640, 640, 3), np.uint8)
    red[..., 0] = 255
    tensor, _ = preprocess(red, 640)
    assert tensor[0, 0].min() == 1.0 and tensor[0, 1:].max() == 0.0


def test_boxes_are_clipped_to_the_image():
    _, box = preprocess(np.zeros((320, 640, 3), np.uint8), 640)
    clipped = to_image_coords(np.array([[-9, -9, 900, 900]], np.float32), box, (320, 640))
    assert clipped.tolist() == [[0, 0, 640, 320]]


def test_select_filters_sorts_and_limits():
    rows = np.array([
        [0, 0, 1, 1, 0.5, 15], [0, 0, 1, 1, 0.9, 0],
        [0, 0, 1, 1, 0.7, 15], [0, 0, 1, 1, 0.1, 15],
    ])
    assert select(rows, 0.25, None, 100)[:, 4].tolist() == [0.9, 0.7, 0.5]
    assert select(rows, 0.25, [15], 100)[:, 4].tolist() == [0.7, 0.5]
    assert select(rows, 0.25, None, 1)[:, 4].tolist() == [0.9]
    assert select(rows, 1.0, None, 100).shape == (0, 6)
