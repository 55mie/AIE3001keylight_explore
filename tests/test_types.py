import numpy as np
import pytest

from keylight.types import RGBDFrame


def test_rgbd_frame_validates_matching_shapes():
    frame = RGBDFrame(np.zeros((10, 12, 3), np.uint8), np.ones((10, 12), np.float32), 1)
    frame.validate()


def test_rgbd_frame_rejects_depth_shape_mismatch():
    frame = RGBDFrame(np.zeros((10, 12, 3), np.uint8), np.ones((8, 12), np.float32), 1)
    with pytest.raises(ValueError):
        frame.validate()
