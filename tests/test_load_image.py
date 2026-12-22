import numpy as np
from PIL import Image

from kwave.utils.io import load_image


def test_load_image_16bit_grayscale(tmp_path):
    path = tmp_path / "source16.png"
    Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(path)

    img = load_image(path)
    expected = np.array([[255.0, 127.0, 0.0]])
    expected = expected * (1 / expected.max())
    assert np.array_equal(img, expected)
