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


def test_load_image_bigendian_16bit_tiff(tmp_path):
    """Regression test: big-endian 16-bit TIFFs must match little-endian ones."""
    data = np.array([[0, 1000, 20000, 40000, 65535], [300, 5000, 25000, 45000, 60000]], dtype=np.uint16)

    be_path = tmp_path / "be.tiff"
    be_data = data.astype(">u2")
    Image.fromarray(be_data).save(be_path)

    le_path = tmp_path / "le.tiff"
    le_data = data.astype("<u2")
    Image.fromarray(le_data).save(le_path)

    # Verify test fixture: file is actually big-endian
    with open(be_path, "rb") as f:
        assert f.read(2) == b"MM", "TIFF header should indicate big-endian"
    be_im = Image.open(be_path)
    assert be_im.mode == "I;16B", "Pillow mode should be I;16B for big-endian"
    assert np.asarray(be_im).dtype.byteorder == ">", "numpy dtype should be big-endian"

    be_result = load_image(be_path)
    le_result = load_image(le_path)
    assert np.allclose(be_result, le_result), "big-endian and little-endian results should match"
