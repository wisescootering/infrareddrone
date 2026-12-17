"""Linear multispectral bands (config.LINEAR_BANDS): RawTherapee develops in sRGB, irdrone.process inverts
the curve and removes the SJCam black in linear light; the alignment image (Image.data) is unchanged."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import irdrone.process as process  # noqa: E402


# ------------------------------------------------------------------ the sRGB curve
def test_srgb_reference_values():
    np.testing.assert_allclose(process.srgb_to_linear(np.array([0., 0.04, 0.5, 1.])),
                               [0., 0.04 / 12.92, 0.21404, 1.], rtol=1e-4)


def test_srgb_round_trip():
    x = np.linspace(0, 1, 10001, dtype=np.float32)
    np.testing.assert_allclose(process.linear_to_srgb(process.srgb_to_linear(x)), x, atol=2e-6)


def test_srgb_to_linear_doubles_with_one_ev():
    """What RawTherapee does at -1 EV (half the light) is undone exactly: the linear ratio is 2."""
    light = np.linspace(0.05, 0.5, 100)
    encoded_0ev = process.linear_to_srgb(light)
    encoded_m1ev = process.linear_to_srgb(light / 2)
    np.testing.assert_allclose(encoded_0ev / encoded_m1ev, np.sqrt(2), atol=0.12)     # encoded: ~1.41, not 2
    np.testing.assert_allclose(process.srgb_to_linear(encoded_0ev) / process.srgb_to_linear(encoded_m1ev),
                               2, rtol=1e-3)


def test_sjcam_black_is_the_former_constant_in_linear_light():
    assert process.SJCAM_BLACK_ENCODED == np.float32(0.255)
    assert process.SJCAM_BLACK_LINEAR == pytest.approx(0.0529, abs=1e-4)


# ------------------------------------------------------------------ Image.lineardata
def _developed(monkeypatch, tmp_path, name, encoded, linear_bands):
    monkeypatch.setattr(config, "LINEAR_BANDS", linear_bands)
    monkeypatch.setattr(process, "load_dng", lambda path, template=None: (encoded.copy(), "proxy.tif"))
    path = tmp_path / name
    path.write_bytes(b"not a real dng")
    image = process.Image(str(path), shading_correction=False)
    return image.data, image.lineardata


@pytest.fixture
def encoded():
    rng = np.random.default_rng(0)
    return rng.uniform(0.3, 0.9, size=(20, 1000, 3)).astype(np.float32)


def test_dji_bands_are_linear_and_alignment_image_unchanged(monkeypatch, tmp_path, encoded):
    data_old, linear_old = _developed(monkeypatch, tmp_path, "VIS_0001.DNG", encoded, False)
    data_new, linear_new = _developed(monkeypatch, tmp_path, "VIS_0001.DNG", encoded, True)
    np.testing.assert_array_equal(data_new, data_old)
    np.testing.assert_allclose(linear_old, encoded)
    np.testing.assert_allclose(linear_new, process.srgb_to_linear(encoded), rtol=1e-6)
    assert linear_new.dtype == np.float32


def test_sjcam_black_removed_in_linear_light(monkeypatch, tmp_path, encoded):
    data_old, linear_old = _developed(monkeypatch, tmp_path, "NIR_0001.DNG", encoded, False)
    data_new, linear_new = _developed(monkeypatch, tmp_path, "NIR_0001.DNG", encoded, True)
    np.testing.assert_array_equal(data_new, data_old)
    np.testing.assert_allclose(linear_old, np.clip(encoded - 0.255, 0, 1), atol=1e-6)
    expected = np.clip(process.srgb_to_linear(encoded) - process.SJCAM_BLACK_LINEAR, 0, 1)
    np.testing.assert_allclose(linear_new, expected, atol=1e-6)


def test_sjcam_signal_proportional_to_light(monkeypatch, tmp_path):
    """Two scenes, one with twice the light above the black: the linear NIR values are in a ratio of 2."""
    signal = np.full((10, 1000, 3), 0.02, dtype=np.float32)
    black = process.SJCAM_BLACK_LINEAR
    once = process.linear_to_srgb(black + signal)
    twice = process.linear_to_srgb(black + 2 * signal)
    _, nir_once = _developed(monkeypatch, tmp_path, "NIR_0001.DNG", once, True)
    _, nir_twice = _developed(monkeypatch, tmp_path, "NIR_0002.DNG", twice, True)
    np.testing.assert_allclose(nir_twice / nir_once, 2, rtol=1e-3)
    _, old_once = _developed(monkeypatch, tmp_path, "NIR_0001.DNG", once, False)
    _, old_twice = _developed(monkeypatch, tmp_path, "NIR_0002.DNG", twice, False)
    assert (old_twice / old_once).mean() < 1.9     # the former correction: not proportional
