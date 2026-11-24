from __future__ import annotations

import numpy as np
import pytest

from medvlm.dicom import DicomUnavailableError, apply_window, is_dicom, read_dicom


def test_is_dicom_magic():
    assert is_dicom(b"\x00" * 128 + b"DICM" + b"\x00" * 16)
    assert not is_dicom(b"\x00" * 64)
    assert not is_dicom(b"JPEG" + b"\x00" * 200)


def test_apply_window_clips_to_uint8():
    pixels = np.array([[-1000, -600, 0, 400, 2000]], dtype=np.int16)
    result = apply_window(pixels, center=0, width=400)
    assert result.dtype == np.uint8
    assert result[0, 0] == 0
    assert result[0, -1] == 255


def test_apply_window_zero_width_returns_zeros():
    assert apply_window(np.array([[1, 2, 3]], dtype=np.int16), center=0, width=0).sum() == 0


def test_read_dicom_requires_pydicom(tmp_path):
    import importlib.util

    if importlib.util.find_spec("pydicom") is None:
        with pytest.raises(DicomUnavailableError):
            read_dicom(tmp_path / "x.dcm")
    else:
        with pytest.raises(FileNotFoundError):
            read_dicom(tmp_path / "x.dcm")
