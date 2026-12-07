import sys
from unittest import mock

import nibabel as nib
import numpy as np
import pytest

# main.py builds flywheel.GearContext() at import time; stub the Flywheel packages.
for name in ("flywheel", "flywheel_gear_toolkit", "fw_core_client"):
    sys.modules.setdefault(name, mock.MagicMock())

from fw_gear_functions.main import process


def test_fractional_intensities_are_not_rounded(tmp_path):
    image = np.zeros((2, 2, 3))
    seg = np.zeros((2, 2, 3))
    image[0, 0, :3] = [0.2, 0.4, 0.6]
    seg[0, 0, :3] = 1
    image_path, seg_path = tmp_path / "image.nii.gz", tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(image, np.eye(4)), image_path)
    nib.save(nib.Nifti1Image(seg, np.eye(4)), seg_path)

    stats = process(image_path, seg_path)["info"]["TumorSegIntensity"]

    assert stats["enhancing_mean"] == pytest.approx(0.4)
    assert stats["enhancing_median"] == pytest.approx(0.4)
