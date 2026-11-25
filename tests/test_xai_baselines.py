"""§6 baselines: the image-independent mean mask of the B gate."""

import numpy as np
import pytest

from ptx3.xai.baselines import mean_mask


def test_mean_mask_is_the_pixelwise_mean():
    first = np.zeros((4, 4), dtype=np.uint8)
    first[0, :] = 255
    second = np.zeros((4, 4), dtype=np.uint8)
    second[:, 0] = 1
    result = mean_mask([first, second])
    assert result.shape == (4, 4)
    assert result.dtype == np.float32
    assert float(result.min()) >= 0.0
    assert float(result.max()) <= 1.0
    assert float(result[0, 0]) == pytest.approx(1.0)
    assert float(result[0, 1]) == pytest.approx(0.5)
    assert float(result[1, 1]) == pytest.approx(0.0)


def test_mean_mask_keeps_the_reference_grid():
    masks = [np.ones((1024, 1024), dtype=np.uint8) for _ in range(3)]
    result = mean_mask(masks)
    assert result.shape == (1024, 1024)
    np.testing.assert_allclose(result, np.ones((1024, 1024)), atol=0.0)


def test_mean_mask_rejects_bad_inputs():
    with pytest.raises(ValueError):
        mean_mask([])
    with pytest.raises(ValueError):
        mean_mask([np.zeros((4, 4)), np.zeros((5, 5))])
    with pytest.raises(ValueError):
        mean_mask([np.zeros((4, 4, 1))])
