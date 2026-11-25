"""Constant baseline maps for the B gate (protocol §9.6).

The B gate asks whether a method beats an image-independent map. The reference is the
mean of the SIIM development-set positive masks on the 1024x1024 annotation grid; because
it is not tied to any image, it is moved to each image's GT grid with ``full_extent`` and
scored with the same localization metrics as a real CAM.
"""

from typing import Sequence

import numpy as np


def mean_mask(siim_dev_positive_masks: Sequence[np.ndarray]) -> np.ndarray:
    """Pixel-wise mean of the dev-set masks, float32 in ``[0, 1]`` on the 1024^2 grid."""
    arrays = [np.asarray(mask) for mask in siim_dev_positive_masks]
    if not arrays:
        raise ValueError("mean_mask needs at least one mask")
    shape = arrays[0].shape
    if len(shape) != 2:
        raise ValueError(f"masks must be 2-D, got shape {shape}")
    for mask in arrays:
        if mask.shape != shape:
            raise ValueError(
                f"all masks must share one reference grid, got "
                f"{sorted({array.shape for array in arrays})}"
            )
    stack = np.stack([(mask > 0).astype(np.float64) for mask in arrays], axis=0)
    return stack.mean(axis=0).astype(np.float32)
