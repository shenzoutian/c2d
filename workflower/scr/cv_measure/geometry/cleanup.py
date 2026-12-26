#---------------------------------------------------------------------------
# 文件作用：确定性 mask 清理（小连通域去除）。
#---------------------------------------------------------------------------

"""Deterministic mask cleanup (hebing.md §25 step 1-2, §145).

Connected-component cleanup on the BINARY mask only; probability maps are
untouched.  This is measurement geometry, not recognition.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_COMPONENT_AREA = 8


def cleanup_components(
    binary_mask: np.ndarray,
    min_area: int = MIN_COMPONENT_AREA,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Remove speckle components.

    Returns (cleaned_mask, labels, kept_component_ids) where labels index
    into the ORIGINAL connected-component labelling.
    """
    mask = binary_mask.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    kept = [i for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    out = np.zeros_like(mask)
    for i in kept:
        out[labels == i] = 1
    return out, labels, kept
