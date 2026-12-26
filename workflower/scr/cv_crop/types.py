"""Immutable detector observations; normalized boxes never become crop boxes."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Literal


@dataclass(frozen=True)
class PanelDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    label: str | None = None
    kind: Literal['main', 'inset'] = 'main'
    parent_index: int | None = None

    def __post_init__(self):
        box = tuple(float(v) for v in self.bbox)
        if len(box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in box):
            raise ValueError('detection_bbox_requires_finite_normalized_xyxy')
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError('detection_bbox_requires_positive_area')
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('detection_confidence_out_of_range')
        if self.kind not in {'main', 'inset'}:
            raise ValueError('unknown_panel_kind')
        if self.kind == 'main' and self.parent_index is not None:
            raise ValueError('main_panel_cannot_have_parent')
        if self.parent_index is not None and (isinstance(self.parent_index, bool) or not isinstance(self.parent_index, int) or self.parent_index < 0):
            raise ValueError('invalid_parent_index')
        if self.label is not None and (not isinstance(self.label, str) or not self.label.strip()):
            raise ValueError('invalid_panel_label')
        object.__setattr__(self, 'bbox', box)


def pixel_box(box, size):
    """Convert normalized edge coordinates to enclosing integer half-open pixels."""
    w, h = size
    return (max(0, math.floor(box[0] * w)), max(0, math.floor(box[1] * h)),
            min(w, math.ceil(box[2] * w)), min(h, math.ceil(box[3] * h)))


def overlap_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    intersection = overlap_area(a, b)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union else 0.0
