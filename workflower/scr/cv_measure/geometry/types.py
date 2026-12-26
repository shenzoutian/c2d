"""Mask geometry types.

Mask geometry reads ONLY the probability mask, the binary mask and target
metadata — never the original RGB for recognition (colour / series
ownership / same-colour classification are forbidden here, §23).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class MaskGeometryResult:
    """Unified geometry output for one segmenter target (hebing.md §59)."""

    target_id: str
    series_id: str
    element_type: str
    mask_confidence: float
    geometry_kind: str  # "curve_trace" | "scatter_instances" | "bar_rectangles" | "empty"
    source_points_px: list[tuple[float, float]] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    source_segments_px: list[list[tuple[float, float]]] = field(default_factory=list)


@dataclass(frozen=True)
class BarRectangle:
    """One measured bar rectangle in source pixels."""

    left: float
    right: float
    top: float
    bottom: float
    area: int

