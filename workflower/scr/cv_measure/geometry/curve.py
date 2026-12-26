#---------------------------------------------------------------------------
# 文件作用：curve mask 到有序轨迹点的确定性测量（run 切分、跨列桥接、点线/竖直剖面/闭合回线支持、DP 简化）。
#---------------------------------------------------------------------------

"""Curve mask -> ordered trace points (hebing.md §27-§29).

Pipeline: cleanup (with coherent dotted-track rescue) -> dominant-axis detection
(horizontal y=f(x) or predominantly vertical x=g(y)) -> per-slice probability-weighted
runs -> ambiguous crossing-zone suppression -> smoothest-path Viterbi (slope-continuity
cost + probability reward) -> multi-path / closed-loop hysteresis extraction.

All measurements derive from the target mask and its probability map only.
"""

from __future__ import annotations

import math
import numpy as np

from .cleanup import cleanup_components
from .types import MaskGeometryResult

CURVE_MIN_COMPONENT_AREA = 8
CURVE_DOT_MIN_AREA = 2
CURVE_DOT_MAX_NN_PX = 40.0
CURVE_RUN_SPLIT_GAP = 2       # column pixels apart > this => separate runs
CURVE_GAP_BRIDGE_COLUMNS = 40  # interpolate dashes / suppressed zones
CURVE_DP_LAMBDA = 20.0        # curvature (slope-change) penalty
CURVE_DP_BETA = 2.0           # probability reward weight
CURVE_ZONE_MAX_COLUMNS = 40   # ambiguous zones longer than this stay in
CURVE_MULTI_RUN_FRACTION = 0.30  # above this the mask carries >1 curve
CURVE_MAX_PATHS = 3
CURVE_MIN_PATH_COLUMNS = 30
CURVE_PATH_ERASE_HALF = 3     # neighbourhood removed after extracting a path


def _rescue_dotted_components(
    binary_mask: np.ndarray,
    labels: np.ndarray,
    kept: list[int],
    component_areas: np.ndarray,
) -> tuple[list[int], bool]:
    """Rescue coherent periodic dot components (2 <= area < 8) when a curve is rendered as a dotted track."""
    raw_fg = int(np.count_nonzero(binary_mask))
    kept_fg = int(sum(int(component_areas[cid - 1]) for cid in kept)) if kept else 0
    if raw_fg < CURVE_MIN_COMPONENT_AREA or (kept and kept_fg >= 0.35 * raw_fg):
        return kept, False

    dot_ids = [
        cid for cid, area in enumerate(component_areas.tolist(), start=1)
        if CURVE_DOT_MIN_AREA <= area < CURVE_MIN_COMPONENT_AREA
    ]
    cand_ids = sorted(set(kept) | set(dot_ids))
    if len(cand_ids) < 4:
        return kept, False

    centroids: dict[int, tuple[float, float]] = {}
    for cid in cand_ids:
        ys, xs = np.nonzero(labels == cid)
        if len(xs):
            centroids[cid] = (float(xs.mean()), float(ys.mean()))
    if len(centroids) < 4:
        return kept, False

    coherent: list[int] = []
    c_items = list(centroids.items())
    for cid, (cx, cy) in c_items:
        nn = min(
            math.hypot(cx - ox, cy - oy)
            for ocid, (ox, oy) in c_items
            if ocid != cid
        )
        if cid in kept or nn <= CURVE_DOT_MAX_NN_PX:
            coherent.append(cid)

    if len(coherent) < 4:
        return kept, False
    xs_c = [centroids[cid][0] for cid in coherent]
    ys_c = [centroids[cid][1] for cid in coherent]
    if max(max(xs_c) - min(xs_c), max(ys_c) - min(ys_c)) < 12.0:
        return kept, False
    return sorted(coherent), set(coherent) != set(kept)


def extract_curve_trace(
    binary_mask: np.ndarray,
    probability_map: np.ndarray,
    *,
    target_id: str = "",
    series_id: str = "",
    mask_confidence: float = 0.0,
    binding: dict | None = None,
) -> MaskGeometryResult:
    """Trace a curve mask along its stroke centreline."""
    binding = binding or {}
    if (
        binding.get("status") != "mask_instance_verified"
        or binding.get("image_source") != "ISeg"
        or binding.get("mask_key") != target_id
        or binding.get("group_id") != series_id
    ):
        return MaskGeometryResult(
            target_id=target_id,
            series_id=series_id,
            element_type="curve",
            mask_confidence=mask_confidence,
            geometry_kind="empty",
            source_points_px=[],
            quality={"mask_binding": binding, "review_reasons": ["iseg_mask_binding_missing_or_mismatched"]},
        )

    cleaned, labels, kept = cleanup_components(binary_mask, CURVE_MIN_COMPONENT_AREA)
    component_areas = np.bincount(labels.ravel())[1:]
    kept, dotted_rescued = _rescue_dotted_components(binary_mask, labels, kept, component_areas)
    if dotted_rescued:
        cleaned = np.isin(labels, kept).astype(binary_mask.dtype)

    quality: dict = {
        "engine": "mask_geometry_v1",
        "method": "probability_dp_trace",
        "trace_mode": "centerline",
        "trace_axis": "x",
        "n_components": len(kept),
        "mask_binding": binding,
        "pixel_identity_accuracy_claimed": False,
        "raw_foreground_pixel_count": int(np.count_nonzero(binary_mask)),
        "cleaned_foreground_pixel_count": int(np.count_nonzero(cleaned)),
        "cleanup_min_component_area": CURVE_MIN_COMPONENT_AREA,
        "raw_component_areas": component_areas[component_areas > 0].tolist(),
        "cleanup_removed_pixel_count": int(np.count_nonzero(binary_mask)) - int(np.count_nonzero(cleaned)),
    }
    if dotted_rescued:
        quality["dotted_component_rescue"] = True

    prob = probability_map.astype(np.float64)
    keep = np.isin(labels, kept) if kept else binary_mask.astype(bool)

    # Detect predominantly vertical x = g(y) profiles where column projection collapses vertical strokes.
    trace_vertical = False
    if kept and keep.any():
        n_cols = int(keep.any(axis=0).sum())
        n_rows = int(keep.any(axis=1).sum())
        if n_rows >= max(12, int(2.0 * max(1, n_cols))):
            cols_x = _column_runs(keep, prob)
            cols_y = _column_runs(keep.T, prob.T)
            single_x = sum(1 for r in cols_x.values() if len(r) == 1) / max(1, len(cols_x))
            single_y = sum(1 for r in cols_y.values() if len(r) == 1) / max(1, len(cols_y))
            if single_y >= single_x:
                trace_vertical = True
                quality["trace_axis"] = "y"

    min_total_area = CURVE_DOT_MIN_AREA * 4 if dotted_rescued else CURVE_MIN_COMPONENT_AREA
    if kept:
        if trace_vertical:
            raw_paths = _extract_paths(keep.T, prob.T, min_total_area=min_total_area)
            paths = [[(float(x), float(y)) for y, x in p] for p in raw_paths]
        else:
            paths = _extract_paths(keep, prob, min_total_area=min_total_area)
    else:
        paths = []

    if not paths and keep.any():
        if trace_vertical:
            paths = [[(x, float(y))] for y, runs in _column_runs(keep.T, prob.T).items() for x, _ in runs]
        else:
            paths = [[(float(x), y)] for x, runs in _column_runs(keep, prob).items() for y, _ in runs]
        quality["review_reasons"] = ["observed_runs_without_trace"]
        quality["method"] = "isolated_observed_runs"

    # Closed-loop / hysteresis recognition: a single connected loop component split into upper & lower branches
    # that join near both ends is ordered into a continuous loop traversal rather than flagged as identity collapse.
    is_closed_loop = False
    if (
        len(paths) == 2
        and len(kept) == 1
        and quality["method"] == "probability_dp_trace"
        and len(paths[0]) >= 6
        and len(paths[1]) >= 6
    ):
        p0, p1 = paths[0], paths[1]
        d_start = math.hypot(p0[0][0] - p1[0][0], p0[0][1] - p1[0][1])
        d_end = math.hypot(p0[-1][0] - p1[-1][0], p0[-1][1] - p1[-1][1])
        if d_start <= 8.0 and d_end <= 8.0:
            is_closed_loop = True
            paths = [p0, list(reversed(p1))]
            quality["closed_loop"] = True

    quality["n_paths"] = len(paths)
    if len(paths) > 1 and quality["method"] == "probability_dp_trace" and not is_closed_loop:
        quality["multi_path_mask"] = True
        quality["review_reasons"] = ["assigned_entity_contains_multiple_paths"]

    step_dim = 1 if trace_vertical else 0
    max_step = CURVE_DOT_MAX_NN_PX if dotted_rescued else 1.0
    points = []
    segments = []
    for path in paths:
        current = []
        for point in path:
            if current and abs(point[step_dim] - current[-1][step_dim]) > max_step:
                segments.append(current)
                current = []
            current.append(point)
        if current:
            segments.append(current)
        points.extend(path)

    quality["segment_count"] = len(segments)
    quality["interpolated_point_count"] = 0
    if trace_vertical:
        observed_slices = set(np.flatnonzero(keep.any(axis=1)).tolist())
        measured_slices = {int(round(y)) for _, y in points}
    else:
        observed_slices = set(np.flatnonzero(keep.any(axis=0)).tolist())
        measured_slices = {int(round(x)) for x, _ in points}
    missing_slices = sorted(observed_slices - measured_slices)
    quality["observed_column_count"] = len(observed_slices)
    quality["measured_observed_column_count"] = len(observed_slices & measured_slices)
    quality["unmeasured_observed_column_count"] = len(missing_slices)
    if missing_slices:
        quality.setdefault("review_reasons", []).append("curve_visible_support_columns_unmeasured")
    quality["n_points"] = len(points)
    if not points:
        quality.setdefault("review_reasons", []).append("empty_trace")
    return MaskGeometryResult(
        target_id=target_id,
        series_id=series_id,
        element_type="curve",
        mask_confidence=mask_confidence,
        geometry_kind="trace" if points else "empty",
        source_points_px=points,
        quality=quality,
        source_segments_px=segments,
    )


# ---------------------------------------------------------------------------
# Path extraction


def _extract_paths(
    keep: np.ndarray,
    prob: np.ndarray,
    *,
    min_total_area: int = CURVE_MIN_COMPONENT_AREA,
) -> list[list[tuple[float, float]]]:
    h, _ = keep.shape
    paths: list[list[tuple[float, float]]] = []
    remaining = keep.copy()
    for k in range(CURVE_MAX_PATHS):
        cols = _column_runs(remaining, prob)
        occupied = [x for x in sorted(cols) if cols[x]]
        minimum_columns = 2 if k == 0 else min(CURVE_MIN_PATH_COLUMNS, max(2, round(keep.shape[1] * 0.08)))
        if len(occupied) < minimum_columns or int(remaining.sum()) < min_total_area:
            break
        multi = sum(1 for x in occupied if len(cols[x]) >= 2)
        path = _trace_single(remaining, prob, cols)
        if len(path) < minimum_columns:
            break
        paths.append(path)
        if k + 1 < CURVE_MAX_PATHS and multi / len(occupied) < CURVE_MULTI_RUN_FRACTION:
            break
        for x, y in path:
            xi = int(round(x))
            yi = int(round(y))
            y0 = max(0, yi - CURVE_PATH_ERASE_HALF)
            y1 = min(h, yi + CURVE_PATH_ERASE_HALF + 1)
            remaining[y0:y1, xi] = False
    return paths


def _trace_single(
    keep: np.ndarray,
    prob: np.ndarray,
    cols: dict[int, list[tuple[float, float]]] | None = None,
) -> list[tuple[float, float]]:
    if cols is None:
        cols = _column_runs(keep, prob)
    xs = _drop_ambiguous_zones(cols)
    if len(xs) < 2:
        xs = sorted(cols)
    if not xs:
        return []
    segments: list[list[int]] = [[xs[0]]]
    for x in xs[1:]:
        if x - segments[-1][-1] <= CURVE_ZONE_MAX_COLUMNS + 1:
            segments[-1].append(x)
        else:
            segments.append([x])
    points: list[tuple[float, float]] = []
    for segment in segments:
        points.extend(_dp_segment(segment, cols))
    return points


def _column_runs(
    keep: np.ndarray, prob: np.ndarray
) -> dict[int, list[tuple[float, float]]]:
    """Per-column contiguous runs -> (probability-weighted run centre, mean prob)."""
    _, w = keep.shape
    cols: dict[int, list[tuple[float, float]]] = {}
    for x in range(w):
        ys = np.flatnonzero(keep[:, x])
        if ys.size == 0:
            continue
        splits = np.flatnonzero(np.diff(ys) > CURVE_RUN_SPLIT_GAP)
        runs = np.split(ys, splits + 1)
        centres = []
        for run in runs:
            weights = prob[run, x]
            if weights.sum() > 0:
                centre = float(np.sum(run * weights) / weights.sum())
            else:
                centre = float(np.mean(run))
            centres.append((centre, float(weights.mean()) if weights.size else 0.0))
        cols[x] = centres
    return cols


def _drop_ambiguous_zones(cols: dict[int, list[tuple[float, float]]]) -> list[int]:
    """Drop single-run column zones flanked by multi-run columns."""
    xs = sorted(cols)
    n = len(xs)
    keep = set(xs)
    i = 0
    while i < n:
        if len(cols[xs[i]]) == 1:
            j = i
            while (
                j + 1 < n
                and len(cols[xs[j + 1]]) == 1
                and xs[j + 1] - xs[j] <= CURVE_GAP_BRIDGE_COLUMNS + 1
            ):
                j += 1
            left_ok = (
                i > 0
                and xs[i] - xs[i - 1] <= CURVE_GAP_BRIDGE_COLUMNS + 1
                and len(cols[xs[i - 1]]) >= 2
            )
            right_ok = (
                j + 1 < n
                and xs[j + 1] - xs[j] <= CURVE_GAP_BRIDGE_COLUMNS + 1
                and len(cols[xs[j + 1]]) >= 2
            )
            if left_ok and right_ok and xs[j] - xs[i] <= CURVE_ZONE_MAX_COLUMNS:
                for k in range(i, j + 1):
                    keep.discard(xs[k])
            i = j + 1
        else:
            i += 1
    return sorted(keep)


def _dp_segment(
    xs: list[int], cols: dict[int, list[tuple[float, float]]]
) -> list[tuple[float, float]]:
    """Smoothest path through one contiguous column segment (Viterbi)."""
    if len(xs) == 1:
        centres = cols[xs[0]]
        best = max(range(len(centres)), key=lambda r: centres[r][1])
        return [(float(xs[0]), centres[best][0])]
    states: list[dict[tuple[int, int], tuple[float, tuple[int, int] | None]]] = []
    first = xs[0]
    states.append({
        (-1, r): (CURVE_DP_BETA * cols[first][r][1], None)
        for r in range(len(cols[first]))
    })
    for i in range(1, len(xs)):
        xi, xj = xs[i], xs[i - 1]
        gap = xi - xj
        new: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {}
        for r_cur in range(len(cols[xi])):
            yc, wc = cols[xi][r_cur]
            for key, (score, _back) in states[-1].items():
                r_pp, r_p = key
                yp = cols[xj][r_p][0]
                slope_new = (yc - yp) / gap
                cost = 0.0
                if r_pp >= 0 and i >= 2:
                    xk = xs[i - 2]
                    ypp = cols[xk][r_pp][0]
                    slope_prev = (yp - ypp) / (xj - xk)
                    cost = CURVE_DP_LAMBDA * (slope_new - slope_prev) ** 2
                total = score - cost + CURVE_DP_BETA * wc
                nkey = (r_p, r_cur)
                if nkey not in new or total > new[nkey][0]:
                    new[nkey] = (total, key)
        states.append(new)
    last = states[-1]
    key = max(last, key=lambda k: last[k][0])
    path: list[int] = []
    for i in range(len(xs) - 1, -1, -1):
        path.append(key[1])
        back = states[i][key][1]
        if back is None:
            break
        key = back
    path.reverse()
    start = len(xs) - len(path)
    return [(float(x), cols[x][r][0]) for x, r in zip(xs[start:], path)]
