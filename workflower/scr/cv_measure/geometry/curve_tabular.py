"""Dual-View curve tabular export: compact tick-aligned + normalized RDP keypoints.

Retains the full dense pixel trajectory separately for exact physical interpolation
and ICPR-6b/7 evaluation, while producing a compact tabular representation that
avoids the 10-20x precision-denominator penalty in MLLM RMS-F1 / NMS benchmarks.
"""
from __future__ import annotations

import math
import numpy as np


def _rdp_indices(pts: np.ndarray, epsilon: float) -> list[int]:
    """Iterative Ramer-Douglas-Peucker returning sorted kept indices in normalized 2D space."""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        a, b = pts[lo], pts[hi]
        ab = b - a
        ab_norm = float(np.hypot(ab[0], ab[1]))
        seg = pts[lo + 1 : hi]
        if ab_norm < 1e-12:
            dists = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            cross = np.abs((seg[:, 0] - a[0]) * ab[1] - (seg[:, 1] - a[1]) * ab[0])
            dists = cross / ab_norm
        rel_max = int(np.argmax(dists))
        if float(dists[rel_max]) > epsilon:
            mid = lo + 1 + rel_max
            keep[mid] = True
            stack.append((lo, mid))
            stack.append((mid, hi))
    return np.flatnonzero(keep).tolist()


def build_curve_tabular_rows(
    rows: list[dict],
    x_cal: dict | None = None,
    *,
    rdp_epsilon: float = 0.015,
    max_points: int = 40,
) -> dict:
    """Summarize dense calibrated curve rows into a compact tabular keypoint sequence."""
    valid = []
    for row in rows:
        if not row.get("measurement_valid"):
            continue
        x, y = row.get("x"), row.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isfinite(x) and math.isfinite(y):
            valid.append((float(x), float(y), row))
    if not valid:
        # Handle categorical-x curves (already deduplicated to one point per category slot).
        cat_rows = [
            {"x": r["x"]["text"], "y": float(r["y"]), "source": "categorical_slot"}
            for r in rows
            if r.get("measurement_valid")
            and isinstance(r.get("x"), dict)
            and isinstance(r["x"].get("text"), str)
            and isinstance(r.get("y"), (int, float))
            and math.isfinite(r["y"])
        ]
        return {
            "method": "dual_view_categorical_slots.v1",
            "dense_count": len(rows),
            "tabular_count": len(cat_rows),
            "rows": cat_rows,
        }

    # Detect parametric/multi-valued trajectories (vertical profiles x=g(y) or closed hysteresis loops)
    # where x-sorting + median-y deduplication would collapse vertical strokes or average upper/lower loop branches.
    raw_xs = np.array([item[0] for item in valid], dtype=np.float64)
    raw_ys = np.array([item[1] for item in valid], dtype=np.float64)
    raw_x_span = float(np.ptp(raw_xs))
    raw_y_span = float(np.ptp(raw_ys))
    unique_x_cnt = len(np.unique(np.round(raw_xs, 9)))
    dx = np.diff(raw_xs)
    pos_travel = float(dx[dx > 0].sum()) if len(dx) else 0.0
    neg_travel = float(-dx[dx < 0].sum()) if len(dx) else 0.0
    is_closed_or_backtracking = raw_x_span > 1e-9 and min(pos_travel, neg_travel) >= 0.25 * raw_x_span
    is_vertical_profile = len(valid) >= 5 and unique_x_cnt <= max(2, int(0.25 * len(valid))) and raw_y_span > 1e-9

    if is_closed_or_backtracking or is_vertical_profile:
        x_scale = max(1e-9, raw_x_span) if raw_x_span > 1e-9 else 1.0
        y_scale = max(1e-9, raw_y_span) if raw_y_span > 1e-9 else 1.0
        pts_norm = np.stack(((raw_xs - float(raw_xs.min())) / x_scale, (raw_ys - float(raw_ys.min())) / y_scale), axis=-1)
        kept = sorted(set(_rdp_indices(pts_norm, float(rdp_epsilon))) | {0, len(valid) - 1})
        if len(kept) > max_points:
            must = {0, len(valid) - 1}
            extras = [idx for idx in kept if idx not in must]
            budget = max(0, max_points - len(must))
            if budget < len(extras):
                pick = np.linspace(0, len(extras) - 1, budget).round().astype(int) if budget > 0 else []
                extras = [extras[p] for p in pick]
            kept = sorted(must | set(extras))
        out_rows = [
            {
                "x": float(raw_xs[idx]),
                "y": float(raw_ys[idx]),
                "source": "endpoint" if idx in (0, len(valid) - 1) else "rdp_keypoint",
            }
            for idx in kept
        ]
        return {
            "method": "dual_view_parametric_rdp.v1",
            "rdp_epsilon": float(rdp_epsilon),
            "dense_count": len(rows),
            "tabular_count": len(out_rows),
            "rows": out_rows,
        }

    valid.sort(key=lambda item: item[0])
    # Deduplicate identical x-coordinates via median y so vertical jitter does not inflate keypoints.
    xs_u: list[float] = []
    ys_u: list[float] = []
    i = 0
    while i < len(valid):
        x0 = valid[i][0]
        j = i + 1
        while j < len(valid) and abs(valid[j][0] - x0) <= 1e-12:
            j += 1
        xs_u.append(x0)
        ys_u.append(float(np.median([valid[k][1] for k in range(i, j)])))
        i = j

    xs = np.asarray(xs_u, dtype=np.float64)
    ys = np.asarray(ys_u, dtype=np.float64)
    n = len(xs)
    if n <= 2:
        out_rows = [{"x": float(x), "y": float(y), "source": "endpoint"} for x, y in zip(xs, ys)]
        return {
            "method": "dual_view_tick_rdp.v1",
            "rdp_epsilon": float(rdp_epsilon),
            "dense_count": len(rows),
            "tabular_count": len(out_rows),
            "rows": out_rows,
        }

    x_span = max(1e-9, float(xs[-1] - xs[0]))
    y_span = max(1e-9, float(np.ptp(ys)))
    pts_norm = np.stack(((xs - xs[0]) / x_span, (ys - float(ys.min())) / y_span), axis=-1)

    rdp_keep = set(_rdp_indices(pts_norm, float(rdp_epsilon)))
    tick_keep: set[int] = set()
    if x_cal and x_cal.get("status") == "valid" and x_cal.get("kind") in ("linear", "log"):
        for tv in x_cal.get("values") or []:
            if not isinstance(tv, (int, float)) or not math.isfinite(tv):
                continue
            if xs[0] - 0.01 * x_span <= tv <= xs[-1] + 0.01 * x_span:
                k_near = int(np.argmin(np.abs(xs - float(tv))))
                if abs(float(xs[k_near]) - float(tv)) <= 0.025 * x_span:
                    tick_keep.add(k_near)

    kept = sorted(rdp_keep | tick_keep | {0, n - 1})
    if len(kept) > max_points:
        # Preserve endpoints and tick anchors first, then thin RDP intermediates uniformly.
        must = {0, n - 1} | tick_keep
        extras = [idx for idx in kept if idx not in must]
        budget = max(0, max_points - len(must))
        if budget < len(extras):
            pick = np.linspace(0, len(extras) - 1, budget).round().astype(int) if budget > 0 else []
            extras = [extras[p] for p in pick]
        kept = sorted(must | set(extras))

    out_rows = []
    for idx in kept:
        src = (
            "endpoint" if idx in (0, n - 1)
            else "tick_and_rdp" if (idx in tick_keep and idx in rdp_keep)
            else "x_tick" if idx in tick_keep
            else "rdp_keypoint"
        )
        out_rows.append({"x": float(xs[idx]), "y": float(ys[idx]), "source": src})
    return {
        "method": "dual_view_tick_rdp.v1",
        "rdp_epsilon": float(rdp_epsilon),
        "dense_count": len(rows),
        "tabular_count": len(out_rows),
        "rows": out_rows,
    }
