"""Offline synthetic upright-text Horizontal & Stacked Bar strong-supervision dataset generator.

Generates schema-compatible strong supervision charts (plot_xyxy, axis_mask, tick_mask, axes,
parents with legend_xyxy/legend_mask, children with orientation/ends_xyxy/endpoints/masks)
strictly outside read-only /database directories.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset

from .iseg_chart_render import EMPTY, INK, WHITE, font as load_font, pack, register_fonts, union
from .iseg_v1 import read_sample

EXTRA_STRONG_FORMAT = "iseg-extra-strong-v1"

_PALETTES = [
    [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189)],
    [(27, 158, 119), (217, 95, 2), (117, 112, 179), (231, 41, 138), (102, 166, 30)],
    [(78, 121, 167), (242, 142, 43), (225, 87, 89), (118, 183, 178), (89, 161, 79)],
    [(0, 114, 178), (230, 159, 0), (0, 158, 115), (204, 121, 167), (213, 94, 0)],
    [(55, 126, 184), (228, 26, 28), (77, 175, 74), (152, 78, 163), (255, 127, 0)],
    [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (235, 195, 35)],
    [(102, 194, 165), (252, 141, 98), (141, 160, 203), (231, 138, 195), (166, 216, 84)],
    [(38, 70, 83), (42, 157, 143), (233, 196, 106), (244, 162, 97), (231, 111, 81)],
]

_GRAY_PALETTE = [(38, 38, 38), (96, 96, 96), (148, 148, 148), (192, 192, 192), (66, 66, 66)]

_CAT_POOLS = [
    ["Control", "Drug A", "Drug B", "Drug C", "Vehicle", "Low", "Medium", "High", "WT", "KO", "Day 1", "Day 7", "Day 14", "Day 28"],
    ["Liver", "Kidney", "Lung", "Heart", "Brain", "Spleen", "Muscle", "Skin", "Blood", "Colon", "Bone", "Pancreas"],
    ["USA", "China", "Germany", "Japan", "UK", "France", "India", "Brazil", "Canada", "Italy", "Korea", "Spain"],
    ["Model A", "Model B", "Model C", "Baseline", "Ours", "Proposed", "Method 1", "Method 2", "Method 3", "Hybrid", "CNN", "ViT"],
    ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "2027"],
    ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu"],
    ["Group 1", "Group 2", "Group 3", "Group 4", "Group 5", "Group 6", "Group 7", "Group 8", "Group 9", "Group 10"],
]

_SERIES_NAMES = [
    ["Control", "Treated", "Placebo", "Combo", "Ref"],
    ["Series A", "Series B", "Series C", "Series D", "Series E"],
    ["Pre", "Post", "Follow-up", "Baseline", "Peak"],
    ["Male", "Female", "All", "Youth", "Adult"],
    ["Type I", "Type II", "Type III", "Type IV", "Other"],
    ["Phase 1", "Phase 2", "Phase 3", "Phase 4", "Phase 5"],
]

_FONT_FAMILIES = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "sans-serif"]


def _safe_font(family: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return load_font(family, size)
    except Exception:
        return load_font("DejaVu Sans", size)


def _draw_hatch(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, pattern: int, color: tuple[int, int, int]) -> None:
    """Draw subtle monochrome hatching patterns inside a bar rectangle."""
    if pattern == 0:
        return
    h, w = y1 - y0 + 1, x1 - x0 + 1
    if h < 4 or w < 4:
        return
    sub = canvas[y0 : y1 + 1, x0 : x1 + 1]
    yy, xx = np.indices((h, w))
    if pattern == 1:
        mask = ((xx + yy) % 5) == 0
    elif pattern == 2:
        mask = ((xx - yy) % 5) == 0
    elif pattern == 3:
        mask = ((xx % 4) == 0) | ((yy % 4) == 0)
    else:
        mask = (yy % 4) == 0
    sub[mask] = color


def _format_val(v: float, span: float) -> str:
    if abs(v) < 1e-9:
        return "0"
    if span >= 50:
        return f"{int(round(v))}"
    if span >= 5:
        return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"
    return f"{v:.2f}" if span < 1.5 else f"{v:.1f}"


def render_hbar_or_stacked(index: int, mode: str, seed_base: int = 20261211) -> tuple[np.ndarray, dict]:
    """Render one strong-supervision chart in mode in {'hbar_grouped', 'vbar_stacked', 'hbar_stacked'}."""
    rng = np.random.default_rng(seed_base + index * 1009)
    is_horiz = mode in ("hbar_grouped", "hbar_stacked")
    is_stacked = mode in ("vbar_stacked", "hbar_stacked")

    if is_horiz:
        width = int(rng.integers(448, 840))
        height = int(rng.integers(320, 780))
    else:
        width = int(rng.integers(420, 840))
        height = int(rng.integers(320, 720))

    fontsize = int(np.clip(round(rng.uniform(10, 16) * (min(width, height) / 480.0)), 9, 18))
    fam = str(rng.choice(_FONT_FAMILIES))
    label_font = _safe_font(fam, fontsize)
    title_font = _safe_font(fam, fontsize + 2)

    if is_stacked:
        n_series = int(rng.integers(2, 6 if mode == "vbar_stacked" else 5))
        n_cats = int(rng.integers(3, 12 if mode == "vbar_stacked" else 10))
    else:
        n_series = int(rng.choice([1, 1, 1, 2, 2, 3, 4]))
        n_cats = int(rng.integers(4, 15 if n_series == 1 else 10))

    cat_pool = list(_CAT_POOLS[int(rng.integers(len(_CAT_POOLS)))])
    while len(cat_pool) < n_cats:
        cat_pool.append(f"Item {len(cat_pool) + 1}")
    categories = cat_pool[:n_cats]
    ser_pool = _SERIES_NAMES[int(rng.integers(len(_SERIES_NAMES)))]
    ser_names = [ser_pool[i % len(ser_pool)] for i in range(n_series)]

    # Margins sized for upright category text & value ticks.
    if is_horiz:
        max_cat_len = max(len(c) for c in categories)
        l = int(np.clip(max(fontsize * (0.62 * max_cat_len + 1.5), width * rng.uniform(0.16, 0.28)), 64, width * 0.38))
        r = int(width * rng.uniform(0.88, 0.96)) - 1
        t = int(height * rng.uniform(0.11, 0.22))
        b = int(height * rng.uniform(0.78, 0.87)) - 1
    else:
        l = int(np.clip(max(fontsize * 3.5, width * rng.uniform(0.11, 0.20)), 48, width * 0.28))
        r = int(width * rng.uniform(0.88, 0.96)) - 1
        t = int(height * rng.uniform(0.12, 0.23))
        b = int(height * rng.uniform(0.74, 0.84)) - 1

    pw, ph = r - l + 1, b - t + 1
    bg_rgb = (255, 255, 255) if rng.random() < 0.85 else (250, 250, 248)
    panel_rgb = (240, 240, 244) if rng.random() < 0.16 else bg_rgb
    base = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(base)
    draw.rectangle((l, t, r, b), fill=panel_rgb)

    gray_mode = rng.random() < 0.16
    if gray_mode:
        palette = list(_GRAY_PALETTE)
    else:
        palette = list(_PALETTES[int(rng.integers(len(_PALETTES)))])
        rng.shuffle(palette)
    colors = [tuple(palette[i % len(palette)]) for i in range(n_series)]
    bar_outline = rng.random() < (0.45 if is_stacked else 0.30)
    use_hatch = gray_mode and rng.random() < 0.55

    # Generate positive or occasionally diverging values.
    scale_choice = float(rng.choice([1.0, 10.0, 100.0, 500.0]))
    diverging = (not is_stacked) and (rng.random() < 0.14)
    if diverging:
        vals = rng.uniform(-0.85, 0.95, size=(n_series, n_cats)) * scale_choice
        # Ensure non-degenerate lengths.
        small = np.abs(vals) < 0.08 * scale_choice
        vals[small] = np.where(vals[small] >= 0, 0.12 * scale_choice, -0.12 * scale_choice)
        vmin = float(min(vals.min() * 1.15, -0.2 * scale_choice))
        vmax = float(max(vals.max() * 1.15, 0.2 * scale_choice))
    elif is_stacked:
        vals = rng.uniform(0.12, 0.95, size=(n_series, n_cats)) * (scale_choice / n_series)
        totals = vals.sum(axis=0)
        vmin = 0.0
        vmax = float(totals.max() * rng.uniform(1.08, 1.25))
    else:
        vals = rng.uniform(0.10, 0.96, size=(n_series, n_cats)) * scale_choice
        vmin = 0.0
        vmax = float(vals.max() * rng.uniform(1.08, 1.25))

    val_span = max(1e-6, vmax - vmin)

    def val_to_px(v: float) -> int:
        frac = (v - vmin) / val_span
        if is_horiz:
            return int(np.clip(round(l + frac * (pw - 1)), l, r))
        return int(np.clip(round(b - frac * (ph - 1)), t, b))

    zero_px = val_to_px(0.0)

    # Category centers along category axis.
    cat_span = ph if is_horiz else pw
    cat_lo = t if is_horiz else l
    slot_w = cat_span / max(1, n_cats)
    cat_centers = [int(round(cat_lo + (i + 0.5) * slot_w)) for i in range(n_cats)]

    # Numeric value ticks.
    n_val_ticks = int(rng.integers(4, 8))
    val_tick_vals = np.linspace(vmin, vmax, n_val_ticks)
    val_tick_px = [val_to_px(float(v)) for v in val_tick_vals]

    tick_len = int(np.clip(fontsize * 0.35, 3, 7))
    tick_dir = str(rng.choice(["out", "out", "in", "both"]))
    outer = tick_len if tick_dir != "in" else 0
    inner = tick_len if tick_dir != "out" else 0
    thickness = 1 if rng.random() < 0.78 else 2
    framed = rng.random() < 0.25
    grid_on = rng.random() < 0.50
    cat_ticks_drawn = rng.random() < 0.78  # 22% tickless categorical axes (matches real PMC!)

    axis_layer = np.zeros((height, width), np.uint8)
    tick_layer = np.zeros((height, width), np.uint8)
    grid_layer = np.zeros((height, width), np.uint8)

    # Spines
    cv2.line(axis_layer, (l, b), (r, b), 1, thickness)
    cv2.line(axis_layer, (l, b), (l, t), 1, thickness)
    if framed:
        cv2.line(axis_layer, (l, t), (r, t), 1, thickness)
        cv2.line(axis_layer, (r, t), (r, b), 1, thickness)

    x_anchors = []
    y_anchors = []

    if is_horiz:
        # Value axis on bottom (x), category axis on left (y).
        for tv, tx in zip(val_tick_vals, val_tick_px):
            cv2.line(tick_layer, (tx, b + outer), (tx, b - inner), 1, thickness)
            if grid_on and l < tx < r:
                cv2.line(grid_layer, (tx, b), (tx, t), 1, 1)
            txt = _format_val(float(tv), val_span)
            draw.text((tx, b + outer + 2), txt, fill=INK, font=label_font, anchor="mt")
            x_anchors.append({"xy": [int(tx), int(b)], "text": txt, "major": True, "visible": True})
        for cat_txt, cy in zip(categories, cat_centers):
            if cat_ticks_drawn:
                cv2.line(tick_layer, (l - outer, cy), (l + inner, cy), 1, thickness)
            draw.text((l - outer - 4, cy), cat_txt, fill=INK, font=label_font, anchor="rm")
            y_anchors.append({"xy": [int(l), int(cy)], "text": cat_txt, "major": True, "visible": bool(cat_ticks_drawn)})
    else:
        # Category axis on bottom (x), value axis on left (y).
        for cat_txt, cx in zip(categories, cat_centers):
            if cat_ticks_drawn:
                cv2.line(tick_layer, (cx, b + outer), (cx, b - inner), 1, thickness)
            draw.text((cx, b + outer + 3), cat_txt, fill=INK, font=label_font, anchor="mt")
            x_anchors.append({"xy": [int(cx), int(b)], "text": cat_txt, "major": True, "visible": bool(cat_ticks_drawn)})
        for tv, ty in zip(val_tick_vals, val_tick_px):
            cv2.line(tick_layer, (l - outer, ty), (l + inner, ty), 1, thickness)
            if grid_on and t < ty < b:
                cv2.line(grid_layer, (l, ty), (r, ty), 1, 1)
            txt = _format_val(float(tv), val_span)
            draw.text((l - outer - 4, ty), txt, fill=INK, font=label_font, anchor="rm")
            y_anchors.append({"xy": [int(l), int(ty)], "text": txt, "major": True, "visible": True})

    # Axis titles
    if rng.random() < 0.70:
        draw.text(
            ((l + r) // 2, min(height - fontsize - 2, b + outer + fontsize + 6)),
            str(rng.choice(["Value", "Score (%)", "Relative Expression", "Count", "Category"])),
            font=label_font,
            fill=INK,
            anchor="mt",
        )
    if rng.random() < 0.55:
        draw.text(
            (l, max(2, t - fontsize - 8)),
            str(rng.choice(["Comparison by Group", "Distribution Summary", "Experimental Result", "Survey Breakdown"])),
            font=title_font,
            fill=INK,
            anchor="lt",
        )

    image = np.array(base)
    image[grid_layer != 0] = (205, 206, 210)
    image[(axis_layer | tick_layer) != 0] = INK
    if diverging and ((is_horiz and l < zero_px < r) or (not is_horiz and t < zero_px < b)):
        if is_horiz:
            image[t : b + 1, zero_px] = (90, 90, 95)
        else:
            image[zero_px, l : r + 1] = (90, 90, 95)

    owner = np.zeros((height, width), np.int32)
    records = []
    parents = []

    # Bar group thickness (include narrow bars explicitly!).
    narrow_bias = rng.random() < 0.40
    group_fill = float(rng.uniform(0.35, 0.58) if narrow_bias else rng.uniform(0.58, 0.84))
    group_px = max(4.0, slot_w * group_fill)
    single_w = group_px if is_stacked else max(3.0, group_px / max(1, n_series))
    # Ensure narrow bars stay >= 3 px thick so endpoints are physically distinct.
    bar_thick = max(3, int(round(single_w * (0.90 if (not is_stacked and n_series > 1) else 1.0))))
    bar_thick = min(bar_thick, max(3, int(slot_w) - 2))

    # Pre-compute cumulative baselines for stacked bars.
    cum = np.zeros(n_cats, dtype=np.float64)

    for pid in range(n_series):
        begin = len(records)
        col = colors[pid]
        hatch_id = (pid % 5) if use_hatch else 0
        hatch_col = (240, 240, 240) if sum(col) < 300 else (35, 35, 35)
        for ci in range(n_cats):
            v = float(vals[pid, ci])
            if is_stacked:
                v0 = float(cum[ci])
                v1 = v0 + v
                cum[ci] = v1
                p0_px = val_to_px(v0)
                p1_px = val_to_px(v1)
                c_mid = cat_centers[ci]
                c_lo = int(round(c_mid - 0.5 * bar_thick))
                c_hi = c_lo + bar_thick - 1
                relation = {"stack_group": int(ci), "stack_layer": int(pid)}
            else:
                p0_px = zero_px
                p1_px = val_to_px(v)
                grp_lo = cat_centers[ci] - 0.5 * (bar_thick * n_series + max(0, n_series - 1))
                c_lo = int(round(grp_lo + pid * (bar_thick + (1 if bar_thick >= 5 else 0))))
                c_hi = c_lo + bar_thick - 1
                relation = {}

            if is_horiz:
                x0, x1 = min(p0_px, p1_px), max(p0_px, p1_px)
                y0, y1 = max(t, c_lo), min(b, c_hi)
                # Ensure >= 2 px along value axis so ends are distinct.
                if x1 - x0 < 2:
                    if x1 + 2 <= r:
                        x1 = x0 + 2
                    elif x0 - 2 >= l:
                        x0 = x1 - 2
                    else:
                        continue
                if y1 - y0 < 2:
                    continue
                ori = "horizontal"
                ends = [[x0, y0, x0, y1], [x1, y0, x1, y1]]
                cy_mid = (y0 + y1) // 2
                endpoints = [
                    {"status": "visible", "point_xy": [x0, cy_mid], "visible_intervals": [[x0, y0, x0, y1]], "edge_ids": []},
                    {"status": "visible", "point_xy": [x1, cy_mid], "visible_intervals": [[x1, y0, x1, y1]], "edge_ids": []},
                ]
            else:
                x0, x1 = max(l, c_lo), min(r, c_hi)
                y0, y1 = min(p0_px, p1_px), max(p0_px, p1_px)
                if y1 - y0 < 2:
                    if y0 - 2 >= t:
                        y0 = y1 - 2
                    elif y1 + 2 <= b:
                        y1 = y0 + 2
                    else:
                        continue
                if x1 - x0 < 2:
                    continue
                ori = "vertical"
                ends = [[x0, y0, x1, y0], [x0, y1, x1, y1]]
                cx_mid = (x0 + x1) // 2
                endpoints = [
                    {"status": "visible", "point_xy": [cx_mid, y0], "visible_intervals": [[x0, y0, x1, y0]], "edge_ids": []},
                    {"status": "visible", "point_xy": [cx_mid, y1], "visible_intervals": [[x0, y1, x1, y1]], "edge_ids": []},
                ]

            rec_id = len(records) + 1
            image[y0 : y1 + 1, x0 : x1 + 1] = col
            if hatch_id:
                _draw_hatch(image, x0, y0, x1, y1, hatch_id, hatch_col)
            if bar_outline:
                cv2.rectangle(image, (x0, y0), (x1, y1), (45, 45, 48), 1)
            owner[y0 : y1 + 1, x0 : x1 + 1] = rec_id

            geo = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            if ori == "vertical":
                geo[[0, -1], :] = 1
            else:
                geo[:, [0, -1]] = 1
            records.append((
                [x0, y0, x1 + 1, y1 + 1],
                geo,
                {
                    "id": rec_id,
                    "parent_id": pid,
                    "kind": "bar",
                    "orientation": ori,
                    "ends_xyxy": ends,
                    "endpoints": endpoints,
                    **relation,
                },
            ))

        boxes = [q[0] for q in records[begin:]]
        if not boxes:
            continue
        parents.append({
            "id": pid,
            "kind": "bar",
            "name": ser_names[pid],
            "color_rgb": list(col),
            "series_xyxy": union(boxes),
            "legend_xyxy": None,
            "legend_mask": None,
            "stacking": "stacked" if is_stacked else "unstacked",
        })

    # Legend box (85% multi-series, 40% single-series)
    want_legend = bool(rng.random() < (0.88 if len(parents) > 1 else 0.40))
    if want_legend and parents:
        spacing = max(13, fontsize + 4)
        max_name = max(len(p["name"]) for p in parents)
        leg_w = min(width // 2, int(26 + fontsize * 0.65 * max_name + 10))
        leg_h = spacing * len(parents) + 6
        # Place in upper right, lower right, or top margin.
        candidates = [
            (max(l + 4, r - leg_w - 4), t + 4),
            (max(l + 4, r - leg_w - 4), max(t + 4, b - leg_h - 4)),
            (l + 4, max(2, t - leg_h - 4)),
        ]
        lx, ly = candidates[int(rng.integers(len(candidates)))]
        lx = int(np.clip(lx, 2, max(2, width - leg_w - 2)))
        ly = int(np.clip(ly, 2, max(2, height - leg_h - 2)))
        lx1, ly1 = min(width - 1, lx + leg_w), min(height - 1, ly + leg_h)

        image[ly:ly1, lx:lx1] = panel_rgb
        owner[ly:ly1, lx:lx1] = -1
        leg_pil = Image.fromarray(image)
        leg_draw = ImageDraw.Draw(leg_pil)
        if rng.random() < 0.65:
            leg_draw.rectangle((lx, ly, lx1 - 1, ly1 - 1), outline=(95, 95, 98))
        for row_i, parent in enumerate(parents):
            pid = parent["id"]
            ry = ly + 3 + row_i * spacing
            mid = spacing // 2
            gx0, gy0 = lx + 4, ry + max(1, mid - 4)
            gx1, gy1 = min(lx1 - 2, gx0 + 16), min(ly1 - 2, gy0 + 8)
            if gx1 > gx0 and gy1 > gy0:
                leg_draw.rectangle((gx0, gy0, gx1, gy1), fill=tuple(parent["color_rgb"]), outline=(45, 45, 48) if bar_outline else None)
                leg_draw.text((gx1 + 5, ry + mid), parent["name"], fill=INK, font=label_font, anchor="lm")
                glyph = np.ones((gy1 - gy0 + 1, gx1 - gx0 + 1), np.uint8)
                packed = pack(glyph, (gx0, gy0))
                parent["legend_mask"] = packed
                parent["legend_xyxy"] = packed["xyxy"]
        image = np.asarray(leg_pil)

    children = []
    for (x0, y0, x1, y1), geo, rec in records:
        live = owner[y0:y1, x0:x1] == rec["id"]
        rec["body_mask"] = pack(live, (x0, y0))
        rec["boundary_mask"] = pack(live & geo.astype(bool), (x0, y0))
        children.append(rec)

    uncovered = (owner == 0).astype(np.uint8)
    guard = outer + thickness
    sample_id = f"syn-hbar-stk-{index:05d}"
    gt = {
        "id": sample_id,
        "split": "train",
        "source_dataset": "synthetic_hbar_stacked_v1",
        "source_id": sample_id,
        "source_group": sample_id,
        "mode": mode,
        "allow_rot90": False if is_horiz else True,
        "width": width,
        "height": height,
        "size": [height, width],
        "plot_xyxy": [l, t, r + 1, b + 1],
        "coordinate_xyxy": [
            max(0, l - guard),
            max(0, t - guard),
            min(width, r + guard + 1),
            min(height, b + guard + 1),
        ],
        "axis_mask": pack(axis_layer & uncovered),
        "tick_mask": pack(tick_layer & uncovered),
        "grid_mask": pack(grid_layer & uncovered & ~(axis_layer | tick_layer)),
        "axes": [
            {"dimension": "x", "side": "bottom", "kind": "markers", "anchors": x_anchors},
            {"dimension": "y", "side": "left", "kind": "markers", "anchors": y_anchors},
        ],
        "parents": parents,
        "children": children,
    }
    return image, gt


def _worker_render(args: tuple[int, str, str, int]) -> dict:
    index, mode, out_root_str, seed_base = args
    out_root = Path(out_root_str)
    img, gt = render_hbar_or_stacked(index, mode, seed_base=seed_base)
    sample_id = gt["id"]
    img_rel = f"images/{sample_id}.png"
    ann_rel = f"annotations/{sample_id}.json"
    img_path = out_root / img_rel
    ann_path = out_root / ann_rel
    Image.fromarray(img).save(img_path, format="PNG")
    ann_bytes = json.dumps(gt, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ann_path.write_bytes(ann_bytes)
    img_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    ann_sha = hashlib.sha256(ann_bytes).hexdigest()
    return {
        "id": sample_id,
        "split": "train",
        "mode": mode,
        "source_dataset": "synthetic_hbar_stacked_v1",
        "source_id": sample_id,
        "source_group": sample_id,
        "image": img_rel,
        "annotation": ann_rel,
        "image_sha256": img_sha,
        "annotation_sha256": ann_sha,
    }


def generate_dataset(
    out_dir: Path,
    *,
    n_hbar_grouped: int = 1800,
    n_vbar_stacked: int = 1400,
    n_hbar_stacked: int = 800,
    workers: int = 12,
    seed: int = 20261211,
) -> dict:
    out_dir = Path(out_dir).resolve()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    try:
        register_fonts()
    except Exception:
        pass

    tasks = []
    idx = 0
    for mode, count in (
        ("hbar_grouped", n_hbar_grouped),
        ("vbar_stacked", n_vbar_stacked),
        ("hbar_stacked", n_hbar_stacked),
    ):
        for _ in range(count):
            tasks.append((idx, mode, str(out_dir), seed))
            idx += 1

    started = time.monotonic()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_worker_render, tasks, chunksize=32))
    else:
        rows = [_worker_render(t) for t in tasks]

    manifest_path = out_dir / "train.jsonl"
    manifest_bytes = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    meta = {
        "format": EXTRA_STRONG_FORMAT,
        "total": len(rows),
        "counts": {
            "hbar_grouped": n_hbar_grouped,
            "vbar_stacked": n_vbar_stacked,
            "hbar_stacked": n_hbar_stacked,
        },
        "seed": seed,
        "manifest_sha256": manifest_sha,
        "duration_seconds": round(time.monotonic() - started, 2),
    }
    (out_dir / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class ExtraStrongDataset(Dataset):
    """Read an offline generated iseg-extra-strong-v1 dataset with manifest SHA-256 verification."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        meta = json.loads((self.root / "dataset.json").read_bytes())
        if meta.get("format") != EXTRA_STRONG_FORMAT:
            raise ValueError(f"Expected {EXTRA_STRONG_FORMAT} at {self.root}, got {meta.get('format')!r}")
        manifest = self.root / "train.jsonl"
        m_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if m_sha != meta.get("manifest_sha256"):
            raise ValueError(f"ExtraStrongDataset manifest SHA-256 drift at {self.root}")
        self.rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.contract = {
            "format": EXTRA_STRONG_FORMAT,
            "root": str(self.root),
            "images": len(self.rows),
            "counts": meta.get("counts", {}),
            "manifest_sha256": m_sha,
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
        return read_sample(self.root, self.rows[index], verify_assets=False)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hbar-grouped", type=int, default=1800)
    parser.add_argument("--vbar-stacked", type=int, default=1400)
    parser.add_argument("--hbar-stacked", type=int, default=800)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args(argv)
    meta = generate_dataset(
        args.out_dir,
        n_hbar_grouped=args.hbar_grouped,
        n_vbar_stacked=args.vbar_stacked,
        n_hbar_stacked=args.hbar_stacked,
        workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
