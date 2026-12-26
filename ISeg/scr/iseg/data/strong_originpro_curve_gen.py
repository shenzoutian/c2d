#!/usr/bin/env python3
"""Offline synthetic OriginPro-style scientific curve & marker-line strong-supervision generator.

Generates 100% procedural, zero-leakage scientific plots matching real peer-reviewed literature
conventions that are under-represented in standard Matplotlib/Seaborn synthetic datasets:
  - Full 4-sided thin black rectangular frame boxes (1-2 px) with inward major + minor ticks
    and mirrored top/right ticks.
  - Rotated 90-degree vertical Y-axis titles beside left Y-axis tick labels (matching real journals).
  - Black-first OriginPro color palettes (testing black curves/markers against black thin frames).
  - Connected marker-line curves (filled & hollow geometric markers + thin solid/dashed lines),
    clean multi-curve bundles, and discrete marker-only scatter trajectories.
  - Authentic OriginPro "—■—" combined line+marker legend glyphs (framed & frameless) plus
    occasional legend-free inline curve labels.
  - Mild PDF/journal JPEG compression artifacts on a subset of images.

Outputs strictly schema-compatible ``iseg-extra-strong-v1`` datasets readable by ``ExtraStrongDataset``
outside read-only ``/database`` directories.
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

from .iseg_chart_render import EMPTY, WHITE, font as load_font, pack, register_fonts, union
from .strong_hbar_stacked_gen import EXTRA_STRONG_FORMAT

# Authentic OriginPro black-first & vivid scientific publication palettes.
_ORIGINPRO_PALETTES = [
    [(18, 18, 20), (225, 25, 28), (22, 62, 215), (18, 145, 52), (200, 28, 185), (230, 120, 15), (0, 150, 165), (135, 75, 40), (120, 120, 125), (170, 150, 15)],
    [(20, 20, 22), (214, 39, 40), (31, 119, 180), (44, 160, 44), (148, 103, 189), (255, 127, 14), (23, 190, 207), (140, 86, 75), (227, 119, 194), (127, 127, 127)],
    [(15, 15, 18), (205, 20, 25), (0, 114, 178), (0, 158, 115), (213, 94, 0), (204, 121, 167), (86, 180, 233), (230, 159, 0), (105, 65, 155), (90, 90, 95)],
    [(24, 24, 26), (228, 26, 28), (55, 126, 184), (77, 175, 74), (152, 78, 163), (255, 127, 0), (166, 86, 40), (247, 129, 191), (0, 140, 140), (110, 110, 115)],
]

_COLOR_PALETTES = [
    [(225, 25, 28), (22, 62, 215), (18, 145, 52), (200, 28, 185), (230, 120, 15), (0, 145, 155), (130, 75, 35), (20, 20, 22), (165, 140, 15), (120, 120, 125)],
    [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)],
    [(27, 158, 119), (217, 95, 2), (117, 112, 179), (231, 41, 138), (102, 166, 30), (230, 171, 2), (166, 118, 29), (102, 102, 102), (31, 120, 180), (227, 26, 28)],
    [(0, 114, 178), (213, 94, 0), (0, 158, 115), (204, 121, 167), (230, 159, 0), (86, 180, 233), (25, 25, 28), (175, 45, 45), (120, 80, 160), (95, 95, 95)],
]

_MONOCHROME_PALETTES = [
    [(14, 14, 16), (18, 18, 20), (22, 22, 24), (16, 16, 18), (20, 20, 22), (15, 15, 17), (24, 24, 26), (18, 18, 20), (16, 16, 18), (22, 22, 24)],
    [(12, 12, 14), (42, 42, 46), (16, 16, 18), (62, 62, 66), (20, 20, 22), (82, 82, 86), (18, 18, 20), (52, 52, 56), (26, 26, 30), (74, 74, 78)],
]

_FONT_FAMILIES = [
    "DejaVu Sans",
    "Liberation Sans",
    "DejaVu Serif",
    "Liberation Serif",
    "sans-serif",
]

_X_TITLES = [
    "Temperature (K)",
    "T (K)",
    "Temperature (°C)",
    "T (°C)",
    "Temperature, T / K",
    "Time (min)",
    "Frequency (Hz)",
    "Wavelength (nm)",
    "Voltage (V)",
    "Field (T)",
    "Distance (mm)",
    "Energy (eV)",
]

_Y_TITLES = [
    "Response (a.u.)",
    "Property Y (units)",
    "Coefficient (uV/K)",
    "Conductivity (S/cm)",
    "Resistivity (mOhm·cm)",
    "Diffusivity (W/m·K)",
    "Figure of Merit",
    "Intensity (a.u.)",
    "Power Factor (mW/m·K²)",
    "Normalized Signal",
    "Efficiency (%)",
    "Specific Heat (J/g·K)",
]

_LEGEND_POOLS = [
    ["x = 0", "x = 0.01", "x = 0.02", "x = 0.04", "x = 0.06", "x = 0.08", "x = 0.10", "x = 0.12", "x = 0.15", "x = 0.20"],
    ["0 at.%", "1 at.%", "2 at.%", "3 at.%", "5 at.%", "8 at.%", "10 at.%", "12 at.%", "15 at.%", "20 at.%"],
    ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"],
    ["Sample A", "Sample B", "Sample C", "Sample D", "Sample E", "Sample F", "Sample G", "Sample H", "Sample I", "Sample J"],
    ["Pristine", "0.5 mol%", "1.0 mol%", "2.0 mol%", "3.0 mol%", "5.0 mol%", "7.5 mol%", "10 mol%", "12 mol%", "15 mol%"],
    ["As-cast", "Annealed 1h", "Annealed 4h", "Annealed 8h", "SPS 700K", "SPS 800K", "SPS 850K", "SPS 900K", "HP 750K", "HP 850K"],
    ["0.00", "0.05", "0.10", "0.15", "0.20", "0.30", "0.40", "0.50", "0.60", "0.80"],
    ["Run 1", "Run 2", "Run 3", "Run 4", "Run 5", "Run 6", "Run 7", "Run 8", "Run 9", "Run 10"],
]


def _safe_font(family: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return load_font(family, size)
    except Exception:
        return load_font("DejaVu Sans", size)


def _draw_rotated_y_title(base: Image.Image, text: str, font: ImageFont.FreeTypeFont, x_center: int, y_center: int, color: tuple[int, int, int]) -> None:
    """Render an authentic 90-degree CCW vertical Y-axis title centered at (x_center, y_center)."""
    tmp = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = max(1, bbox[2] - bbox[0] + 6), max(1, bbox[3] - bbox[1] + 6)
    txt_img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt_img)
    td.text((3 - bbox[0], 3 - bbox[1]), text, fill=(*color, 255), font=font)
    rot = txt_img.rotate(90, expand=True)
    px = max(2, int(round(x_center - rot.width / 2)))
    py = max(2, min(base.height - rot.height - 2, int(round(y_center - rot.height / 2))))
    base.paste(rot, (px, py), rot)


def _format_tick(v: float, span: float) -> str:
    if abs(v) < 1e-9:
        return "0" if span >= 5 else "0.0"
    if span >= 50:
        return f"{int(round(v))}"
    if span >= 5:
        return f"{v:.0f}" if abs(v - round(v)) < 0.04 else f"{v:.1f}"
    if span >= 0.5:
        return f"{v:.1f}" if abs(v * 10 - round(v * 10)) < 0.04 else f"{v:.2f}"
    return f"{v:.2f}"


def _draw_marker_rgb_and_masks(
    image: np.ndarray,
    owner: np.ndarray,
    vis_mask: np.ndarray,
    geo_mask: np.ndarray,
    center: tuple[int, int],
    style: int,
    radius: int,
    filled: bool,
    color: tuple[int, int, int],
    panel_rgb: tuple[int, int, int],
    rec_id: int,
    plot_bounds: tuple[int, int, int, int],
    edge_w: int = 1,
) -> None:
    """Draw a crisp OriginPro geometric marker (filled or white-filled hollow) onto RGB, owner, and masks."""
    cx, cy = int(center[0]), int(center[1])
    l, t, r, b = plot_bounds
    h, w = image.shape[:2]
    pad = radius + edge_w + 1
    x0, y0 = max(l, cx - pad), max(t, cy - pad)
    x1, y1 = min(r + 1, cx + pad + 1), min(b + 1, cy + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    lh, lw = y1 - y0, x1 - x0
    lcx, lcy = cx - x0, cy - y0

    fill_layer = np.zeros((lh, lw), np.uint8)
    edge_layer = np.zeros((lh, lw), np.uint8)

    if style == 0:  # circle
        cv2.circle(fill_layer, (lcx, lcy), radius, 1, -1)
        cv2.circle(edge_layer, (lcx, lcy), radius, 1, edge_w)
    elif style == 1:  # square
        cv2.rectangle(fill_layer, (lcx - radius, lcy - radius), (lcx + radius, lcy + radius), 1, -1)
        cv2.rectangle(edge_layer, (lcx - radius, lcy - radius), (lcx + radius, lcy + radius), 1, edge_w)
    elif style == 2:  # up triangle
        pts = np.array([[lcx, lcy - radius], [lcx - radius, lcy + radius], [lcx + radius, lcy + radius]], np.int32)
        cv2.fillConvexPoly(fill_layer, pts, 1)
        cv2.polylines(edge_layer, [pts], True, 1, edge_w)
    elif style == 3:  # down triangle
        pts = np.array([[lcx - radius, lcy - radius], [lcx + radius, lcy - radius], [lcx, lcy + radius]], np.int32)
        cv2.fillConvexPoly(fill_layer, pts, 1)
        cv2.polylines(edge_layer, [pts], True, 1, edge_w)
    elif style == 4:  # diamond
        pts = np.array([[lcx, lcy - radius], [lcx + radius, lcy], [lcx, lcy + radius], [lcx - radius, lcy]], np.int32)
        cv2.fillConvexPoly(fill_layer, pts, 1)
        cv2.polylines(edge_layer, [pts], True, 1, edge_w)
    else:  # left triangle / pentagon-like
        pts = np.array([[lcx - radius, lcy], [lcx + radius, lcy - radius], [lcx + radius, lcy + radius]], np.int32)
        cv2.fillConvexPoly(fill_layer, pts, 1)
        cv2.polylines(edge_layer, [pts], True, 1, edge_w)

    solid = fill_layer > 0
    outline = edge_layer > 0
    sub_img = image[y0:y1, x0:x1]
    sub_own = owner[y0:y1, x0:x1]

    if filled:
        paint = solid | outline
        sub_img[paint] = color
        sub_own[paint] = rec_id
        vis_mask[y0:y1, x0:x1] |= paint.astype(np.uint8)
        geo_mask[y0:y1, x0:x1] |= paint.astype(np.uint8)
    else:
        # Hollow OriginPro marker: crisp white interior occluding the connecting line + colored border!
        sub_img[solid] = panel_rgb
        sub_img[outline] = color
        sub_own[solid | outline] = rec_id
        vis_mask[y0:y1, x0:x1] |= (solid | outline).astype(np.uint8)
        geo_mask[y0:y1, x0:x1] |= (solid | outline).astype(np.uint8)


def _draw_dashed_polyline(layer: np.ndarray, pts: np.ndarray, thickness: int, dash_len: int, gap_len: int) -> None:
    if dash_len <= 0:
        cv2.polylines(layer, [pts], False, 1, thickness)
        return
    phase = 0.0
    period = float(dash_len + gap_len)
    for a, b in zip(pts[:-1], pts[1:]):
        d = b.astype(np.float64) - a.astype(np.float64)
        length = float(np.hypot(d[0], d[1]))
        if length < 1e-6:
            continue
        s = 0.0
        while s < length - 1e-6:
            at = phase % period
            ink = at < dash_len
            chunk = min(length - s, (dash_len if ink else period) - at)
            if chunk < 1e-6:
                phase += 1e-5
                continue
            if ink:
                p0 = tuple(np.rint(a + d * (s / length)).astype(int))
                p1 = tuple(np.rint(a + d * ((s + chunk) / length)).astype(int))
                cv2.line(layer, p0, p1, 1, thickness)
            s += chunk
            phase += chunk


def _resample_polyline_dense(pts: np.ndarray, max_step_px: float = 2.5) -> np.ndarray:
    """Densely interpolate polyline vertices so every segment has <= max_step_px spacing."""
    if len(pts) < 2:
        return pts.astype(np.int32)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        dist = float(np.hypot(float(b[0] - a[0]), float(b[1] - a[1])))
        n_steps = max(1, int(np.ceil(dist / max_step_px)))
        ts = np.linspace(0.0, 1.0, n_steps, endpoint=False)
        for t in ts:
            out.append([int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))])
    out.append([int(pts[-1][0]), int(pts[-1][1])])
    return np.asarray(out, dtype=np.int32)


def _generate_scientific_curves(
    rng: np.random.Generator, n_series: int, is_scatter: bool, *, dense_marker_curve: bool = False, many_series: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate 1..10 realistic smooth/peaked/monotonic/crossing scientific curves in normalized [0,1]x[0,1]."""
    archetype = int(rng.integers(6))
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    # Shared or slightly varied x-range across curves (realistic experimental T sweeps).
    base_x0 = float(rng.uniform(0.02, 0.14))
    base_x1 = float(rng.uniform(0.84, 0.98))
    if dense_marker_curve:
        base_n = int(rng.integers(34, 145))
    elif many_series:
        base_n = int(rng.integers(12, 48))
    else:
        base_n = int(rng.integers(8, 28) if is_scatter else rng.integers(7, 22))

    for si in range(n_series):
        frac = si / max(1, n_series - 1) if n_series > 1 else 0.5
        if dense_marker_curve:
            n_pts = int(np.clip(base_n + int(rng.integers(-8, 9)), 28, 160))
        elif many_series:
            n_pts = int(np.clip(base_n + int(rng.integers(-4, 5)), 9, 56))
        else:
            n_pts = int(np.clip(base_n + int(rng.integers(-2, 3)), 6, 30))
        x0 = float(np.clip(base_x0 + rng.uniform(-0.03, 0.05), 0.02, 0.30))
        x1 = float(np.clip(base_x1 + rng.uniform(-0.06, 0.02), max(x0 + 0.35, 0.55), 0.98))
        xs = np.linspace(x0, x1, n_pts)
        if not dense_marker_curve and rng.random() < 0.45:
            jitter = rng.uniform(-0.012, 0.012, size=n_pts)
            jitter[0] = jitter[-1] = 0.0
            xs = np.sort(np.clip(xs + jitter, 0.02, 0.98))
        elif dense_marker_curve and rng.random() < 0.35:
            # Slightly non-uniform instrument sweep spacing (finer near low T, coarser at high T)
            gamma = float(rng.uniform(0.75, 1.35))
            xs = x0 + (x1 - x0) * (np.linspace(0.0, 1.0, n_pts) ** gamma)
        u = (xs - x0) / max(1e-6, x1 - x0)

        if archetype == 0:
            # Rising to peak & slight rollover (ZT(T) / PF(T) archetype)
            peak_pos = float(rng.uniform(0.55, 0.92))
            amp = float(0.28 + 0.55 * (0.25 + 0.75 * frac) + rng.uniform(-0.06, 0.06))
            y0 = float(rng.uniform(0.04, 0.18))
            ys = y0 + amp * np.exp(-((u - peak_pos) / float(rng.uniform(0.38, 0.72))) ** 2) * (0.2 + 0.8 * u**0.65)
        elif archetype == 1:
            # Monotonic 1/T decay (kappa(T) / sigma(T) archetype)
            start = float(0.32 + 0.55 * frac + rng.uniform(-0.05, 0.05))
            decay = float(rng.uniform(0.35, 0.78))
            power = float(rng.uniform(0.7, 1.6))
            ys = start * (1.0 - decay * (u**power)) + float(rng.uniform(0.02, 0.10))
        elif archetype == 2:
            # Monotonic rise (rho(T) / |S(T)| archetype, parallel bundle)
            base_off = float(0.06 + 0.46 * frac + rng.uniform(-0.04, 0.04))
            slope = float(rng.uniform(0.22, 0.44))
            curve_p = float(rng.uniform(0.65, 1.45))
            ys = base_off + slope * (u**curve_p)
        elif archetype == 3:
            # Crossing curves (e.g. phase transition / bipolar conduction crossover)
            a = float(rng.uniform(0.10, 0.88))
            b = float(rng.uniform(0.10, 0.88))
            bend = float(rng.uniform(-0.35, 0.35))
            ys = a * (1.0 - u) + b * u + bend * u * (1.0 - u)
        elif archetype == 4:
            # Bell / dome curve peaking in mid-domain
            mu = float(rng.uniform(0.32, 0.68))
            sig = float(rng.uniform(0.20, 0.42))
            h_amp = float(0.25 + 0.58 * frac + rng.uniform(-0.06, 0.06))
            ys = 0.06 + h_amp * np.exp(-0.5 * ((u - mu) / sig) ** 2)
        else:
            # S-shaped / sigmoidal rise or drop
            k_sig = float(rng.uniform(4.0, 9.0)) * (1.0 if rng.random() < 0.5 else -1.0)
            mid = float(rng.uniform(0.30, 0.70))
            lo = float(rng.uniform(0.06, 0.25) + 0.12 * frac)
            hi = float(np.clip(lo + rng.uniform(0.25, 0.55), 0.35, 0.94))
            s_val = 1.0 / (1.0 + np.exp(-k_sig * (u - mid)))
            ys = lo + (hi - lo) * s_val

        # Add tiny realistic experimental measurement noise
        ys = ys + rng.normal(0.0, float(rng.uniform(0.004, 0.018)), size=n_pts)
        ys = np.clip(ys, 0.03, 0.96)
        curves.append((xs, ys))
    return curves


def render_originpro_chart(index: int, mode: str, seed_base: int = 20261213, *, source_dataset: str = "synthetic_originpro_curve_v2", id_prefix: str = "syn-origpro", include_distractor_ticks: bool = False) -> tuple[np.ndarray, dict]:
    """Render one OriginPro-style scientific chart across v2 & v3 modes.

    Supported modes:
      - originpro_marker_line: connected marker-line scientific curves (1..6 series)
      - originpro_clean_line: clean continuous/dashed multi-curves (1..6 series)
      - originpro_marker_scatter: discrete sparse scatter markers (1..5 series)
      - originpro_dense_marker_curve: dense marker-only trajectories (32..160 touching/tight markers/curve,
        80% no connecting line, 55% monochrome symbol-differentiated, supervised as kind='curve')
      - originpro_many_mono_line: high-multiplicity (5..10 series) monochrome & colored marker/dash curves
    """
    rng = np.random.default_rng(seed_base + index * 1013)
    is_scatter = mode == "originpro_marker_scatter"
    is_dense_marker = mode == "originpro_dense_marker_curve"
    is_many_mono = mode == "originpro_many_mono_line"
    has_markers = mode in ("originpro_marker_line", "originpro_marker_scatter", "originpro_dense_marker_curve") or (
        is_many_mono and rng.random() < 0.78
    )
    # In dense_marker_curve mode, 80% have NO connecting line at all (pure packed marker ribbons like
    # OriginPro symbol-only sweeps); 20% have a hair-thin 1px line connecting dense markers.
    draw_connecting_line = (not is_scatter) and ((not is_dense_marker) or (rng.random() < 0.20))

    # Realistic journal figure resolutions & aspect ratios (including 28% compact subplot/inset sizes in v3 modes).
    compact_panel = (is_dense_marker or is_many_mono) and (rng.random() < 0.28)
    if compact_panel:
        width = int(rng.integers(280, 480))
        aspect = float(rng.uniform(0.95, 1.48))
        height = int(np.clip(round(width / aspect), 220, 420))
    else:
        width = int(rng.integers(420, 980))
        aspect = float(rng.uniform(1.02, 1.56))
        height = int(np.clip(round(width / aspect), 310, 780))

    fontsize = int(np.clip(round(rng.uniform(10.5, 16.5) * (min(width, height) / 480.0)), 9, 20))
    fam = str(rng.choice(_FONT_FAMILIES))
    tick_font = _safe_font(fam, fontsize)
    title_font = _safe_font(fam, min(22, fontsize + int(rng.choice([1, 2]))))
    leg_font = _safe_font(fam, max(8, fontsize - int(rng.choice([0, 1, 2]))))

    # Realistic curve counts per mode
    if is_scatter:
        n_series = int(rng.choice([1, 2, 2, 3, 3, 4, 4, 5]))
    elif is_dense_marker:
        n_series = int(rng.choice([1, 2, 2, 3, 3, 3, 4, 4, 5, 6]))
    elif is_many_mono:
        n_series = int(rng.choice([5, 6, 6, 7, 7, 8, 8, 9, 10]))
    else:
        n_series = int(rng.choice([1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6]))

    # Choose numeric x/y domains for realistic tick labels
    x_domains = [
        (300.0, 800.0, 6), (300.0, 900.0, 7), (300.0, 1000.0, 8), (200.0, 700.0, 6),
        (0.0, 600.0, 7), (0.0, 700.0, 8), (50.0, 350.0, 7), (100.0, 600.0, 6),
        (300.0, 700.0, 5), (250.0, 850.0, 7), (0.0, 100.0, 6), (0.0, 10.0, 6),
    ]
    x_min, x_max, n_tx = x_domains[int(rng.integers(len(x_domains)))]
    y_domains = [
        (0.0, 1.2, 7), (0.0, 1.6, 5), (0.0, 2.0, 6), (0.0, 0.8, 5), (0.0, 0.5, 6),
        (0.0, 4.0, 5), (0.0, 6.0, 7), (0.0, 8.0, 5), (0.0, 10.0, 6), (0.0, 40.0, 5),
        (0.0, 300.0, 7), (1.0, 5.0, 5), (2.0, 7.0, 6), (100.0, 1800.0, 6),
        (-250.0, -50.0, 5), (-320.0, -120.0, 6), (-180.0, -40.0, 8), (-200.0, 400.0, 7),
    ]
    y_min, y_max, n_ty = y_domains[int(rng.integers(len(y_domains)))]
    x_span = x_max - x_min
    y_span = y_max - y_min
    x_tick_vals = np.linspace(x_min, x_max, n_tx)
    y_tick_vals = np.linspace(y_min, y_max, n_ty)
    x_tick_texts = [_format_tick(float(v), x_span) for v in x_tick_vals]
    y_tick_texts = [_format_tick(float(v), y_span) for v in y_tick_vals]

    # Size margins accurately so rotated Y-title & tick labels never clip!
    max_yl_len = max(len(s) for s in y_tick_texts)
    has_y_title = rng.random() < 0.92
    has_x_title = rng.random() < 0.94
    left_pad = int(fontsize * (0.62 * max_yl_len + (2.6 if has_y_title else 1.2)))
    l = int(np.clip(max(left_pad, width * rng.uniform(0.14, 0.22)), 58, int(width * 0.30)))
    r = int(width * rng.uniform(0.91, 0.965)) - 1
    t = int(height * rng.uniform(0.045, 0.115))
    bot_pad = int(fontsize * (3.1 if has_x_title else 1.8))
    b = int(np.clip(min(height - bot_pad, height * rng.uniform(0.77, 0.85)), int(height * 0.68), height - 38)) - 1
    pw, ph = r - l + 1, b - t + 1

    bg_rgb = WHITE if rng.random() < 0.93 else (250, 250, 248)
    panel_rgb = bg_rgb
    ink_val = int(rng.integers(5, 38))
    ink = (ink_val, ink_val, ink_val)
    base = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(base)

    # OriginPro axis style: predominantly full 4-sided thin box + inward major & minor ticks!
    framed = rng.random() < 0.86
    thickness = 1 if rng.random() < 0.68 else 2
    tick_dir = str(rng.choice(["in", "in", "in", "in", "in", "in", "both", "out"]))
    major_len = int(np.clip(round(rng.uniform(4.5, 8.0) * (min(width, height) / 480.0)), 4, 9))
    minor_len = max(2, min(major_len - 2, int(round(major_len * rng.uniform(0.42, 0.55)))))
    outer_maj = major_len if tick_dir != "in" else 0
    inner_maj = major_len if tick_dir != "out" else 0
    outer_min = minor_len if tick_dir != "in" else 0
    inner_min = minor_len if tick_dir != "out" else 0
    has_minor = rng.random() < 0.68
    mirror_top_right = framed and (rng.random() < 0.64)
    grid_on = rng.random() < 0.16

    # 50% corner-aligned ticks, 50% slightly inset ticks (matching real OriginPro axis padding)
    inset_x = int(round(pw * rng.uniform(0.03, 0.08))) if rng.random() < 0.50 else 0
    inset_y = int(round(ph * rng.uniform(0.03, 0.08))) if rng.random() < 0.50 else 0
    ticks_x = np.linspace(l + inset_x, r - inset_x, n_tx).round().astype(int)
    ticks_y = np.linspace(b - inset_y, t + inset_y, n_ty).round().astype(int)

    axis_layer = np.zeros((height, width), np.uint8)
    tick_layer = np.zeros((height, width), np.uint8)
    # Unlabeled minor ticks and mirrored top/right ticks are painted on RGB ONLY (excluded from tick_mask GT)
    # so ISeg explicitly learns to suppress unlabeled minor/mirror ticks and emit ONLY labeled major ticks!
    distractor_tick_layer = np.zeros((height, width), np.uint8)
    grid_layer = np.zeros((height, width), np.uint8)

    # Draw 4-sided OriginPro frame (or L-frame)
    cv2.line(axis_layer, (l, b), (r, b), 1, thickness)
    cv2.line(axis_layer, (l, b), (l, t), 1, thickness)
    if framed:
        cv2.line(axis_layer, (l, t), (r, t), 1, thickness)
        cv2.line(axis_layer, (r, t), (r, b), 1, thickness)

    x_anchors = []
    y_anchors = []

    # Bottom X labeled major ticks -> tick_layer GT; minor & top mirrored ticks -> distractor_tick_layer (RGB only)
    for i, (tx, txt) in enumerate(zip(ticks_x, x_tick_texts)):
        cv2.line(tick_layer, (int(tx), b + outer_maj), (int(tx), b - inner_maj), 1, thickness)
        if mirror_top_right:
            cv2.line(distractor_tick_layer, (int(tx), t - outer_maj), (int(tx), t + inner_maj), 1, thickness)
        if grid_on and l < int(tx) < r:
            cv2.line(grid_layer, (int(tx), b), (int(tx), t), 1, 1)
        draw.text((int(tx), b + outer_maj + 3), txt, fill=ink, font=tick_font, anchor="mt")
        x_anchors.append({"xy": [int(tx), int(b)], "text": txt, "major": True, "visible": True})
        if has_minor and i + 1 < len(ticks_x):
            mx = int(round(0.5 * (int(tx) + int(ticks_x[i + 1]))))
            cv2.line(distractor_tick_layer, (mx, b + outer_min), (mx, b - inner_min), 1, thickness)
            if mirror_top_right:
                cv2.line(distractor_tick_layer, (mx, t - outer_min), (mx, t + inner_min), 1, thickness)

    # Left Y labeled major ticks -> tick_layer GT; minor & right mirrored ticks -> distractor_tick_layer (RGB only)
    for i, (ty, txt) in enumerate(zip(ticks_y, y_tick_texts)):
        cv2.line(tick_layer, (l - outer_maj, int(ty)), (l + inner_maj, int(ty)), 1, thickness)
        if mirror_top_right:
            cv2.line(distractor_tick_layer, (r + outer_maj, int(ty)), (r - inner_maj, int(ty)), 1, thickness)
        if grid_on and t < int(ty) < b:
            cv2.line(grid_layer, (l, int(ty)), (r, int(ty)), 1, 1)
        draw.text((l - outer_maj - 4, int(ty)), txt, fill=ink, font=tick_font, anchor="rm")
        y_anchors.append({"xy": [int(l), int(ty)], "text": txt, "major": True, "visible": True})
        if has_minor and i + 1 < len(ticks_y):
            my = int(round(0.5 * (int(ty) + int(ticks_y[i + 1]))))
            cv2.line(distractor_tick_layer, (l - outer_min, my), (l + inner_min, my), 1, thickness)
            if mirror_top_right:
                cv2.line(distractor_tick_layer, (r + outer_min, my), (r - inner_min, my), 1, thickness)

    # Axis titles (including authentic 90-deg vertical Y-title beside left Y ticks!)
    if has_x_title:
        xt = str(_X_TITLES[int(rng.integers(len(_X_TITLES)))])
        draw.text(
            ((l + r) // 2, min(height - fontsize - 2, b + outer_maj + fontsize + 7)),
            xt,
            fill=ink,
            font=title_font,
            anchor="mt",
        )
    if has_y_title:
        yt = str(_Y_TITLES[int(rng.integers(len(_Y_TITLES)))])
        y_title_x = max(fontsize // 2 + 4, int(l - outer_maj - fontsize * (0.62 * max_yl_len + 1.25)))
        _draw_rotated_y_title(base, yt, title_font, y_title_x, (t + b) // 2, ink)

    # Optional panel corner tag like "(a)" or "b"
    if rng.random() < 0.24:
        draw.text((4, 3), str(rng.choice(["(a)", "(b)", "(c)", "a", "b"])), font=title_font, fill=ink)

    image = np.array(base)
    image[grid_layer != 0] = (212, 214, 218)
    image[(axis_layer | tick_layer | distractor_tick_layer) != 0] = ink

    # Pick palette: monochrome (55% dense_marker, 45% many_mono) vs OriginPro black-first vs vivid color
    mono_prob = 0.55 if is_dense_marker else (0.45 if is_many_mono else 0.0)
    is_monochrome = bool(rng.random() < mono_prob)
    if is_monochrome:
        pal = list(_MONOCHROME_PALETTES[int(rng.integers(len(_MONOCHROME_PALETTES)))])
    elif rng.random() < 0.65:
        pal = list(_ORIGINPRO_PALETTES[int(rng.integers(len(_ORIGINPRO_PALETTES)))])
        rest = pal[1:]
        rng.shuffle(rest)
        pal = [pal[0]] + rest
    else:
        pal = list(_COLOR_PALETTES[int(rng.integers(len(_COLOR_PALETTES)))])
        rng.shuffle(pal)
    colors = [tuple(pal[i % len(pal)]) for i in range(n_series)]

    leg_pool = _LEGEND_POOLS[int(rng.integers(len(_LEGEND_POOLS)))]
    ser_names = [leg_pool[i % len(leg_pool)] for i in range(n_series)]

    curves_norm = _generate_scientific_curves(
        rng, n_series, is_scatter=is_scatter, dense_marker_curve=is_dense_marker, many_series=is_many_mono
    )
    owner = np.zeros((height, width), np.int32)
    parents = []
    records = []
    series_styles = []
    all_pts_for_legend = []

    # 12 distinct (marker_shape, filled) combinations for monochrome & high-multiplicity series!
    combo_pool = [(s, fl) for fl in (True, False) for s in range(6)]
    rng.shuffle(combo_pool)
    marker_order = list(range(6))
    rng.shuffle(marker_order)
    hollow_mode = float(rng.random())
    global_radius = int(np.clip(round(rng.uniform(3.0, 5.8) * (min(width, height) / 480.0)), 3, 7))
    global_pen = 1 if (is_dense_marker or rng.random() < 0.60) else (2 if rng.random() < 0.85 else 3)

    for pid, (xs_n, ys_n) in enumerate(curves_norm):
        col = colors[pid]
        if is_monochrome or n_series > 6:
            m_style, m_filled = combo_pool[pid % len(combo_pool)]
        else:
            m_style = marker_order[pid % len(marker_order)]
            if hollow_mode < 0.50:
                m_filled = True
            elif hollow_mode < 0.72:
                m_filled = False
            else:
                m_filled = bool(pid % 2 == 0)
        m_rad = int(np.clip(global_radius + int(rng.choice([0, 0, 0, -1, 1])), 3, 7))
        pen = global_pen
        dash_len = 0
        gap_len = 0
        dash_prob = 0.38 if (is_many_mono and is_monochrome) else (0.24 if is_many_mono else 0.16)
        if draw_connecting_line and rng.random() < dash_prob:
            dash_len = int(rng.choice([2, 4, 6, 8]))
            gap_len = int(rng.choice([2, 3, 4, 5]))
        series_styles.append((m_style, m_rad, m_filled, pen, dash_len, gap_len))

        px = np.rint(l + xs_n * (pw - 1)).astype(np.int32)
        py = np.rint(b - ys_n * (ph - 1)).astype(np.int32)
        pts_xy = np.stack((px, py), axis=-1)
        all_pts_for_legend.append(pts_xy)
        begin = len(records)

        if is_scatter:
            for cx, cy in pts_xy.tolist():
                rec_id = len(records) + 1
                vis_full = np.zeros((height, width), np.uint8)
                geo_full = np.zeros((height, width), np.uint8)
                _draw_marker_rgb_and_masks(
                    image, owner, vis_full, geo_full,
                    (cx, cy), m_style, m_rad, m_filled, col, panel_rgb, rec_id,
                    (l, t, r, b), edge_w=1 if m_rad <= 4 else int(rng.choice([1, 2])),
                )
                x, y, ww, hh = cv2.boundingRect(vis_full | geo_full)
                if ww <= 0 or hh <= 0:
                    continue
                records.append((
                    [x, y, x + ww, y + hh],
                    geo_full[y : y + hh, x : x + ww],
                    {"id": rec_id, "parent_id": pid, "kind": "scatter", "center_xy": [int(cx), int(cy)]},
                ))
        else:
            rec_id = len(records) + 1
            stroke_layer = np.zeros((height, width), np.uint8)
            geo_layer = np.zeros((height, width), np.uint8)
            if draw_connecting_line:
                _draw_dashed_polyline(stroke_layer, pts_xy, pen, dash_len, gap_len)
                cv2.polylines(geo_layer, [pts_xy], False, 1, max(1, pen))
                # Clip stroke strictly inside plot box
                stroke_layer[:t, :] = 0
                stroke_layer[b + 1 :, :] = 0
                stroke_layer[:, :l] = 0
                stroke_layer[:, r + 1 :] = 0
                geo_layer[:t, :] = 0
                geo_layer[b + 1 :, :] = 0
                geo_layer[:, :l] = 0
                geo_layer[:, r + 1 :] = 0

                spix = stroke_layer > 0
                image[spix] = col
                owner[spix] = rec_id
            vis_layer = stroke_layer.copy()

            if has_markers:
                edge_w = 1 if m_rad <= 4 else int(rng.choice([1, 2]))
                for cx, cy in pts_xy.tolist():
                    _draw_marker_rgb_and_masks(
                        image, owner, vis_layer, geo_layer,
                        (cx, cy), m_style, m_rad, m_filled, col, panel_rgb, rec_id,
                        (l, t, r, b), edge_w=edge_w,
                    )

            x, y, ww, hh = cv2.boundingRect(vis_layer | geo_layer)
            if ww > 0 and hh > 0:
                dense_path = _resample_polyline_dense(pts_xy, max_step_px=2.5)
                records.append((
                    [x, y, x + ww, y + hh],
                    geo_layer[y : y + hh, x : x + ww],
                    {
                        "id": rec_id,
                        "parent_id": pid,
                        "kind": "curve",
                        "paths_xy": [dense_path.tolist()],
                    },
                ))

        boxes = [q[0] for q in records[begin:]]
        if not boxes:
            continue
        parents.append({
            "id": pid,
            "kind": "scatter" if is_scatter else "curve",
            "name": ser_names[pid],
            "color_rgb": list(col),
            "series_xyxy": union(boxes),
            "legend_xyxy": None,
            "legend_mask": None,
        })

    # Place OriginPro legend in the least-cluttered plot corner (88% of multi-series, 45% single-series)
    want_legend = bool(parents and rng.random() < (0.88 if len(parents) > 1 else 0.45))
    if want_legend:
        spacing = max(13, fontsize + 3)
        glyph_w = 24 if draw_connecting_line else 16
        max_name = max(len(p["name"]) for p in parents)
        n_cols = 2 if (len(parents) >= 6 and pw >= 320) else 1
        n_rows = (len(parents) + n_cols - 1) // n_cols
        col_w = int(glyph_w + fontsize * 0.62 * max_name + 12)
        leg_w = min(int(pw * (0.72 if n_cols == 2 else 0.52)), col_w * n_cols + 6)
        leg_h = min(int(ph * 0.65), spacing * n_rows + 6)
        col_w = max(glyph_w + 16, (leg_w - 6) // n_cols)
        pad_in = inner_maj + 8
        corners = [
            (l + pad_in, t + pad_in),
            (max(l + pad_in, r - leg_w - pad_in), t + pad_in),
            (l + pad_in, max(t + pad_in, b - leg_h - pad_in)),
            (max(l + pad_in, r - leg_w - pad_in), max(t + pad_in, b - leg_h - pad_in)),
        ]
        all_xy = np.concatenate(all_pts_for_legend, axis=0) if all_pts_for_legend else np.zeros((0, 2))
        best_corner = corners[0]
        best_occ = 10**9
        for cx0, cy0 in corners:
            cx1, cy1 = cx0 + leg_w, cy0 + leg_h
            if len(all_xy):
                occ = int(np.sum((all_xy[:, 0] >= cx0 - 4) & (all_xy[:, 0] <= cx1 + 4) & (all_xy[:, 1] >= cy0 - 4) & (all_xy[:, 1] <= cy1 + 4)))
            else:
                occ = 0
            if occ < best_occ:
                best_occ = occ
                best_corner = (cx0, cy0)
        lx = int(np.clip(best_corner[0], l + 6, max(l + 6, r - leg_w - 6)))
        ly = int(np.clip(best_corner[1], t + 6, max(t + 6, b - leg_h - 6)))
        lx1 = min(r - 4, lx + leg_w)
        ly1 = min(b - 4, ly + leg_h)

        if lx1 - lx >= glyph_w + 12 and ly1 - ly >= spacing + 4:
            image[ly:ly1, lx:lx1] = panel_rgb
            owner[ly:ly1, lx:lx1] = -1
            leg_pil = Image.fromarray(image)
            leg_draw = ImageDraw.Draw(leg_pil)
            if rng.random() < 0.52:
                leg_draw.rectangle((lx, ly, lx1 - 1, ly1 - 1), outline=ink)
            image = np.array(leg_pil)

            for item_i, parent in enumerate(parents):
                pid = parent["id"]
                m_style, m_rad, m_filled, pen, dash_len, gap_len = series_styles[pid]
                col_i = item_i // n_rows
                row_i = item_i % n_rows
                ry = ly + 3 + row_i * spacing
                mid_y = ry + spacing // 2
                gx0 = lx + 4 + col_i * col_w
                gx1 = min(lx1 - 4, gx0 + glyph_w)
                if mid_y >= ly1 - 2 or gx1 <= gx0 + 4:
                    continue
                g_vis = np.zeros((height, width), np.uint8)
                g_geo = np.zeros((height, width), np.uint8)
                col = tuple(parent["color_rgb"])
                if draw_connecting_line:
                    pts_g = np.array([[gx0, mid_y], [gx1, mid_y]], np.int32)
                    _draw_dashed_polyline(g_vis, pts_g, pen, dash_len, gap_len)
                    image[g_vis > 0] = col
                if has_markers:
                    mcx = (gx0 + gx1) // 2
                    lr = min(m_rad, max(2, spacing // 2 - 2))
                    dummy_own = np.zeros((height, width), np.int32)
                    _draw_marker_rgb_and_masks(
                        image, dummy_own, g_vis, g_geo,
                        (mcx, mid_y), m_style, lr, m_filled, col, panel_rgb, 1,
                        (lx, ly, lx1 - 1, ly1 - 1), edge_w=1,
                    )
                packed = pack(g_vis)
                if packed["bits"]:
                    parent["legend_mask"] = packed
                    parent["legend_xyxy"] = packed["xyxy"]

            leg_pil2 = Image.fromarray(image)
            leg_draw2 = ImageDraw.Draw(leg_pil2)
            for item_i, parent in enumerate(parents):
                col_i = item_i // n_rows
                row_i = item_i % n_rows
                ry = ly + 3 + row_i * spacing
                mid_y = ry + spacing // 2
                tx0 = lx + 4 + col_i * col_w + glyph_w + 5
                if mid_y < ly1 - 2 and tx0 < lx1 - 4:
                    leg_draw2.text((tx0, mid_y), parent["name"], fill=ink, font=leg_font, anchor="lm")
            image = np.array(leg_pil2)

    # Optional realistic mild PDF/journal JPEG compression (35% of charts)
    if rng.random() < 0.35:
        q = int(rng.integers(72, 93))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            image = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    children = []
    for (x0, y0, x1, y1), geo, rec in records:
        live = owner[y0:y1, x0:x1] == rec["id"]
        if not live.any():
            continue
        rec["visible_mask"] = pack(live, (x0, y0))
        rec["geometry_mask"] = pack(geo, (x0, y0))
        children.append(rec)

    # Re-filter parents to only those with live children
    live_pids = {c["parent_id"] for c in children}
    parents = [p for p in parents if p["id"] in live_pids]

    uncovered = (owner == 0).astype(np.uint8)
    guard = outer_maj + thickness
    sample_id = f"{id_prefix}-{index:05d}"
    gt = {
        "id": sample_id,
        "split": "train",
        "source_dataset": source_dataset,
        "source_id": sample_id,
        "source_group": sample_id,
        "mode": mode,
        "allow_rot90": False,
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
        "tick_mask": pack(((tick_layer | distractor_tick_layer) if include_distractor_ticks else tick_layer) & uncovered),
        "grid_mask": pack(grid_layer & uncovered & ~(axis_layer | tick_layer | distractor_tick_layer)),
        "axes": [
            {"dimension": "x", "side": "bottom", "kind": "markers", "anchors": x_anchors},
            {"dimension": "y", "side": "left", "kind": "markers", "anchors": y_anchors},
        ],
        "parents": parents,
        "children": children,
    }
    return image, gt


def _worker_render(args: tuple) -> dict:
    index, mode, out_root_str, seed_base, source_dataset, id_prefix, include_distractor_ticks = args
    out_root = Path(out_root_str)
    img, gt = render_originpro_chart(
        index, mode, seed_base=seed_base, source_dataset=source_dataset, id_prefix=id_prefix,
        include_distractor_ticks=include_distractor_ticks,
    )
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
        "source_dataset": source_dataset,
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
    n_marker_line: int = 5200,
    n_clean_line: int = 1400,
    n_marker_scatter: int = 1400,
    n_dense_marker_curve: int = 0,
    n_many_mono_line: int = 0,
    source_dataset: str = "synthetic_originpro_curve_v2",
    id_prefix: str = "syn-origpro",
    workers: int = 16,
    seed: int = 20261213,
    include_distractor_ticks: bool = False,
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
        ("originpro_marker_line", n_marker_line),
        ("originpro_clean_line", n_clean_line),
        ("originpro_marker_scatter", n_marker_scatter),
        ("originpro_dense_marker_curve", n_dense_marker_curve),
        ("originpro_many_mono_line", n_many_mono_line),
    ):
        for _ in range(count):
            tasks.append((idx, mode, str(out_dir), seed, source_dataset, id_prefix, include_distractor_ticks))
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
            "originpro_marker_line": n_marker_line,
            "originpro_clean_line": n_clean_line,
            "originpro_marker_scatter": n_marker_scatter,
            "originpro_dense_marker_curve": n_dense_marker_curve,
            "originpro_many_mono_line": n_many_mono_line,
        },
        "source_dataset": source_dataset,
        "seed": seed,
        "manifest_sha256": manifest_sha,
        "duration_seconds": round(time.monotonic() - started, 2),
    }
    (out_dir / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--marker-line", type=int, default=5200)
    parser.add_argument("--clean-line", type=int, default=1400)
    parser.add_argument("--marker-scatter", type=int, default=1400)
    parser.add_argument("--dense-marker-curve", type=int, default=0)
    parser.add_argument("--many-mono-line", type=int, default=0)
    parser.add_argument("--source-dataset", type=str, default="synthetic_originpro_curve_v2")
    parser.add_argument("--id-prefix", type=str, default="syn-origpro")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--include-distractor-ticks", action="store_true")
    args = parser.parse_args(argv)
    meta = generate_dataset(
        args.out_dir,
        n_marker_line=args.marker_line,
        n_clean_line=args.clean_line,
        n_marker_scatter=args.marker_scatter,
        n_dense_marker_curve=args.dense_marker_curve,
        n_many_mono_line=args.many_mono_line,
        source_dataset=args.source_dataset,
        id_prefix=args.id_prefix,
        workers=args.workers,
        seed=args.seed,
        include_distractor_ticks=args.include_distractor_ticks,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
