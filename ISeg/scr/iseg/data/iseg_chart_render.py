"""Render a chart and its task-specific integer-pixel labels in the same painter."""

import base64
from functools import lru_cache
from pathlib import Path
import zlib

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

try:
    from synthesis import appearance, style_v05 as upstream
except ModuleNotFoundError as exc:
    if exc.name != "synthesis":
        raise
    from importlib import import_module

    local = "database.database-f2d-test.scr.chart_foundation.synthesis"
    appearance = import_module(local + ".appearance")
    upstream = import_module(local + ".style_v05")

WHITE = (255, 255, 255)
INK = (32, 32, 35)
EMPTY = {"xyxy": [0, 0, 0, 0], "bits": ""}


def prewarm():
    upstream.ub_table()
    for group in (True, False):
        appearance.group_combos("matplotlib", group)


def pack(mask, origin=(0, 0)):
    x, y, w, h = cv2.boundingRect(np.asarray(mask, dtype=np.uint8))
    if not w:
        return EMPTY
    data = np.packbits(mask[y : y + h, x : x + w].reshape(-1))
    return dict(
        xyxy=[origin[0] + x, origin[1] + y, origin[0] + x + w, origin[1] + y + h],
        bits=base64.b64encode(zlib.compress(data, 1)).decode(),
    )


def union(boxes):
    a = np.array(boxes)
    return [
        int(a[:, 0].min()),
        int(a[:, 1].min()),
        int(a[:, 2].max()),
        int(a[:, 3].max()),
    ]


@lru_cache(2000)
def font(family, size):
    from matplotlib.font_manager import FontProperties, findfont

    return ImageFont.truetype(findfont(FontProperties(family=family)), size)


def register_fonts():
    from matplotlib.font_manager import fontManager

    for p in (Path(appearance.__file__).parent / "fonts").glob("*"):
        if p.suffix in (".ttf", ".otf"):
            fontManager.addfont(str(p))


def marker(layer, center, style, radius, filled):
    x, y = center
    w = -1 if filled else 1
    if style == 0:
        cv2.circle(layer, (x, y), radius, 1, w)
    elif style == 1:
        cv2.rectangle(layer, (x - radius, y - radius), (x + radius, y + radius), 1, w)
    else:
        offsets = (
            [(-radius, 0), (0, -radius), (radius, 0), (0, radius)]
            if style == 2
            else [(0, -radius), (-radius, radius), (radius, radius)]
        )
        verts = np.array(offsets, np.int32) + [x, y]
        verts = verts.astype("int32")
        if filled:
            cv2.fillConvexPoly(layer, verts, 1)
        else:
            cv2.polylines(layer, [verts], True, 1, 1)


def stroke(layer, points, thickness, dash):
    if not dash:
        cv2.polylines(layer, [points], False, 1, thickness)
        return
    phase = 0.0
    for a, b in zip(points[:-1], points[1:]):
        d = b - a
        length = np.hypot(*d)
        s = 0.0
        while s < length - 1e-8:
            at = phase % (dash + 4)
            ink = at < dash
            chunk = min(length - s, (dash if ink else dash + 4) - at)
            if chunk < 1e-8:
                phase += 1e-7
                continue
            if ink:
                v0 = np.rint(a + d * (s / length)).astype(int)
                v1 = np.rint(a + d * ((s + chunk) / length)).astype(int)
                cv2.line(layer, tuple(v0), tuple(v1), 1, thickness)
            s += chunk
            phase += chunk


def render(
    item,
    index,
    profiles,
    *,
    command_sink=None,
    legend_parent_ids=None,
    bar_layout=None,
    axis_style=None,
):
    rng = np.random.default_rng(index + 118138)
    series = item["series"]
    count = len(series)
    family = {"curve": "line", "bar": "bar", "scatter": "scatter"}[series[0]["kind"]]
    # Every second view adopts a real article's joint canvas, background and palette.
    # Content profiles for the simulation were sampled within the same paper-disjoint split.
    profile = None
    if index % 2:
        rows = profiles[item["split"]]
        profile = rows[int(rng.integers(len(rows)))]
    size = upstream.canvas(rng, family)
    aspect = profile["aspect_ratio"] if profile else size["fig_w_in"] / size["fig_h_in"]
    aspect = float(np.clip(aspect, 0.60, 2.35))
    width = int(np.clip(round(size["fig_w_in"] * size["dpi"]), 384, 840))
    height = int(np.clip(round(width / aspect), 240, 840))
    width = int(round(height * aspect))
    template, family_font, look = upstream.sample_template_font(
        rng, "matplotlib", "unseen" if item["split"] == "test" else "seen", family
    )
    fontsize = int(
        np.clip(
            round(
                upstream.fontsize_pt(rng, size["dpi"]) * size["dpi"] / 72 * width / 800
            ),
            9,
            21,
        )
    )
    label = font(family_font, fontsize)
    base = Image.new(
        "RGB", (width, height), tuple(profile["background_rgb"]) if profile else WHITE
    )
    draw = ImageDraw.Draw(base)
    l = int(max(fontsize * 3.3, width * rng.uniform(0.11, 0.22)))
    t = int(height * rng.uniform(0.12, 0.24))
    r = int(width * (1 - rng.uniform(0.04, 0.12))) - 1
    b = int(height * (1 - rng.uniform(0.15, 0.26))) - 1
    pw, ph = r - l + 1, b - t + 1
    template_grid = upstream.grid_template("matplotlib", template)
    grid_on = template_grid or (
        look == "excel" and rng.random() < upstream.P_EXCEL_GRID[family]
    )
    panel_color = (
        (238, 238, 240)
        if upstream.gray_panel("matplotlib", template)
        else base.getpixel((0, 0))
    )
    draw.rectangle((l, t, r, b), fill=panel_color)
    palette_name = str(rng.choice(list(appearance.PALETTES)))
    if look in upstream.LOOK_PALETTES and rng.random() < 0.72:
        palette_name = upstream.LOOK_PALETTES[look][0][0]
    palette = [ImageColor.getrgb(x) for x in appearance.PALETTES[palette_name]]
    gray = rng.random() < upstream.P_GRAY[family]
    if gray:
        palette = [ImageColor.getrgb(x) for x in upstream.GRAY_LEVELS]
    if profile:
        palette = [tuple(x) for x in profile["palette_rgb"]] or [INK]
        gray = profile["monochrome"]
    # Maintain contrast on the actual panel, including rare near-white empirical swatches.
    colors = [
        col
        if max(abs(a - bb) for a, bb in zip(col, panel_color)) > 45
        else tuple(int(a * 0.62) for a in col)
        for col in palette
    ]
    colors = [colors[i % len(colors)] for i in range(count)]
    ticks_x = np.linspace(l, r, int(rng.integers(3, 8))).round().astype(int)
    ticks_y = np.linspace(b, t, int(rng.integers(3, 8))).round().astype(int)
    tick_len = int(np.clip(fontsize * 0.38, 3, 8))
    direction = str(rng.choice(["in", "out", "both"]))
    outer = tick_len if direction != "in" else 0
    inner = tick_len if direction != "out" else 0
    if axis_style is None:
        for j, x in enumerate(ticks_x):
            draw.text(
                (int(x), b + outer + 2),
                f"{j / (len(ticks_x) - 1):.1f}",
                fill=INK,
                font=label,
                anchor="mt",
            )
        for j, y in enumerate(ticks_y):
            draw.text(
                (l - outer - 3, int(y)),
                f"{j / (len(ticks_y) - 1):.1f}",
                fill=INK,
                font=label,
                anchor="rm",
            )
    draw.text(
        ((l + r) // 2, b + outer + fontsize + 6),
        str(
            rng.choice(
                [
                    "Time (normalized)",
                    "Relative concentration",
                    "Normalized position",
                    "Distance (scaled)",
                    "Fraction",
                ]
            )
        ),
        font=label,
        fill=INK,
        anchor="mt",
    )
    if rng.random() < 0.75:
        draw.text(
            (l, max(0, t - fontsize - 6)),
            str(
                rng.choice(
                    [
                        "Relative response",
                        "Normalized intensity",
                        "Normalized signal",
                        "Response fraction",
                        "Relative density",
                    ]
                )
            ),
            font=label,
            fill=INK,
            anchor="lt",
        )
    if rng.random() < 0.45:
        draw.text(
            (3, 2),
            str(rng.choice(["(a)", "(b)", "A", "B", "C", "(i)"])),
            font=font(family_font, fontsize + 2),
            fill=INK,
        )
    if rng.random() < 0.32:
        # Distractors such as neighboring panel borders and color keys occupy margins.
        xx = int(rng.integers(max(r + 2, width - 18), width))
        draw.line(
            (xx, t, xx, int(b * rng.uniform(0.6, 1))),
            fill=INK,
            width=int(rng.integers(1, 3)),
        )
        if xx + 3 < width:
            draw.rectangle((xx + 2, t, width - 1, t + fontsize), fill=colors[-1])
    axis, tick, grid = [np.zeros((height, width), np.uint8) for _ in range(3)]
    thickness = int(rng.choice([1, 1, 1, 2]))
    framed = look in ("rbase", "matlab", "spss") or rng.random() < 0.22
    if axis_style is not None:
        from .axis_styles import draw_axes

        axes = draw_axes(
            draw,
            label,
            (l, t, r, b),
            ticks_x,
            ticks_y,
            outer,
            inner,
            (axis, tick, grid),
            axis_style,
        )
    else:
        cv2.line(axis, (l, b), (r, b), 1, thickness)
        cv2.line(axis, (l, b), (l, t), 1, thickness)
        if framed:
            cv2.line(axis, (l, t), (r, t), 1, thickness)
            cv2.line(axis, (r, t), (r, b), 1, thickness)
        for x in ticks_x:
            cv2.line(tick, (x, b + outer), (x, b - inner), 1, thickness)
            if grid_on and look != "excel":
                cv2.line(grid, (x, b), (x, t), 1, 1)
        for y in ticks_y:
            cv2.line(tick, (l - outer, y), (l + inner, y), 1, thickness)
            if grid_on:
                cv2.line(grid, (l, y), (r, y), 1, 1)
    image = np.array(base)
    image[grid != 0] = (198, 199, 201)
    image[(axis | tick) != 0] = (158, 158, 160) if axis_style == "faint_minor" else INK
    owner = np.zeros((height, width), np.int32)
    parents = []
    records = []
    styles = []

    def draw_instance(parent_id, kind, box, paint, geo, props):
        x, y, x1, y1 = box
        pix = paint.astype(bool)
        n = len(records) + 1
        image[y:y1, x:x1][pix] = colors[parent_id]
        owner[y:y1, x:x1][pix] = n
        records.append((box, geo, dict(id=n, parent_id=parent_id, kind=kind, **props)))

    def points(values):
        return np.rint(np.array(values) * [pw - 1, ph - 1] + [l, t]).astype(np.int32)

    placed_bars = bar_layout(series, (l, t, pw, ph)) if bar_layout is not None else None
    for pid, ser in enumerate(series):
        kind = ser["kind"]
        begin = len(records)
        style = pid % 4 if gray else int(rng.integers(4))
        radius = int(rng.integers(2, 6))
        filled = rng.random() < (0.65 if gray else 0.83)
        pen = int(rng.integers(1, 4))
        dash = int(rng.choice([0, 0, 0, 4, 8]))
        styles.append((style, radius, filled, pen, dash))
        if kind == "curve":
            paths = [points(seg) for seg in ser["segments"]]
            paint = np.zeros((ph, pw), np.uint8)
            geo = np.zeros_like(paint)
            for path in paths:
                xy = path - np.array([l, t], np.int32)
                stroke(paint, xy, pen, dash)
                cv2.polylines(geo, [xy], False, 1, 1)
            x, y, ww, hh = cv2.boundingRect(paint | geo)
            draw_instance(
                pid,
                kind,
                [l + x, t + y, l + x + ww, t + y + hh],
                paint[y : y + hh, x : x + ww],
                geo[y : y + hh, x : x + ww],
                dict(paths_xy=[p.tolist() for p in paths]),
            )
        if kind == "scatter":
            for cx, cy in points(ser["points"]).tolist():
                x, y = max(l, cx - radius), max(t, cy - radius)
                x1, y1 = min(r + 1, cx + radius + 1), min(b + 1, cy + radius + 1)
                paint = np.zeros((y1 - y, x1 - x), np.uint8)
                geo = np.zeros_like(paint)
                marker(paint, (cx - x, cy - y), style, radius, filled)
                marker(geo, (cx - x, cy - y), style, radius, True)
                draw_instance(
                    pid, kind, [x, y, x1, y1], paint, geo, dict(center_xy=[cx, cy])
                )
        if kind == "bar":
            ori = ser["orientation"]
            for ci, bb in enumerate(ser["boxes"]):
                relation = {}
                if placed_bars is None:
                    (x, y), (xx, yy) = points(np.array(bb).reshape(2, 2)).tolist()
                else:
                    (x, y, xx, yy), relation = placed_bars[pid][ci]
                paint = np.ones((yy - y + 1, xx - x + 1), np.uint8)
                geo = np.zeros_like(paint)
                if ori == "vertical":
                    geo[[0, -1], :] = 1
                    ends = [[x, y, xx, y], [x, yy, xx, yy]]
                else:
                    geo[:, [0, -1]] = 1
                    ends = [[x, y, x, yy], [xx, y, xx, yy]]
                draw_instance(
                    pid,
                    kind,
                    [x, y, xx + 1, yy + 1],
                    paint,
                    geo,
                    dict(orientation=ori, ends_xyxy=ends, **relation),
                )
        boxes = [q[0] for q in records[begin:]]
        parents.append(
            dict(
                id=pid,
                kind=kind,
                series_xyxy=union(boxes),
                legend_xyxy=None,
                legend_mask=None,
            )
        )
    # Permit arbitrary numbers of observable series without legend supervision.
    want_legend = bool(rng.random() < (0.45 if count == 1 else 0.73))
    legend_ids = list(range(count)) if want_legend else []
    if legend_parent_ids is not None:
        legend_ids = list(legend_parent_ids)
        if len(set(legend_ids)) != len(legend_ids) or any(
            i < 0 or i >= count for i in legend_ids
        ):
            raise ValueError("Invalid subset of legend series")
    if legend_ids:
        spacing = max(12, fontsize + 3)
        ww = min(width // 2, fontsize * 6 + 8)
        hh = spacing * len(legend_ids) + 4
        xx = int(
            rng.choice(
                [l + 3, max(l + 3, r - ww - 2), min(width - ww - 2, l + pw // 2)]
            )
        )
        yy = int(rng.choice([t + 2, max(1, b - hh - 2), max(1, t - hh - 3)]))
        yy = min(height - hh - 1, max(0, yy))
        x1 = xx + ww
        y1 = yy + hh
        bg = tuple(panel_color)
        image[yy:y1, xx:x1] = bg
        owner[yy:y1, xx:x1] = -1
        frame = rng.random() < 0.55
        legends = Image.fromarray(image)
        artist = ImageDraw.Draw(legends)
        if frame:
            artist.rectangle((xx, yy, x1 - 1, y1 - 1), outline=(90, 90, 90))
        for row, pid in enumerate(legend_ids):
            parent = parents[pid]
            y = yy + 2 + row * spacing
            glyph = np.zeros((spacing, 25), np.uint8)
            sty, rad, fill, pen, dash = styles[pid]
            kind = parent["kind"]
            mid = spacing // 2
            if kind == "scatter":
                marker(glyph, (12, mid), sty, rad, fill)
            elif kind == "curve":
                stroke(glyph, np.array([[2, mid], [22, mid]], np.int32), pen, dash)
            else:
                cv2.rectangle(glyph, (4, mid - 3), (20, mid + 3), 1, -1)
            artist.bitmap((xx + 2, y), Image.fromarray(glyph * 255), fill=colors[pid])
            artist.text(
                (xx + 29, y + mid),
                f"{chr(65 + pid)}",
                font=label,
                fill=INK,
                anchor="lm",
            )
            packed = pack(glyph, (xx + 2, y))
            parent.update(legend_mask=packed, legend_xyxy=packed["xyxy"])
        image = np.asarray(legends)
    if axis_style == "print_scan":
        from .axis_styles import print_scan

        image, (axis, tick, grid) = print_scan(
            image, np.asarray(base), (axis, tick, grid), owner
        )
    children = []
    for (x, y, x1, y1), geo, rec in records:
        live = owner[y:y1, x:x1] == rec["id"]
        if rec["kind"] == "bar":
            if axis_style is not None:
                rec["body_mask"] = pack(live, (x, y))
            rec["boundary_mask"] = pack(live & geo.astype(bool), (x, y))
        else:
            rec.update(visible_mask=pack(live, (x, y)), geometry_mask=pack(geo, (x, y)))
        children.append(rec)
    # Child and legend occlusion is excluded from physical visible axis/tick labels.
    uncovered = (owner == 0).astype(np.uint8)
    guard = outer + thickness
    gt = dict(
        width=width,
        height=height,
        plot_xyxy=[l, t, r + 1, b + 1],
        coordinate_xyxy=[
            max(0, l - guard),
            max(0, t - guard),
            min(width, r + guard + 1),
            min(height, b + guard + 1),
        ],
        axis_mask=pack(axis & uncovered),
        tick_mask=pack(tick & uncovered),
        grid_mask=pack(grid & uncovered & ~(axis | tick)),
        parents=parents,
        children=children,
        tick_direction=direction,
        template=template,
        font_family=family_font,
        look=look,
        palette_source="starry"
        if profile
        else ("upstream-gray" if gray else palette_name),
        starry_profile_id=profile["target_id"] if profile else None,
    )
    if axis_style is not None:
        from .axis_styles import visible_anchors

        gt.update(axes=visible_anchors(axes, uncovered, tick), axis_style=axis_style)
    if command_sink is not None:
        for parent, series_data, color, style in zip(parents, series, colors, styles):
            command_sink(parent, color, style, series_data.get("orientation"))
    return image, gt
