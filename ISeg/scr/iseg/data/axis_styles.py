"""Counterfactual axes drawn in the same coordinates as the original series painter."""

import cv2
import numpy as np

HARD_STYLES = (
    "broken",
    "isolated_ticks",
    "unmarked_grid",
    "top_right",
    "faint_minor",
    "categories",
    "print_scan",
)


def draw_axes(draw, label, plot, ticks_x, ticks_y, outer, inner, layers, style):
    """Draw labels on the PIL base and physical ink on three separate painter layers."""
    if style not in ("regular", *HARD_STYLES):
        raise ValueError(f"Unknown paired axis style: {style}")
    left, top, right, bottom = plot
    spine, tick, grid = layers
    axes = []
    for dim, major in [("x", ticks_x), ("y", ticks_y)]:
        vertical = dim == "y"
        far = style == "top_right"
        side = (
            ("right" if far else "left") if vertical else ("top" if far else "bottom")
        )
        normal = (right if far else left) if vertical else (top if far else bottom)
        sign = (1 if far else -1) if vertical else (-1 if far else 1)
        along = (top, bottom) if vertical else (left, right)
        kind = "markers"
        if style == "unmarked_grid":
            kind = "unmarked"
        elif style == "categories" and not vertical:
            kind = "separators"
        axis = dict(dimension=dim, side=side, kind=kind, anchors=[])
        axes.append(axis)

        def xy(position, perpendicular):
            return (
                (int(perpendicular), int(position))
                if vertical
                else (int(position), int(perpendicular))
            )

        def segment(layer, start, end):
            cv2.line(layer, start, end, 1, 1)

        if style not in ("isolated_ticks", "unmarked_grid"):
            lo, hi = along
            if style == "broken":
                for a in range(lo, hi + 1, 19):
                    segment(spine, xy(a, normal), xy(min(a + 6, hi), normal))
            else:
                segment(spine, xy(lo, normal), xy(hi, normal))
        positions = [(int(p), i) for i, p in enumerate(major)]
        if style == "faint_minor":
            positions.extend((int((a + b) / 2), None) for a, b in zip(major, major[1:]))
        for p, index in positions:
            major_tick = index is not None
            n_outer, n_inner = outer, inner
            if not major_tick:
                n_outer, n_inner = max(0, outer // 2), max(0, inner // 2)
            ends = [xy(p, normal + sign * n_outer), xy(p, normal - sign * n_inner)]
            if kind == "markers":
                segment(tick, *ends)
            if major_tick and style in ("unmarked_grid", "categories", "faint_minor"):
                opposite = (
                    (left if far else right) if vertical else (bottom if far else top)
                )
                segment(grid, xy(p, normal), xy(p, opposite))
            text, polygon = None, None
            if major_tick:
                if kind == "separators":
                    text = chr(65 + index)
                elif style == "faint_minor":
                    text = f"{round(100 * index / (len(major) - 1))}%"
                else:
                    text = f"{index / (len(major) - 1):.1f}"
                loc = xy(p, normal + sign * (outer + 3))
                align = ("lm" if far else "rm") if vertical else ("mb" if far else "mt")
                draw.text(loc, text, fill=(32, 32, 35), font=label, anchor=align)
                x0, y0, x1, y1 = draw.textbbox(loc, text, font=label, anchor=align)
                polygon = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            axis["anchors"].append(
                dict(
                    xy=list(xy(p, normal)),
                    text=text,
                    text_polygon=polygon,
                    major=major_tick,
                    stroke=ends,
                )
            )
    return axes


def print_scan(rgb, base, layers, owner):
    """The same degraded image with and without each layer tests visible native core pixels."""

    def encode(array):
        soft = cv2.GaussianBlur(array, (3, 3), 0.6)
        ok, stream = cv2.imencode(
            ".jpg",
            cv2.cvtColor(soft, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 58],
        )
        if not ok:
            raise ValueError("Unable to encode synthetic scan")
        return cv2.cvtColor(cv2.imdecode(stream, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    output = encode(rgb)
    measured = []
    for index, source in enumerate(layers):
        alternate = base.copy()
        if index != 2:
            alternate[layers[2].astype(bool)] = (198, 199, 201)
        for j in (0, 1):
            if j != index:
                alternate[layers[j].astype(bool)] = (32, 32, 35)
        alternate[owner != 0] = rgb[owner != 0]
        counterfactual = encode(alternate)
        delta = np.abs(counterfactual.astype(np.int16) - output).max(2)
        measured.append(source.astype(bool) & (owner == 0) & (delta >= 8))
    return output, measured


def visible_anchors(axes, uncovered, tick):
    for axis in axes:
        for anchor in axis["anchors"]:
            (x0, y0), (x1, y1) = anchor.pop("stroke")
            visible = uncovered[
                min(y0, y1) : max(y0, y1) + 1, min(x0, x1) : max(x0, x1) + 1
            ]
            anchor["visible"] = bool(
                axis["kind"] == "markers"
                and visible.any()
                and tick[anchor["xy"][1], anchor["xy"][0]]
                and uncovered[anchor["xy"][1], anchor["xy"][0]]
            )
            polygon = anchor["text_polygon"]
            anchor["text_visible"] = None
            if polygon:
                (x0, y0), _, (x1, y1), _ = polygon
                h, w = uncovered.shape
                anchor["text_visible"] = bool(
                    0 <= x0 < x1 <= w
                    and 0 <= y0 < y1 <= h
                    and uncovered[y0:y1, x0:x1].all()
                )
    return axes
