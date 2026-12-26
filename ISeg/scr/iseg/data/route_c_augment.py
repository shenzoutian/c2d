"""Deterministic strong-data online augmentations for ISeg Route-C (ISeg-V5).

Includes:
- ``rot90_cw_sample``: exact 90-degree clockwise geometric transform (vertical <-> horizontal bar).
- ``add_error_bar_distractors``: procedural I-beam / T-cap error bars drawn on RGB only (GT unchanged).
- ``apply_monochrome_augmentation``: grayscale / print-monochrome multi-series augmentation (GT unchanged).
"""
from __future__ import annotations

import base64
import copy
import zlib

import cv2
import numpy as np
import torch

from .iseg_chart_render import EMPTY


def _rot90_cw_packed_mask(field: dict | None, old_h: int) -> dict | None:
    """Rotate a packed tight-crop bitmask 90 degrees clockwise without full-canvas allocation."""
    if field is None:
        return None
    bits_str = field.get("bits") or ""
    x0, y0, x1, y1 = [int(v) for v in field.get("xyxy", [0, 0, 0, 0])]
    if not bits_str or x1 <= x0 or y1 <= y0:
        return dict(EMPTY)
    crop_h, crop_w = y1 - y0, x1 - x0
    count = crop_h * crop_w
    raw = zlib.decompress(base64.b64decode(bits_str, validate=True))
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), count=count, bitorder="big")
    crop = bits.reshape(crop_h, crop_w)
    rot_crop = np.ascontiguousarray(np.rot90(crop, k=-1))
    packed = np.packbits(rot_crop.reshape(-1), bitorder="big")
    nx0, ny0 = old_h - y1, x0
    nx1, ny1 = old_h - y0, x1
    return {
        "xyxy": [int(nx0), int(ny0), int(nx1), int(ny1)],
        "bits": base64.b64encode(zlib.compress(packed, 1)).decode(),
    }


def _rot90_cw_box_excl(box: list[float] | None, old_h: int, new_w: int, new_h: int) -> list[float] | None:
    """Rotate an exclusive [x0, y0, x1, y1] bounding box 90 degrees clockwise."""
    if box is None or len(box) != 4:
        return box
    x0, y0, x1, y1 = [float(v) for v in box]
    nx0 = max(0.0, min(float(new_w), float(old_h) - y1))
    nx1 = max(0.0, min(float(new_w), float(old_h) - y0))
    ny0 = max(0.0, min(float(new_h), x0))
    ny1 = max(0.0, min(float(new_h), x1))
    if nx0 > nx1:
        nx0, nx1 = nx1, nx0
    if ny0 > ny1:
        ny0, ny1 = ny1, ny0
    return [nx0, ny0, nx1, ny1]


def _rot90_cw_seg_incl(seg: list[float], old_h: int, new_w: int, new_h: int) -> list[float]:
    """Rotate an inclusive integer/float pixel segment [x0, y0, x1, y1] 90 degrees clockwise."""
    x0, y0, x1, y1 = [float(v) for v in seg]
    nx0 = max(0.0, min(float(new_w - 1), float(old_h - 1) - y1))
    nx1 = max(0.0, min(float(new_w - 1), float(old_h - 1) - y0))
    ny0 = max(0.0, min(float(new_h - 1), x0))
    ny1 = max(0.0, min(float(new_h - 1), x1))
    if nx0 > nx1:
        nx0, nx1 = nx1, nx0
    if ny0 > ny1:
        ny0, ny1 = ny1, ny0
    return [nx0, ny0, nx1, ny1]


def _rot90_cw_pt(pt: list[float], old_h: int, new_w: int, new_h: int) -> list[float]:
    px, py = float(pt[0]), float(pt[1])
    nx = max(0.0, min(float(new_w - 1), float(old_h - 1) - py))
    ny = max(0.0, min(float(new_h - 1), px))
    return [nx, ny]


_SIDE_ROT90_CW = {
    "bottom": "left",
    "left": "top",
    "top": "right",
    "right": "bottom",
}


def rot90_cw_sample(rgb: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
    """Apply an exact 90-degree clockwise geometric transform to RGB [3, H, W] and strong target."""
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"Expected RGB tensor [3, H, W], got {tuple(rgb.shape)}")
    old_h, old_w = int(rgb.shape[1]), int(rgb.shape[2])
    new_h, new_w = old_w, old_h

    rot_rgb = torch.rot90(rgb, k=-1, dims=(1, 2)).contiguous()
    out = copy.deepcopy(target)
    out["height"] = new_h
    out["width"] = new_w
    out["size"] = (new_h, new_w)

    if out.get("plot_xyxy") is not None:
        out["plot_xyxy"] = _rot90_cw_box_excl(out["plot_xyxy"], old_h, new_w, new_h)
    if out.get("coordinate_xyxy") is not None:
        out["coordinate_xyxy"] = _rot90_cw_box_excl(out["coordinate_xyxy"], old_h, new_w, new_h)

    for mkey in ("axis_mask", "tick_mask", "grid_mask"):
        if out.get(mkey) is not None:
            out[mkey] = _rot90_cw_packed_mask(out[mkey], old_h)

    for axis in out.get("axes") or []:
        if axis.get("dimension") == "x":
            axis["dimension"] = "y"
        elif axis.get("dimension") == "y":
            axis["dimension"] = "x"
        if axis.get("side") in _SIDE_ROT90_CW:
            axis["side"] = _SIDE_ROT90_CW[axis["side"]]
        for anchor in axis.get("anchors") or []:
            if anchor.get("xy"):
                anchor["xy"] = _rot90_cw_pt(anchor["xy"], old_h, new_w, new_h)
            if anchor.get("text_polygon"):
                anchor["text_polygon"] = [
                    _rot90_cw_pt(pt, old_h, new_w, new_h) for pt in anchor["text_polygon"]
                ]

    for parent in out.get("parents") or []:
        if parent.get("series_xyxy") is not None:
            parent["series_xyxy"] = _rot90_cw_box_excl(parent["series_xyxy"], old_h, new_w, new_h)
        if parent.get("legend_xyxy") is not None:
            parent["legend_xyxy"] = _rot90_cw_box_excl(parent["legend_xyxy"], old_h, new_w, new_h)
        if parent.get("legend_mask") is not None:
            parent["legend_mask"] = _rot90_cw_packed_mask(parent["legend_mask"], old_h)

    for child in out.get("children") or []:
        kind = child.get("kind")
        if kind == "bar":
            ori = child.get("orientation", "vertical")
            child["orientation"] = "horizontal" if ori == "vertical" else "vertical"
            if child.get("ends_xyxy"):
                child["ends_xyxy"] = [
                    _rot90_cw_seg_incl(line, old_h, new_w, new_h) for line in child["ends_xyxy"]
                ]
            if child.get("endpoints"):
                for ep in child["endpoints"]:
                    if ep.get("point_xy"):
                        ep["point_xy"] = _rot90_cw_pt(ep["point_xy"], old_h, new_w, new_h)
                    if ep.get("visible_intervals"):
                        ep["visible_intervals"] = [
                            _rot90_cw_seg_incl(seg, old_h, new_w, new_h)
                            for seg in ep["visible_intervals"]
                        ]
            # Drop stale 1D-axis-indexed native spans if present (endpoints already hold rotated intervals).
            child.pop("end_visible_intervals", None)
            for mkey in ("boundary_mask", "body_mask"):
                if child.get(mkey) is not None:
                    child[mkey] = _rot90_cw_packed_mask(child[mkey], old_h)
        elif kind == "scatter":
            if child.get("center_xy"):
                child["center_xy"] = _rot90_cw_pt(child["center_xy"], old_h, new_w, new_h)
            for mkey in ("visible_mask", "geometry_mask"):
                if child.get(mkey) is not None:
                    child[mkey] = _rot90_cw_packed_mask(child[mkey], old_h)
        elif kind == "curve":
            if child.get("paths_xy"):
                child["paths_xy"] = [
                    [_rot90_cw_pt(pt, old_h, new_w, new_h) for pt in path]
                    for path in child["paths_xy"]
                ]
            for mkey in ("visible_mask", "geometry_mask"):
                if child.get(mkey) is not None:
                    child[mkey] = _rot90_cw_packed_mask(child[mkey], old_h)

    return rot_rgb, out


def _plot_clip(target: dict, h: int, w: int) -> tuple[int, int, int, int]:
    box = target.get("plot_xyxy")
    if box and len(box) == 4:
        px0 = max(0, min(w - 1, int(round(box[0]))))
        py0 = max(0, min(h - 1, int(round(box[1]))))
        px1 = max(px0 + 1, min(w, int(round(box[2]))))
        py1 = max(py0 + 1, min(h, int(round(box[3]))))
        return px0, py0, px1, py1
    return 0, 0, w, h


def add_error_bar_distractors(rgb: torch.Tensor, target: dict, rng: np.random.Generator) -> torch.Tensor:
    """Overlay realistic scientific I-beam / T-cap error bars on RGB ONLY, leaving GT unchanged."""
    h, w = int(rgb.shape[1]), int(rgb.shape[2])
    px0, py0, px1, py1 = _plot_clip(target, h, w)
    plot_w = max(1, px1 - px0)
    plot_h = max(1, py1 - py0)
    img = np.ascontiguousarray(
        (rgb.detach().cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    )

    children = target.get("children") or []
    if not children:
        return rgb

    # Choose dark ink or neutral charcoal matching real scientific plots.
    ink_val = int(rng.integers(12, 68))
    ink = (ink_val, ink_val, ink_val)
    thickness = 1 if rng.random() < 0.80 else 2
    two_sided = rng.random() < 0.55

    bar_children = [c for c in children if c.get("kind") == "bar" and c.get("ends_xyxy")]
    scatter_children = [c for c in children if c.get("kind") == "scatter" and c.get("center_xy")]
    curve_children = [c for c in children if c.get("kind") == "curve" and c.get("paths_xy")]

    def _draw_v_err(cx: float, cy: float, up: float, down: float, cap_half: int) -> None:
        ix = int(round(cx))
        y_top = max(py0, min(py1 - 1, int(round(cy - up))))
        y_bot = max(py0, min(py1 - 1, int(round(cy + down))))
        if not (px0 <= ix < px1) or y_bot <= y_top:
            return
        cv2.line(img, (ix, y_top), (ix, y_bot), ink, thickness)
        if cap_half >= 1:
            x_l = max(px0, ix - cap_half)
            x_r = min(px1 - 1, ix + cap_half)
            if up > 0:
                cv2.line(img, (x_l, y_top), (x_r, y_top), ink, thickness)
            if down > 0:
                cv2.line(img, (x_l, y_bot), (x_r, y_bot), ink, thickness)

    def _draw_h_err(cx: float, cy: float, left: float, right: float, cap_half: int) -> None:
        iy = int(round(cy))
        x_l = max(px0, min(px1 - 1, int(round(cx - left))))
        x_r = max(px0, min(px1 - 1, int(round(cx + right))))
        if not (py0 <= iy < py1) or x_r <= x_l:
            return
        cv2.line(img, (x_l, iy), (x_r, iy), ink, thickness)
        if cap_half >= 1:
            y_t = max(py0, iy - cap_half)
            y_b = min(py1 - 1, iy + cap_half)
            if left > 0:
                cv2.line(img, (x_l, y_t), (x_l, y_b), ink, thickness)
            if right > 0:
                cv2.line(img, (x_r, y_t), (x_r, y_b), ink, thickness)

    if bar_children:
        has_cap = rng.random() < 0.85
        for c in bar_children:
            if rng.random() < 0.12:
                continue
            ends = np.asarray(c["ends_xyxy"], dtype=np.float32).reshape(-1, 2)
            x0, y0 = float(ends[:, 0].min()), float(ends[:, 1].min())
            x1, y1 = float(ends[:, 0].max()), float(ends[:, 1].max())
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            ori = c.get("orientation", "vertical")
            if ori == "vertical":
                max_err = max(4.0, min(24.0, 0.14 * plot_h, 0.65 * bh + 6.0))
                err = float(rng.uniform(3.0, max_err))
                cap_h = int(round(bw * float(rng.uniform(0.18, 0.36)))) if has_cap else 0
                cap_h = max(1, min(cap_h, 10)) if has_cap else 0
                # Pick cap farther from bottom baseline (py1).
                if abs(y0 - py1) >= abs(y1 - py1):
                    _draw_v_err(0.5 * (x0 + x1), y0, err, err if two_sided else 0.0, cap_h)
                else:
                    _draw_v_err(0.5 * (x0 + x1), y1, err if two_sided else 0.0, err, cap_h)
            else:
                max_err = max(4.0, min(24.0, 0.14 * plot_w, 0.65 * bw + 6.0))
                err = float(rng.uniform(3.0, max_err))
                cap_h = int(round(bh * float(rng.uniform(0.18, 0.36)))) if has_cap else 0
                cap_h = max(1, min(cap_h, 10)) if has_cap else 0
                # Pick cap farther from left baseline (px0).
                if abs(x1 - px0) >= abs(x0 - px0):
                    _draw_h_err(x1, 0.5 * (y0 + y1), err if two_sided else 0.0, err, cap_h)
                else:
                    _draw_h_err(x0, 0.5 * (y0 + y1), err, err if two_sided else 0.0, cap_h)

    if scatter_children:
        idxs = np.arange(len(scatter_children))
        if len(idxs) > 40:
            idxs = rng.choice(idxs, size=40, replace=False)
        both_axes = rng.random() < 0.20
        cap_h = int(rng.integers(2, 5)) if rng.random() < 0.80 else 0
        for idx in idxs:
            cx, cy = scatter_children[int(idx)]["center_xy"]
            err_v = float(rng.uniform(4.0, max(5.0, min(18.0, 0.10 * plot_h))))
            _draw_v_err(cx, cy, err_v, err_v, cap_h)
            if both_axes:
                err_h = float(rng.uniform(4.0, max(5.0, min(16.0, 0.10 * plot_w))))
                _draw_h_err(cx, cy, err_h, err_h, cap_h)

    if curve_children:
        cap_h = int(rng.integers(2, 5)) if rng.random() < 0.85 else 0
        for c in curve_children:
            pts_list = [np.asarray(p, dtype=np.float32) for p in c["paths_xy"] if len(p) >= 2]
            if not pts_list:
                continue
            pts = np.concatenate(pts_list, axis=0)
            n_marks = min(len(pts), int(rng.integers(4, 11)))
            pick = np.linspace(0, len(pts) - 1, n_marks).round().astype(int)
            for p_i in pick:
                cx, cy = float(pts[p_i, 0]), float(pts[p_i, 1])
                err_v = float(rng.uniform(4.0, max(5.0, min(20.0, 0.11 * plot_h))))
                _draw_v_err(cx, cy, err_v, err_v, cap_h)

    return torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0).to(device=rgb.device)


def apply_monochrome_augmentation(rgb: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Convert RGB [3, H, W] to realistic grayscale/monochrome print tone while preserving stroke contrast."""
    # Randomize perceptual luminance weights slightly so distinct hues retain subtle tonal separation.
    w = rng.dirichlet([2.5, 4.5, 1.5]).astype(np.float32)
    weights = rgb.new_tensor(w).view(3, 1, 1)
    gray = (rgb * weights).sum(dim=0, keepdim=True).expand_as(rgb)
    # Optional slight paper tint (pure gray 80%, warm/cool tint 20%).
    if rng.random() < 0.20:
        tint = rgb.new_tensor(rng.uniform(0.94, 1.0, size=3).astype(np.float32)).view(3, 1, 1)
        gray = (gray * tint).clamp(0.0, 1.0)
    return gray.contiguous()


def augment_strong_sample(
    rgb: torch.Tensor,
    target: dict,
    rng: np.random.Generator,
    aug_cfg: dict | None = None,
) -> tuple[torch.Tensor, dict]:
    """Apply configured online strong-data augmentations deterministically."""
    if not aug_cfg:
        return rgb, target

    children = target.get("children") or []
    parents = target.get("parents") or []
    has_vbar = any(c.get("kind") == "bar" and c.get("orientation") == "vertical" for c in children)
    allow_rot90 = bool(target.get("allow_rot90", True))

    if allow_rot90:
        p_rot = float(aug_cfg.get("p_rot90_vbar", 0.0)) if has_vbar else float(aug_cfg.get("p_rot90_other", 0.0))
        if p_rot > 0.0 and rng.random() < p_rot:
            rgb, target = rot90_cw_sample(rgb, target)

    p_err = float(aug_cfg.get("p_error_bar", 0.0))
    if p_err > 0.0 and rng.random() < p_err:
        rgb = add_error_bar_distractors(rgb, target, rng)

    p_mono = float(aug_cfg.get("p_monochrome", 0.0))
    if p_mono > 0.0 and len(parents) >= 2 and rng.random() < p_mono:
        rgb = apply_monochrome_augmentation(rgb, rng)

    return rgb, target
