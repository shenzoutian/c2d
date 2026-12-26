"""Convert a native ISeg Route-C prediction into the mask archive structures consumed by F2D."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F
from torchvision.ops import nms

from ISeg.scr.iseg.assets import asset_root
from ISeg.scr.iseg.data.iseg_v1 import KINDS
from ISeg.scr.iseg.model.iseg_route_c import ISegRouteC, ROUTE_C_ARCHITECTURE, RouteCConfig
from ISeg.scr.iseg.utils import pack, pack_pixels
from .route_c_refine import (
    _assign_bars_with_prototypes,
    _assign_scatters_with_prototypes,
    _cluster_bar_rgb_buckets,
    _cluster_scatter_rgb,
    _demix_multi_series_curves_rgb,
    _extract_gutter_ink_peaks_by_side,
    _extract_valid_legend_entries,
    _filter_and_dedup_bar_indices,
    _ink_rgb,
    _refine_bar_box_rgb,
    _route_c_gutter_tick_sides,
    _select_family_legend_prototypes,
    _suppress_on_spine_tick_blobs,
)

ROUTE_C_WEIGHT_FORMAT = "iseg-route-c-weights.v1"
ROUTE_C_NATIVE_SCHEMA = "iseg-route-c-native.v2"
ROUTE_C_BAR_ENDPOINT_SOURCE = "iseg-route-c-wp2-bottom-up.v2"
ROUTE_C_LEGEND_SYMBOL_SOURCE = "iseg_route_c_legend_anchor"


def restore_route_c_state(state: dict, checkpoint_path: Path, expected_sha256: str, device) -> tuple[ISegRouteC, dict]:
    """Rebuild an ISegRouteC model from a verified iseg-route-c-weights.v1 checkpoint."""
    cfg = state["config"]
    rc_cfg = RouteCConfig(
        vlm_variant=cfg.get("vlm_variant", "none"),
        entries=int(cfg.get("entries", 48)),
        hidden=int(cfg.get("hidden", 256)),
        heads=int(cfg.get("heads", 8)),
        ffn=int(cfg.get("ffn", 1024)),
        fpn_channels=int(cfg.get("fpn_channels", 192)),
        detail_channels=int(cfg.get("detail_channels", 32)),
        curve_channels=int(cfg.get("curve_channels", 32)),
        bar_slots_per_cell=int(cfg.get("bar_slots_per_cell", 2)),
        bar_stride=int(cfg.get("bar_stride", 4)),
        bar_topk=int(cfg.get("bar_topk", 192)),
        scatter_topk=int(cfg.get("scatter_topk", 256)),
        legend_topk=int(cfg.get("legend_topk", 24)),
        scatter_patch_appear=bool(cfg.get("scatter_patch_appear", False)),
        enable_legend_matcher=bool(cfg.get("enable_legend_matcher", False)),
        disable_detail_s2=bool(cfg.get("disable_detail_s2", False)),
        disable_sg_infonce=bool(cfg.get("disable_sg_infonce", False)),
    )
    assets = asset_root(checkpoint_path)
    model = ISegRouteC(rc_cfg, assets=assets, load_pretrained=False)
    if rc_cfg.vlm_variant in ("2b", "8b") and cfg.get("attach_vlm_lora", False):
        from ISeg.scr.iseg.model.lora import attach_route_c_vlm_lora

        attach_route_c_vlm_lora(model.qwen.language_model.layers, rc_cfg.vlm_variant)
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.requires_grad_(False).eval().to(device)
    config_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    metadata = dict(
        state.get("provenance") or {},
        backend="iseg",
        model_version="ISeg",
        architecture=state.get("architecture", model.config.architecture),
        vlm_variant=model.config.vlm_variant,
        bar_stride=model.config.bar_stride,
        attach_vlm_lora=bool(cfg.get("attach_vlm_lora", False)),
        checkpoint_step=int(state["step"]),
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=expected_sha256,
        model_config_sha256=config_sha,
        asset_root=str(assets),
        optimizer_restored=False,
        rng_restored=False,
        quality_status="not_evaluated",
    )
    return model, metadata


def _probabilities(value: torch.Tensor) -> list:
    array = value.detach().float().cpu().numpy()
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError("Invalid native Route-C probabilities")
    return array.tolist()


def _normalize_rgb01(rgb_np: np.ndarray | None, size: tuple[int, int]) -> np.ndarray | None:
    if rgb_np is None:
        return None
    arr = np.asarray(rgb_np, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or (int(arr.shape[0]), int(arr.shape[1])) != size:
        raise ValueError("rgb_np must have shape [H, W, 3] matching model output size")
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _route_c_parents(parent: dict, *, entry_threshold: float = 0.5, type_threshold: float = 0.5) -> tuple[list[dict], dict[int, str]]:
    joint = parent["class_logits"].detach().float().softmax(-1)
    present = parent["existence"].detach().float().sigmoid()
    type_conf, kind_idx = parent["type_logits"].detach().float().softmax(-1).max(-1)
    has_markers_prob = parent["has_markers_logits"].detach().float().sigmoid()
    slots = torch.where((present >= entry_threshold) & (type_conf >= type_threshold))[0]
    classes = ("empty", *KINDS)
    series = []
    admitted_kinds: dict[int, str] = {}
    for s in slots.tolist():
        kind = KINDS[int(kind_idx[s])]
        admitted_kinds[s] = kind
        m_prob = float(has_markers_prob[s])
        series.append(
            dict(
                id=f"series-{s}",
                kind=kind,
                confidence=float(present[s]),
                type_confidence=float(type_conf[s]),
                has_markers_probability=m_prob,
                has_markers=m_prob >= 0.5,
                class_probabilities=dict(zip(classes, joint[s].tolist())),
                appearance={},
            )
        )
    return series, admitted_kinds


def _route_c_legend_boxes(legend: dict, *, threshold: float = 0.30) -> list[dict]:
    scores = legend["scores"].detach().float().sigmoid()
    keep = scores >= threshold
    if not keep.any():
        return []
    raw_indices = torch.where(keep)[0]
    boxes = legend["boxes_xyxy"].detach().float()[keep]
    kept_scores = scores[keep]
    centers = legend["centers_xy"].detach().float()[keep]
    order = nms(boxes, kept_scores, 0.40)
    return [
        dict(
            raw_index=int(raw_indices[idx].item()),
            box_xyxy=boxes[idx].cpu().tolist(),
            center_xy=centers[idx].cpu().tolist(),
            confidence=float(kept_scores[idx]),
        )
        for idx in order.tolist()
    ]


def _rasterize_box(box: list[float], size: tuple[int, int]) -> np.ndarray:
    h, w = size
    mask = np.zeros((h, w), dtype=bool)
    x0 = max(0, min(w - 1, int(np.floor(box[0]))))
    y0 = max(0, min(h - 1, int(np.floor(box[1]))))
    x1 = max(x0 + 1, min(w, int(np.ceil(box[2]))))
    y1 = max(y0 + 1, min(h, int(np.ceil(box[3]))))
    if (box[2] - box[0]) >= 1.0 and (x1 - x0) < 2:
        if x1 < w:
            x1 += 1
        elif x0 > 0:
            x0 -= 1
    if (box[3] - box[1]) >= 1.0 and (y1 - y0) < 2:
        if y1 < h:
            y1 += 1
        elif y0 > 0:
            y0 -= 1
    mask[y0:y1, x0:x1] = True
    return mask


def _rasterize_disk(cx: float, cy: float, radius: float, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    mask = np.zeros((h, w), dtype=bool)
    r = float(np.clip(radius, 1.5, max(h, w) * 0.1))
    x0 = max(0, int(np.floor(cx - r)))
    x1 = min(w, int(np.ceil(cx + r)) + 1)
    y0 = max(0, int(np.floor(cy - r)))
    y1 = min(h, int(np.ceil(cy + r)) + 1)
    if x1 > x0 and y1 > y0:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] = ((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) <= (r * r)
    if not mask.any():
        ix = max(0, min(w - 1, int(np.rint(cx))))
        iy = max(0, min(h - 1, int(np.rint(cy))))
        mask[iy, ix] = True
    return mask


def _bar_endpoints_from_box(
    orientation: str,
    box: list[float],
    vis_probs: list[float],
    size: tuple[int, int],
    pred_endpoints_xy: list[list[float]] | None = None,
) -> tuple[list[dict], float | None]:
    """Build cap-aligned subpixel endpoints coupling learned transverse predictions with refined caps."""
    vertical = orientation == "vertical"
    sides = ("top", "bottom") if vertical else ("left", "right")
    h, w = size
    x0 = float(np.clip(box[0], 0.0, max(0.0, w - 1.0)))
    y0 = float(np.clip(box[1], 0.0, max(0.0, h - 1.0)))
    x1 = float(np.clip(box[2], 0.0, max(0.0, w - 1.0)))
    y1 = float(np.clip(box[3], 0.0, max(0.0, h - 1.0)))
    has_pred = isinstance(pred_endpoints_xy, (list, tuple)) and len(pred_endpoints_xy) == 2
    if vertical:
        if has_pred:
            tx0 = float(np.clip(pred_endpoints_xy[0][0], min(x0, x1), max(x0, x1)))
            tx1 = float(np.clip(pred_endpoints_xy[1][0], min(x0, x1), max(x0, x1)))
        else:
            tx0 = tx1 = float(np.clip(0.5 * (x0 + x1), 0.0, max(0.0, w - 1.0)))
        endpoints_xy = [[tx0, y0], [tx1, y1]]
    else:
        if has_pred:
            ty0 = float(np.clip(pred_endpoints_xy[0][1], min(y0, y1), max(y0, y1)))
            ty1 = float(np.clip(pred_endpoints_xy[1][1], min(y0, y1), max(y0, y1)))
        else:
            ty0 = ty1 = float(np.clip(0.5 * (y0 + y1), 0.0, max(0.0, h - 1.0)))
        endpoints_xy = [[x0, ty0], [x1, ty1]]
    raw_predictions = (
        [[float(pred_endpoints_xy[0][0]), float(pred_endpoints_xy[0][1])],
         [float(pred_endpoints_xy[1][0]), float(pred_endpoints_xy[1][1])]]
        if has_pred else [[float(xy[0]), float(xy[1])] for xy in endpoints_xy]
    )
    ends = []
    for slot, (side, xy, raw_xy, prob) in enumerate(zip(sides, endpoints_xy, raw_predictions, vis_probs, strict=True)):
        p_val = float(prob)
        ends.append(
            dict(
                slot=slot,
                side=side,
                status="visible",
                visible=True,
                occluded_cap_candidate=bool(p_val < 0.25),
                prediction_xy=raw_xy,
                point_xy=[float(xy[0]), float(xy[1])],
                visibility_probability=p_val,
            )
        )
    low, high = [float(p[int(vertical)]) for p in endpoints_xy]
    if high - low < 1.0:
        status = "crossed_endpoint_order" if high < low else "unresolved_same_pixel"
        for end in ends:
            end.update(status=status, visible=False, point_xy=None)
        return ends, None
    return ends, float(high - low)


def _attach_learned_legend_symbols(
    parents: list[dict],
    children: list[dict],
    legend_boxes: list[dict],
    output_legend: dict,
    size: tuple[int, int],
    *,
    prob_threshold: float = 0.50,
) -> tuple[set[int], set[int]]:
    """Bind detected legend symbol boxes 1-to-1 onto admitted parents using LegendPrototypeMatcher logits."""
    proto_logits = output_legend.get("prototype_logits")
    if proto_logits is None or not legend_boxes or not parents:
        return set(), set()

    probs = proto_logits.detach().float().softmax(-1).cpu().numpy()
    no_series_col = probs.shape[1] - 1
    parent_has_children = {c["parent_id"] for c in children}
    eligible_parents: list[tuple[int, int]] = []
    for p_idx, parent in enumerate(parents):
        sid = parent["id"]
        if sid not in parent_has_children or "symbol_mask" in parent:
            continue
        try:
            slot = int(sid.rsplit("-", 1)[-1])
        except ValueError:
            continue
        if 0 <= slot < no_series_col:
            eligible_parents.append((p_idx, slot))
    if not eligible_parents:
        return set(), set()

    eligible_legends = [
        (l_i, leg)
        for l_i, leg in enumerate(legend_boxes)
        if isinstance(leg.get("raw_index"), int) and 0 <= leg["raw_index"] < probs.shape[0]
    ]
    if not eligible_legends:
        return set(), set()

    m, l_cnt = len(eligible_parents), len(eligible_legends)
    pmat = np.zeros((m, l_cnt), dtype=np.float64)
    for r, (_p_idx, slot) in enumerate(eligible_parents):
        for c, (_l_i, leg) in enumerate(eligible_legends):
            pmat[r, c] = float(probs[leg["raw_index"], slot])

    ri, ci = linear_sum_assignment(-pmat)
    bound_parents: set[int] = set()
    bound_legends: set[int] = set()
    for r, c in zip(ri, ci):
        p_match = float(pmat[r, c])
        p_idx, _slot = eligible_parents[int(r)]
        l_i, leg = eligible_legends[int(c)]
        p_noser = float(probs[leg["raw_index"], no_series_col])
        if m == 1 and l_cnt == 1:
            margin = None
            accept = p_match >= prob_threshold and p_match > p_noser
        else:
            row_o = [float(pmat[r, j]) for j in range(l_cnt) if j != c]
            col_o = [float(pmat[i, c]) for i in range(m) if i != r]
            second_best = max(row_o + col_o) if (row_o or col_o) else 0.0
            margin = p_match - second_best
            accept = p_match >= prob_threshold and p_match > p_noser and (margin >= 0.08 or p_match >= 0.70)
        if accept:
            bound_parents.add(p_idx)
            bound_legends.add(l_i)
            sym_bool = _rasterize_box(leg["box_xyxy"], size)
            parents[p_idx]["symbol_mask"] = pack_pixels(sym_bool)
            parents[p_idx]["legend_match"] = dict(
                box_xyxy=leg["box_xyxy"],
                confidence=float(leg["confidence"]),
                match_probability=round(p_match, 4),
                no_series_probability=round(p_noser, 4),
                margin=None if margin is None else round(float(margin), 4),
                method="iseg_v5_legend_prototype_matcher.v1",
            )
    return bound_parents, bound_legends


def _attach_matched_legend_symbols(
    parents: list[dict],
    children: list[dict],
    valid_legends: list[dict],
    rgb01: np.ndarray | None,
    bg_rgb: np.ndarray | None,
    size: tuple[int, int],
    *,
    bar_boxes_by_parent: dict[str, list[list[float]]],
    curve_masks_by_parent: dict[str, np.ndarray],
    scatter_centers_by_parent: dict[str, list[tuple[float, float]]],
    enable_legacy_monochrome_dash: bool = True,
) -> set[tuple[float, float, float, float]]:
    """Bind detected legend symbol boxes 1-to-1 onto admitted parents via RGB/chroma matching."""
    bound_box_keys: set[tuple[float, float, float, float]] = set()
    if rgb01 is None or bg_rgb is None or not valid_legends or not parents:
        return bound_box_keys
    h, w = size
    parent_has_children = {c["parent_id"] for c in children}
    series_colors: list[tuple[int, np.ndarray]] = []
    for p_idx, parent in enumerate(parents):
        sid = parent["id"]
        if sid not in parent_has_children or "symbol_mask" in parent:
            continue
        kind = parent["kind"]
        col = None
        if kind == "bar":
            patches = []
            for bx in bar_boxes_by_parent.get(sid, []):
                bw, bh = max(1.0, bx[2] - bx[0]), max(1.0, bx[3] - bx[1])
                x0 = max(0, int(round(bx[0] + 0.25 * bw)))
                x1 = min(w, max(x0 + 1, int(round(bx[2] - 0.25 * bw))))
                y0 = max(0, int(round(bx[1] + 0.25 * bh)))
                y1 = min(h, max(y0 + 1, int(round(bx[3] - 0.25 * bh))))
                patches.append(rgb01[y0:y1, x0:x1].reshape(-1, 3))
            if patches:
                joined = np.concatenate(patches, axis=0)
                med = np.median(joined, axis=0).astype(np.float32)
                col = med if float(np.linalg.norm(med - bg_rgb)) >= 0.05 else _ink_rgb(joined, bg_rgb)
        elif kind == "curve":
            mask = curve_masks_by_parent.get(sid)
            if mask is not None and mask.any():
                col = _ink_rgb(rgb01[mask], bg_rgb)
        elif kind == "scatter":
            patches = []
            for cx, cy in scatter_centers_by_parent.get(sid, []):
                ix, iy = int(round(cx)), int(round(cy))
                x0, x1 = max(0, ix - 2), min(w, ix + 3)
                y0, y1 = max(0, iy - 2), min(h, iy + 3)
                if x1 > x0 and y1 > y0:
                    patches.append(rgb01[y0:y1, x0:x1].reshape(-1, 3))
            if patches:
                col = _ink_rgb(np.concatenate(patches, axis=0), bg_rgb)
        if col is not None:
            series_colors.append((p_idx, col))

    if not series_colors:
        return bound_box_keys

    m, l_cnt = len(series_colors), len(valid_legends)
    dmat = np.zeros((m, l_cnt), dtype=np.float64)
    for i, (_p_idx, s_col) in enumerate(series_colors):
        for j, leg_entry in enumerate(valid_legends):
            dmat[i, j] = float(np.linalg.norm(s_col - leg_entry["rgb"]))

    ri, ci = linear_sum_assignment(dmat)
    matched_any = False
    matched_r: set[int] = set()
    matched_c: set[int] = set()
    for r, c in zip(ri, ci):
        dist = float(dmat[r, c])
        p_idx = series_colors[int(r)][0]
        leg = valid_legends[int(c)]["leg"]
        if m == 1 and l_cnt == 1:
            accept = dist <= 0.35
            margin = None
        else:
            row_others = [float(dmat[r, j]) for j in range(l_cnt) if j != c]
            col_others = [float(dmat[i, c]) for i in range(m) if i != r]
            second_best = min(row_others + col_others) if (row_others or col_others) else 1.0
            margin = second_best - dist
            accept = (dist <= 0.22 and margin >= 0.035) or (dist <= 0.28 and margin >= 0.08)
        if accept:
            matched_any = True
            matched_r.add(int(r))
            matched_c.add(int(c))
            sym_bool = _rasterize_box(leg["box_xyxy"], size)
            parents[p_idx]["symbol_mask"] = pack_pixels(sym_bool)
            bound_box_keys.add(tuple(round(v, 3) for v in leg["box_xyxy"]))
            parents[p_idx]["legend_match"] = dict(
                box_xyxy=leg["box_xyxy"],
                confidence=float(leg["confidence"]),
                color_distance=round(dist, 4),
                margin=None if margin is None else round(float(margin), 4),
                method="route_c_legend_anchor_rgb_hungarian.v1",
            )

    rem_r = [i for i in range(m) if i not in matched_r]
    rem_c = [j for j in range(l_cnt) if j not in matched_c]
    if rem_r and rem_c:
        def _unit_chroma_vec(col: np.ndarray) -> np.ndarray | None:
            if float(col.max() - col.min()) < 0.08:
                return None
            v = col - bg_rgb
            nrm = float(np.linalg.norm(v))
            return (v / nrm) if nrm >= 0.08 else None

        s_vecs = [(i, _unit_chroma_vec(series_colors[i][1])) for i in rem_r]
        l_vecs = [(j, _unit_chroma_vec(valid_legends[j]["rgb"])) for j in rem_c]
        s_vecs = [(i, v) for i, v in s_vecs if v is not None]
        l_vecs = [(j, v) for j, v in l_vecs if v is not None]
        if s_vecs and l_vecs:
            umat = np.zeros((len(s_vecs), len(l_vecs)), dtype=np.float64)
            for a, (_i, sv) in enumerate(s_vecs):
                for b, (_j, lv) in enumerate(l_vecs):
                    umat[a, b] = float(np.linalg.norm(sv - lv))
            uri, uci = linear_sum_assignment(umat)
            for a, b in zip(uri, uci):
                udist = float(umat[a, b])
                if len(s_vecs) == 1 and len(l_vecs) == 1:
                    u_accept = udist <= 0.14
                    umargin = None
                else:
                    row_o = [float(umat[a, j]) for j in range(len(l_vecs)) if j != b]
                    col_o = [float(umat[i, b]) for i in range(len(s_vecs)) if i != a]
                    sec = min(row_o + col_o) if (row_o or col_o) else 2.0
                    umargin = sec - udist
                    u_accept = udist <= 0.16 and umargin >= 0.15
                if u_accept:
                    matched_any = True
                    r_orig = s_vecs[int(a)][0]
                    c_orig = l_vecs[int(b)][0]
                    p_idx = series_colors[r_orig][0]
                    leg = valid_legends[c_orig]["leg"]
                    sym_bool = _rasterize_box(leg["box_xyxy"], size)
                    parents[p_idx]["symbol_mask"] = pack_pixels(sym_bool)
                    bound_box_keys.add(tuple(round(v, 3) for v in leg["box_xyxy"]))
                    parents[p_idx]["legend_match"] = dict(
                        box_xyxy=leg["box_xyxy"],
                        confidence=float(leg["confidence"]),
                        chroma_vector_distance=round(udist, 4),
                        margin=None if umargin is None else round(float(umargin), 4),
                        method="route_c_legend_anchor_chroma_vec.v1",
                    )

    if enable_legacy_monochrome_dash and (not matched_any) and m == 2 and l_cnt == 2 and float(dmat.max()) < 0.14:
        p0_idx, p1_idx = series_colors[0][0], series_colors[1][0]
        if parents[p0_idx]["kind"] == "curve" and parents[p1_idx]["kind"] == "curve":
            def _curve_continuity(sid: str) -> float | None:
                msk = curve_masks_by_parent.get(sid)
                if msk is None or not msk.any():
                    return None
                cols = np.flatnonzero(msk.any(axis=0))
                if len(cols) < 10:
                    return None
                span = int(cols[-1] - cols[0] + 1)
                return float(len(cols)) / float(max(1, span))

            c0 = _curve_continuity(parents[p0_idx]["id"])
            c1 = _curve_continuity(parents[p1_idx]["id"])
            ld0, ld1 = float(valid_legends[0]["col_density"]), float(valid_legends[1]["col_density"])
            if c0 is not None and c1 is not None and abs(ld0 - ld1) >= 0.22 and abs(c0 - c1) >= 0.15:
                hi_p, lo_p = (p0_idx, p1_idx) if c0 > c1 else (p1_idx, p0_idx)
                hi_l, lo_l = (0, 1) if ld0 > ld1 else (1, 0)
                for p_idx, l_i in ((hi_p, hi_l), (lo_p, lo_l)):
                    leg = valid_legends[l_i]["leg"]
                    sym_bool = _rasterize_box(leg["box_xyxy"], size)
                    parents[p_idx]["symbol_mask"] = pack_pixels(sym_bool)
                    bound_box_keys.add(tuple(round(v, 3) for v in leg["box_xyxy"]))
                    parents[p_idx]["legend_match"] = dict(
                        box_xyxy=leg["box_xyxy"],
                        confidence=float(leg["confidence"]),
                        legend_col_density=round(float(valid_legends[l_i]["col_density"]), 4),
                        curve_continuity=round(float(c0 if p_idx == p0_idx else c1), 4),
                        method="route_c_legend_anchor_monochrome_dash.v1",
                    )
    return bound_box_keys


@torch.no_grad()
def route_c_native_predictions(
    output: dict,
    sample_id: str,
    *,
    child_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    field_observer=None,
    rgb_np: np.ndarray | None = None,
) -> dict:
    """Decode an ISegRouteC forward output into the native dict consumed by ISeg_f2d.export."""
    if output.get("architecture") != ROUTE_C_ARCHITECTURE:
        raise ValueError(f"Expected {ROUTE_C_ARCHITECTURE}, got {output.get('architecture')!r}")
    if not (0 < child_threshold < 1 and 0 < mask_threshold < 1):
        raise ValueError("Child and mask probability thresholds must be between zero and one")

    h, w = (int(output["size"][0]), int(output["size"][1]))
    padded_h, padded_w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    rgb01 = _normalize_rgb01(rgb_np, (h, w))

    def raster(key: str, logits: torch.Tensor):
        return pack(logits, mask_threshold, key=key, field_observer=field_observer)

    axis = output["axis"]
    clean_tick_logits = _suppress_on_spine_tick_blobs(axis, mask_threshold)
    plot_xyxy = [float(x) for x in output["plot"]["box"].detach().float().cpu().tolist()]
    parents, admitted_kinds = _route_c_parents(output["parent"])
    num_slots = int(output["parent"]["existence"].shape[0])
    legend_boxes = _route_c_legend_boxes(output["legend"])
    bg_rgb = np.median(rgb01.reshape(-1, 3), axis=0).astype(np.float32) if rgb01 is not None else None
    valid_legends = _extract_valid_legend_entries(legend_boxes, rgb01, bg_rgb, (h, w))

    result = dict(
        schema=ROUTE_C_NATIVE_SCHEMA,
        architecture=ROUTE_C_ARCHITECTURE,
        model_version="ISeg",
        id=sample_id,
        height=h,
        width=w,
        plot_xyxy=plot_xyxy,
        plot_confidence=float(output["plot"]["confidence"].detach().float().cpu().item()),
        axis_mask=raster("axis_tick.spine", axis["spine"]),
        tick_mask=raster("axis_tick.tick.original", clean_tick_logits),
        axis_tick_mask=raster("axis_tick.native_union", axis["union"]),
        dense_ticks={
            name: raster("axis_tick.dense." + name, logits)
            for name, logits in zip(("center_x", "center_y", "stroke"), axis["tick_fields"], strict=True)
        },
        gutter_tick_sides=_route_c_gutter_tick_sides(output, rgb01, plot_xyxy, (h, w)),
        legend_boxes=legend_boxes,
        parents=parents,
        children=[],
        abstained=0,
    )

    per_parent_count: dict[tuple[str, int], int] = {}
    bar_boxes_by_parent: dict[str, list[list[float]]] = defaultdict(list)
    curve_masks_by_parent: dict[str, np.ndarray] = {}
    scatter_centers_by_parent: dict[str, list[tuple[float, float]]] = defaultdict(list)

    # 1. Bars
    bar_slots = [slot for slot, kind in admitted_kinds.items() if kind == "bar"]
    bars = output["bars"]
    bar_scores = bars["existence"].detach().float().sigmoid()
    bar_active = torch.where(bar_scores >= child_threshold)[0]
    if bar_active.numel() > 0:
        b_boxes_t = bars["boxes_xyxy"].detach().float()[bar_active]
        b_scores_t = bar_scores[bar_active]
        keep_rel = nms(b_boxes_t, b_scores_t, 0.5)
        kept_indices = bar_active[keep_rel].tolist()
        if not bar_slots:
            result["abstained"] += len(kept_indices)
        else:
            mem_all = bars["membership_logits"].detach().float().softmax(-1).cpu().numpy()
            orients_all = bars["orientation_logits"].detach().float().cpu().numpy()
            end_vis_all = bars["endpoint_visibility"].detach().float().sigmoid().cpu().numpy()
            pred_ends_all = bars["endpoints_xy"].detach().float().cpu().numpy() if "endpoints_xy" in bars else None
            boxes_raw = [bars["boxes_xyxy"][idx].detach().float().cpu().tolist() for idx in kept_indices]
            orients_raw = ["horizontal" if float(orients_all[idx]) >= 0.0 else "vertical" for idx in kept_indices]
            filtered_rel = _filter_and_dedup_bar_indices(boxes_raw, orients_raw, plot_xyxy)

            cand_indices: list[int] = []
            cand_boxes: list[list[float]] = []
            cand_orients: list[str] = []
            cand_slots: list[int] = []
            for rel_i in filtered_rel:
                idx = kept_indices[rel_i]
                if float(mem_all[idx, num_slots]) > 0.85:
                    result["abstained"] += 1
                    continue
                box = boxes_raw[rel_i]
                ori = orients_raw[rel_i]
                if rgb01 is not None:
                    box = _refine_bar_box_rgb(box, rgb01, ori, plot_xyxy)
                best_slot = max(bar_slots, key=lambda s: float(mem_all[idx, s]))
                cand_indices.append(idx)
                cand_boxes.append(box)
                cand_orients.append(ori)
                cand_slots.append(best_slot)

            if rgb01 is not None and len(bar_slots) >= 2 and len(cand_boxes) >= len(bar_slots):
                mem_sub = mem_all[cand_indices]
                bar_protos = _select_family_legend_prototypes(
                    bar_slots, parents, valid_legends, output["legend"], min_dist=0.12
                )
                rescued = None
                if bar_protos is not None:
                    rescued = _assign_bars_with_prototypes(
                        cand_boxes, cand_orients, rgb01, bar_slots, mem_sub, bar_protos
                    )
                if rescued is None and len(set(cand_slots)) < len(bar_slots):
                    rescued = _cluster_bar_rgb_buckets(cand_boxes, cand_orients, rgb01, bar_slots, mem_sub)
                if rescued is not None:
                    cand_slots = rescued

            for idx, box, orientation, best_slot in zip(cand_indices, cand_boxes, cand_orients, cand_slots, strict=True):
                sid = f"series-{best_slot}"
                seq = per_parent_count.get(("bar", best_slot), 0)
                per_parent_count[("bar", best_slot)] = seq + 1
                cid = f"bar-{best_slot}-{seq}"
                x0, y0, x1, y1 = box
                ends_xyxy = [[x0, y0, x1, y0], [x0, y1, x1, y1]] if orientation == "vertical" else [[x0, y0, x0, y1], [x1, y0, x1, y1]]
                endpoints, span_px = _bar_endpoints_from_box(
                    orientation,
                    box,
                    end_vis_all[idx].tolist(),
                    (h, w),
                    pred_ends_all[idx].tolist() if pred_ends_all is not None else None,
                )
                boundary_bool = _rasterize_box(box, (h, w))
                bar_boxes_by_parent[sid].append(box)
                result["children"].append(
                    dict(
                        id=cid,
                        parent_id=sid,
                        kind="bar",
                        confidence=float(bar_scores[idx]),
                        parent_confidence=float(mem_all[idx, best_slot]),
                        orientation=orientation,
                        ends_xyxy=ends_xyxy,
                        endpoints=endpoints,
                        span_px=span_px,
                        endpoint_source=ROUTE_C_BAR_ENDPOINT_SOURCE,
                        boundary_mask=pack_pixels(boundary_bool),
                        edge_refs=[[], []],
                        series_group_id=sid,
                        segment_id=0,
                    )
                )

    # 2. Scatters
    scat_slots = [slot for slot, kind in admitted_kinds.items() if kind == "scatter"]
    scatters = output["scatters"]
    scat_scores = scatters["existence"].detach().float().sigmoid()
    scat_active = torch.where(scat_scores >= child_threshold)[0]
    if scat_active.numel() > 0:
        if not scat_slots:
            result["abstained"] += int(scat_active.numel())
        else:
            active_list = scat_active.tolist()
            mem_all = scatters["membership_logits"].detach().float().softmax(-1).cpu().numpy()
            centers_all = scatters["centers_xy"].detach().float().cpu().numpy()
            radii_all = scatters["radii"].detach().float().cpu().numpy()
            px0, py0, px1, py1 = [float(v) for v in plot_xyxy]
            in_plot = [
                idx for idx in active_list
                if (px0 - 8.0) <= float(centers_all[idx, 0]) <= (px1 + 8.0)
                and (py0 - 8.0) <= float(centers_all[idx, 1]) <= (py1 + 8.0)
            ]
            use_indices = in_plot if in_plot else active_list

            kept_s_idx: list[int] = []
            assigned_s: list[int] = []
            for idx in use_indices:
                if float(mem_all[idx, num_slots]) > 0.85:
                    result["abstained"] += 1
                    continue
                kept_s_idx.append(idx)
                assigned_s.append(max(scat_slots, key=lambda s: float(mem_all[idx, s])))

            if rgb01 is not None and bg_rgb is not None and len(scat_slots) >= 2 and len(kept_s_idx) >= len(scat_slots):
                scat_protos = _select_family_legend_prototypes(
                    scat_slots, parents, valid_legends, output["legend"], min_dist=0.14
                )
                if scat_protos is not None:
                    assigned_s = _assign_scatters_with_prototypes(
                        centers_all[kept_s_idx], rgb01, bg_rgb, scat_slots, mem_all[kept_s_idx], assigned_s, scat_protos
                    )
                elif len(set(assigned_s)) < len(scat_slots):
                    assigned_s = _cluster_scatter_rgb(centers_all[kept_s_idx], rgb01, scat_slots, mem_all[kept_s_idx])

            for idx, best_slot in zip(kept_s_idx, assigned_s, strict=True):
                sid = f"series-{best_slot}"
                seq = per_parent_count.get(("scatter", best_slot), 0)
                per_parent_count[("scatter", best_slot)] = seq + 1
                cid = f"scatter-{best_slot}-{seq}"
                cx, cy = float(centers_all[idx, 0]), float(centers_all[idx, 1])
                disk = _rasterize_disk(cx, cy, float(radii_all[idx]), (h, w))
                packed = pack_pixels(disk)
                scatter_centers_by_parent[sid].append((cx, cy))
                result["children"].append(
                    dict(
                        id=cid,
                        parent_id=sid,
                        kind="scatter",
                        confidence=float(scat_scores[idx]),
                        parent_confidence=float(mem_all[idx, best_slot]),
                        center_xy=[cx, cy],
                        visible_mask=packed,
                        geometry_mask=packed,
                    )
                )

    # 3. Curves
    curve_slots = [slot for slot, kind in admitted_kinds.items() if kind == "curve"]
    if curve_slots:
        curves = output["curves"]
        fg_prob = curves["foreground_logits"].detach().float().sigmoid()
        fg_mask = fg_prob >= mask_threshold
        px0, py0, px1, py1 = [float(v) for v in plot_xyxy]
        if (px1 - px0) >= 12.0 and (py1 - py0) >= 12.0:
            roi = torch.zeros_like(fg_mask)
            rx0, ry0 = max(0, int(np.floor(px0)) - 8), max(0, int(np.floor(py0)) - 8)
            rx1, ry1 = min(w, int(np.ceil(px1)) + 8), min(h, int(np.ceil(py1)) + 8)
            roi[ry0:ry1, rx0:rx1] = True
            if (fg_mask & roi).any():
                fg_mask = fg_mask & roi
        fg_np = fg_mask.cpu().numpy()
        if rgb01 is not None and bg_rgb is not None and fg_np.any():
            bg_dist = np.linalg.norm(rgb01 - bg_rgb[None, None, :], axis=-1)
            fg_ink = fg_np & (bg_dist >= 0.055)
            if int(fg_ink.sum()) >= max(20, int(0.05 * int(fg_np.sum()))):
                fg_np = fg_ink
        parent_present = output["parent"]["existence"].detach().float().sigmoid()
        parent_type = output["parent"]["type_logits"].detach().float().softmax(-1)[:, KINDS.index("curve")]

        if len(curve_slots) == 1:
            slot = curve_slots[0]
            sid = f"series-{slot}"
            cid = f"curve-{slot}-0"
            if field_observer is not None:
                field_observer(cid + ".geometry", fg_prob, mask_threshold)
                field_observer(cid + ".visible", fg_prob, mask_threshold)
            curve_masks_by_parent[sid] = fg_np
            packed = pack_pixels(fg_np)
            result["children"].append(
                dict(
                    id=cid,
                    parent_id=sid,
                    kind="curve",
                    confidence=float(parent_present[slot]),
                    parent_confidence=float(parent_type[slot]),
                    visible_mask=packed,
                    geometry_mask=packed,
                )
            )
        else:
            sel_s2 = curves["series_logits_s2"].detach().float()[curve_slots]
            sel_full = F.interpolate(sel_s2[None], size=(padded_h, padded_w), mode="bilinear", align_corners=False)[0, :, :h, :w]
            sel_prob = sel_full.softmax(dim=0)
            sel_prob_np = sel_prob.cpu().numpy()
            best_slot_np = _demix_multi_series_curves_rgb(
                fg_np,
                sel_prob_np,
                np.argmax(sel_prob_np, axis=0),
                curve_slots,
                parents,
                valid_legends,
                output["legend"],
                rgb01,
                bg_rgb,
            )

            for pos, slot in enumerate(curve_slots):
                sid = f"series-{slot}"
                cid = f"curve-{slot}-0"
                prob_map = (fg_prob * sel_prob[pos]).clamp(0.0, 1.0)
                if field_observer is not None:
                    field_observer(cid + ".geometry", prob_map, mask_threshold)
                    field_observer(cid + ".visible", prob_map, mask_threshold)
                s_mask = fg_np & (best_slot_np == pos)
                curve_masks_by_parent[sid] = s_mask
                packed = pack_pixels(s_mask)
                result["children"].append(
                    dict(
                        id=cid,
                        parent_id=sid,
                        kind="curve",
                        confidence=float(parent_present[slot]),
                        parent_confidence=float(parent_type[slot]),
                        visible_mask=packed,
                        geometry_mask=packed,
                    )
                )

    # 4. Bind native legend_boxes onto admitted parents (chroma-first + calibrated neural prototype matcher)
    has_neural_matcher = output["legend"].get("prototype_logits") is not None
    bound_box_keys = _attach_matched_legend_symbols(
        result["parents"],
        result["children"],
        valid_legends,
        rgb01,
        bg_rgb,
        (h, w),
        bar_boxes_by_parent=bar_boxes_by_parent,
        curve_masks_by_parent=curve_masks_by_parent,
        scatter_centers_by_parent=scatter_centers_by_parent,
        enable_legacy_monochrome_dash=not has_neural_matcher,
    )
    if has_neural_matcher:
        rem_legend_boxes = [
            leg for leg in legend_boxes
            if tuple(round(v, 3) for v in leg["box_xyxy"]) not in bound_box_keys
        ]
        if rem_legend_boxes:
            _attach_learned_legend_symbols(
                result["parents"],
                result["children"],
                rem_legend_boxes,
                output["legend"],
                (h, w),
                prob_threshold=0.55,
            )

    return result


def route_c_selection(prediction: dict, native: dict, child_threshold: float) -> dict:
    """Build export selection audit payload for Route-C predictions."""
    parent = prediction["parent"]
    slots = len(parent["existence"])
    selected_parents = {series["id"] for series in native["parents"]}
    parent_sel = dict(
        query_count=slots,
        entry_threshold=0.5,
        type_threshold=0.5,
        type_order=list(KINDS),
        class_order=["empty", *KINDS],
        entry_score=_probabilities(parent["existence"].detach().float().sigmoid()),
        type_probabilities=_probabilities(parent["type_logits"].detach().float().softmax(-1)),
        class_probabilities=_probabilities(parent["class_logits"].detach().float().softmax(-1)),
        has_markers_probability=_probabilities(parent["has_markers_logits"].detach().float().sigmoid()),
        selected=[f"series-{slot}" in selected_parents for slot in range(slots)],
    )

    emitted_by_kind = {kind: sum(1 for c in native["children"] if c["kind"] == kind) for kind in KINDS}
    proposals = []
    for kind, key in (("bar", "bars"), ("scatter", "scatters")):
        head = prediction[key]
        scores = _probabilities(head["existence"].detach().float().sigmoid())
        mem = head["membership_logits"].detach().float().softmax(-1)
        best_conf, best_slot = mem.max(-1)
        best_slot_list = [int(s) if int(s) < slots else -1 for s in best_slot.tolist()]
        proposals.append(
            dict(
                kind=kind,
                query_count=len(scores),
                presence_score=scores,
                selection_score=scores,
                parent_slot=best_slot_list,
                parent_confidence=_probabilities(best_conf),
                emitted_count=emitted_by_kind[kind],
            )
        )
    proposals.append(
        dict(
            kind="curve",
            query_count=sum(1 for p in native["parents"] if p["kind"] == "curve"),
            emitted_count=emitted_by_kind["curve"],
        )
    )
    return dict(
        parent_selection=parent_sel,
        child_selection=dict(
            child_threshold=child_threshold,
            unknown_parent_slot=-1,
            abstained_count=native["abstained"],
            selected_count=len(native["children"]),
            query_index="bottom_up_primitive_proposals",
            proposals=proposals,
        ),
    )
