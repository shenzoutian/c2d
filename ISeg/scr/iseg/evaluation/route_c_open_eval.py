"""4-GPU sharded Route-C evaluator for UB-PMC 2022 Test & CHART-Info 2024 Test benchmarks."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from torchvision.ops import nms

from ISeg.ISeg_f2d.route_c_export import ROUTE_C_WEIGHT_FORMAT, restore_route_c_state
from ..data.canvas import model_canvas
from ..data.iseg_v1 import KINDS
from ..data.pmc_real_train import parse_pmc_annotation
from ..model.iseg_sampling import assignments
from ..utils import atomic_json, sha


def _iou_matrix(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    x0 = np.maximum(pred[:, None, 0], gt[None, :, 0])
    y0 = np.maximum(pred[:, None, 1], gt[None, :, 1])
    x1 = np.minimum(pred[:, None, 2], gt[None, :, 2])
    y1 = np.minimum(pred[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    a = np.maximum(0.0, pred[:, 2] - pred[:, 0]) * np.maximum(0.0, pred[:, 3] - pred[:, 1])
    b = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    return inter / np.maximum(1e-6, a[:, None] + b[None, :] - inter)


def _match_boxes(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_thr: float) -> list[tuple[int, int, float]]:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return []
    iou = _iou_matrix(pred_boxes, gt_boxes)
    pairs = assignments(torch.as_tensor(1.0 - iou))
    return [(int(p), int(g), float(iou[p, g])) for p, g in pairs if iou[p, g] >= iou_thr]


def _f1_dict(tp: int, pred: int, gt: int) -> dict:
    p = tp / pred if pred else 0.0
    r = tp / gt if gt else 0.0
    f1 = 2.0 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": int(tp),
        "pred": int(pred),
        "gt": int(gt),
        "precision": round(p * 100.0, 2),
        "recall": round(r * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
    }


def _rasterize_polylines(line_groups: list[np.ndarray], size: tuple[int, int], width: int = 3) -> np.ndarray:
    h, w = size
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for pts in line_groups:
        coords = [(float(p[0]), float(p[1])) for p in pts]
        if len(coords) >= 2:
            draw.line(coords, fill=255, width=width)
        elif len(coords) == 1:
            x, y = coords[0]
            r = max(1, width // 2)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return np.asarray(canvas, dtype=np.uint8) > 0


def _dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    k = 2 * radius + 1
    out = F.max_pool2d(t, kernel_size=k, stride=1, padding=radius)[0, 0]
    return out.numpy() > 0.5


def load_open_manifest(dataset_root: Path, *, scope: str = "all", limit: int | None = None) -> tuple[dict, list[dict]]:
    """Load UB-PMC 2022 or CHART-Info 2024 subset_manifest.json into deterministic sample records."""
    root = Path(dataset_root).resolve()
    manifest_path = root / "subset_manifest.json"
    raw = json.loads(manifest_path.read_text())
    rows = []
    for sid in sorted(raw["samples"].keys()):
        rec = raw["samples"][sid]
        tasks = list(rec.get("scored_task_list") or [])
        if scope == "task6a" and not (set(tasks) & {"4", "5", "6a", "6b", "7"}):
            continue
        rows.append(
            {
                "id": sid,
                "gt_class": rec["gt_class"],
                "scored_task_list": tasks,
                "image": rec["image"],
                "annotation": rec["annotation"],
            }
        )
    if limit is not None:
        rows = rows[: int(limit)]
    meta = {
        "dataset_root": str(root),
        "dataset_name": root.name,
        "source_archive": raw.get("source_archive"),
        "manifest_sha256": sha(manifest_path),
        "manifest_total_samples": int(raw.get("sample_count", len(raw["samples"]))),
        "scope": scope,
        "selected_samples": len(rows),
    }
    return meta, rows


def _predict_fine_class(out: dict, pred_fam: str, score_thr: float) -> tuple[str, bool]:
    """Derive 5-way ICPR chart class from Route-C parent + bar orientation + scatter-line markers."""
    parent = out["parent"]
    probs = parent["type_logits"].detach().float().softmax(-1)
    exist = parent["existence"].detach().float().sigmoid()
    admitted = (exist >= score_thr) & (probs.amax(-1) >= score_thr)
    top_idx = int((exist * probs.amax(-1)).argmax().item())

    active_m = (
        parent["has_markers_logits"][admitted].detach().float().sigmoid()
        if admitted.any()
        else parent["has_markers_logits"][top_idx : top_idx + 1].detach().float().sigmoid()
    )
    pred_markers = bool(active_m.max().item() >= 0.5)

    if pred_fam == "scatter":
        return "scatter", pred_markers
    if pred_fam == "curve":
        return ("scatter-line" if pred_markers else "line"), pred_markers

    # Bar family: distinguish horizontal vs vertical from admitted bar proposals (or top-scoring bar).
    bar_scores = out["bars"]["existence"].detach().float().sigmoid()
    bar_keep = bar_scores >= score_thr
    orients = out["bars"]["orientation_logits"].detach().float()
    if bar_keep.any():
        horiz_vote = float((orients[bar_keep] >= 0.0).float().mean().item())
        is_horiz = horiz_vote >= 0.5
    elif orients.numel() > 0:
        best_b = int(bar_scores.argmax().item())
        is_horiz = float(orients[best_b].item()) >= 0.0
    else:
        is_horiz = False
    return ("horizontal bar" if is_horiz else "vertical bar"), pred_markers


def evaluate_sample_prediction(out: dict, target: dict, scored_tasks: set[str], *, score_thr: float = 0.5) -> dict:
    """Compute per-sample metric increments for a single Route-C prediction and GT annotation."""
    inc: dict = {
        "counts": defaultdict(int),
        "by_class": defaultdict(lambda: defaultdict(int)),
        "plot_ious": [],
        "series_count_abs_err": [],
    }
    counts = inc["counts"]
    gt_cls = target["gt_class"]
    h, w = target["size"]

    # 1. Task 1: 3-way family + 5-way fine-grained chart type + scatter-line marker detection.
    if "1" in scored_tasks:
        parent = out["parent"]
        probs = parent["type_logits"].detach().float().softmax(-1)
        exist = parent["existence"].detach().float().sigmoid()
        top_idx = int((exist * probs.amax(-1)).argmax().item())
        pred_fam = KINDS[int(probs[top_idx].argmax().item())]
        pred_fine, pred_markers = _predict_fine_class(out, pred_fam, score_thr)

        fam_ok = int(pred_fam == target["family"])
        fine_ok = int(pred_fine == gt_cls)
        counts["t1_total"] += 1
        counts["t1_family_ok"] += fam_ok
        counts["t1_fine_ok"] += fine_ok
        inc["by_class"][gt_cls]["n"] += 1
        inc["by_class"][gt_cls]["family_ok"] += fam_ok
        inc["by_class"][gt_cls]["fine_ok"] += fine_ok

        if gt_cls in ("line", "scatter-line"):
            counts["t1_marker_total"] += 1
            counts["t1_marker_ok"] += int(pred_markers == target["has_markers"])

    # 2. Task 4: Plot area IoU + axis tick anchor recall (within 4 px).
    if "4" in scored_tasks and target["plot_xyxy"] is not None:
        pbox = out["plot"]["box"].detach().float().cpu().numpy()[None]
        gbox = np.asarray([target["plot_xyxy"]], dtype=np.float32)
        iou = float(_iou_matrix(pbox, gbox)[0, 0])
        inc["plot_ious"].append(iou)
        counts["t4_plot_total"] += 1
        counts["t4_plot_iou50"] += int(iou >= 0.5)
        counts["t4_plot_iou75"] += int(iou >= 0.75)

        tick_pts = (target["tick_anchors"].get("x") or []) + (target["tick_anchors"].get("y") or [])
        if tick_pts:
            union_mask = out["axis"]["union"].detach().float().sigmoid().cpu().numpy() >= 0.5
            dilated = _dilate_bool(union_mask, radius=4)
            pts = np.asarray(tick_pts, dtype=np.float32)
            ix = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
            iy = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
            counts["t4_tick_hit"] += int(dilated[iy, ix].sum())
            counts["t4_tick_total"] += len(pts)

    # 3. Task 5: Legend symbol box Precision / Recall / F1 at IoU >= 0.4 and >= 0.5 (with NMS 0.5).
    if "5" in scored_tasks and target.get("has_task5", False):
        counts["t5_charts"] += 1
        leg_gt = np.asarray(target["legend_boxes"], dtype=np.float32)
        leg_scores = out["legend"]["scores"].detach().float().sigmoid()
        leg_keep = leg_scores >= score_thr
        if leg_keep.any():
            l_boxes = out["legend"]["boxes_xyxy"].detach().float()[leg_keep]
            l_scores = leg_scores[leg_keep]
            order = nms(l_boxes, l_scores, 0.5)
            leg_pred = l_boxes[order].cpu().numpy()
        else:
            leg_pred = np.zeros((0, 4), dtype=np.float32)
        m40 = _match_boxes(leg_pred, leg_gt, 0.4)
        m50 = _match_boxes(leg_pred, leg_gt, 0.5)
        counts["t5_tp40"] += len(m40)
        counts["t5_tp50"] += len(m50)
        counts["t5_pred"] += len(leg_pred)
        counts["t5_gt"] += len(leg_gt)

        if len(leg_gt) > 0:
            parent = out["parent"]
            p_exist = parent["existence"].detach().float().sigmoid()
            p_type = parent["type_logits"].detach().float().softmax(-1).amax(-1)
            pred_n_series = int(((p_exist >= score_thr) & (p_type >= score_thr)).sum().item())
            inc["series_count_abs_err"].append(abs(pred_n_series - len(leg_gt)))

    # 4. Task 6a: Visual elements (bars, scatter points, lines).
    if "6a" in scored_tasks and target.get("has_task6", False):
        counts["t6a_charts"] += 1
        plot_box = target["plot_xyxy"] if target["plot_xyxy"] is not None else [0.0, 0.0, float(w), float(h)]
        plot_w = max(1.0, float(plot_box[2] - plot_box[0]))
        plot_h = max(1.0, float(plot_box[3] - plot_box[1]))
        plot_diag = max(1.0, math.hypot(plot_w, plot_h))

        # 4a. Bars
        if target["family"] == "bar":
            bar_gt = np.asarray(target["bar_boxes"], dtype=np.float32)
            bar_scores = out["bars"]["existence"].detach().float().sigmoid()
            bar_keep = bar_scores >= score_thr
            if bar_keep.any():
                b_boxes = out["bars"]["boxes_xyxy"].detach().float()[bar_keep]
                b_scores = bar_scores[bar_keep]
                b_orients = out["bars"]["orientation_logits"].detach().float()[bar_keep]
                order = nms(b_boxes, b_scores, 0.5)
                bar_pred = b_boxes[order].cpu().numpy()
                pred_orients = (b_orients[order] >= 0.0).cpu().numpy()
            else:
                bar_pred = np.zeros((0, 4), dtype=np.float32)
                pred_orients = np.zeros((0,), dtype=bool)

            m50 = _match_boxes(bar_pred, bar_gt, 0.5)
            m75 = _match_boxes(bar_pred, bar_gt, 0.75)
            counts["t6a_bar_charts"] += 1
            counts["t6a_bar_tp50"] += len(m50)
            counts["t6a_bar_tp75"] += len(m75)
            counts["t6a_bar_pred"] += len(bar_pred)
            counts["t6a_bar_gt"] += len(bar_gt)

            sub = "hbar" if gt_cls == "horizontal bar" else "vbar"
            counts[f"t6a_{sub}_tp50"] += len(m50)
            counts[f"t6a_{sub}_pred"] += len(bar_pred)
            counts[f"t6a_{sub}_gt"] += len(bar_gt)

            if len(bar_gt):
                widths = np.minimum(bar_gt[:, 2] - bar_gt[:, 0], bar_gt[:, 3] - bar_gt[:, 1])
                narrow_idx = set(np.flatnonzero(widths <= 16.0).tolist())
                hit_g = {g for _p, g, _iou in m50}
                counts["t6a_bar_narrow_gt"] += len(narrow_idx)
                counts["t6a_bar_narrow_tp"] += len(narrow_idx & hit_g)

            gt_is_horiz = gt_cls == "horizontal bar"
            span_denom = plot_w if gt_is_horiz else plot_h
            for p_idx, g_idx, _iou in m50:
                counts["t6a_bar_orient_total"] += 1
                counts["t6a_bar_orient_ok"] += int(bool(pred_orients[p_idx]) == gt_is_horiz)
                pb, gb = bar_pred[p_idx], bar_gt[g_idx]
                p_span = (pb[2] - pb[0]) if gt_is_horiz else (pb[3] - pb[1])
                g_span = (gb[2] - gb[0]) if gt_is_horiz else (gb[3] - gb[1])
                rel_err = abs(float(p_span - g_span)) / span_denom
                counts["t6a_bar_span_total"] += 1
                counts["t6a_bar_span_2pct"] += int(rel_err <= 0.02)
                counts["t6a_bar_span_5pct"] += int(rel_err <= 0.05)

        # 4b. Scatters
        elif target["family"] == "scatter":
            scat_gt = np.concatenate(target["scatter_groups"], axis=0) if target["scatter_groups"] else np.zeros((0, 2), np.float32)
            scat_keep = out["scatters"]["existence"].detach().float().sigmoid() >= score_thr
            scat_pred = out["scatters"]["centers_xy"].detach().float()[scat_keep].cpu().numpy()
            counts["t6a_scat_charts"] += 1
            counts["t6a_scat_pred"] += len(scat_pred)
            counts["t6a_scat_gt"] += len(scat_gt)
            if len(scat_pred) and len(scat_gt):
                dist = np.linalg.norm(scat_pred[:, None, :] - scat_gt[None, :, :], axis=-1)
                pairs = assignments(torch.as_tensor(dist))
                counts["t6a_scat_tp6px"] += sum(1 for p, g in pairs if dist[p, g] <= 6.0)
                counts["t6a_scat_tp2pct"] += sum(1 for p, g in pairs if dist[p, g] <= 0.02 * plot_diag)

        # 4c. Curves / Lines
        elif target["line_groups"]:
            counts["t6a_curve_charts"] += 1
            fg_mask = out["curves"]["foreground_logits"].detach().float().sigmoid().cpu().numpy() >= 0.5
            fg_dil2 = _dilate_bool(fg_mask, radius=2)
            pts = np.concatenate(target["line_groups"], axis=0)
            ix = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
            iy = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
            counts["t6a_curve_v_hit"] += int(fg_mask[iy, ix].sum())
            counts["t6a_curve_v_hit2px"] += int(fg_dil2[iy, ix].sum())
            counts["t6a_curve_v_total"] += len(pts)

            # 2-px tolerance stroke Precision / Recall / F1 inside plot area.
            gt_stroke = _rasterize_polylines(target["line_groups"], (h, w), width=3)
            gt_dil2 = _dilate_bool(gt_stroke, radius=2)
            px0, py0 = max(0, int(math.floor(plot_box[0]))), max(0, int(math.floor(plot_box[1])))
            px1, py1 = min(w, int(math.ceil(plot_box[2]))), min(h, int(math.ceil(plot_box[3])))
            pred_roi = fg_mask[py0:py1, px0:px1]
            gt_roi = gt_stroke[py0:py1, px0:px1]
            pred_dil_roi = fg_dil2[py0:py1, px0:px1]
            gt_dil_roi = gt_dil2[py0:py1, px0:px1]
            counts["t6a_curve_px_tp_prec"] += int((pred_roi & gt_dil_roi).sum())
            counts["t6a_curve_px_pred"] += int(pred_roi.sum())
            counts["t6a_curve_px_tp_rec"] += int((gt_roi & pred_dil_roi).sum())
            counts["t6a_curve_px_gt"] += int(gt_roi.sum())

    return inc


def aggregate_open_stats(shards: list[dict], *, meta: dict, ckpt_info: dict, duration_seconds: float) -> dict:
    """Merge shard increments into the final dual-benchmark report summary."""
    counts = defaultdict(int)
    by_class = defaultdict(lambda: defaultdict(int))
    plot_ious: list[float] = []
    series_errs: list[int] = []
    for sh in shards:
        for k, v in sh["counts"].items():
            counts[k] += int(v)
        for cls_name, d in sh["by_class"].items():
            for k, v in d.items():
                by_class[cls_name][k] += int(v)
        plot_ious.extend(sh["plot_ious"])
        series_errs.extend(sh["series_count_abs_err"])

    c_prec = counts["t6a_curve_px_tp_prec"] / max(1, counts["t6a_curve_px_pred"])
    c_rec = counts["t6a_curve_px_tp_rec"] / max(1, counts["t6a_curve_px_gt"])
    c_f1 = 2.0 * c_prec * c_rec / (c_prec + c_rec) if (c_prec + c_rec) else 0.0

    return {
        "dataset": meta,
        "checkpoint": ckpt_info,
        "duration_seconds": round(duration_seconds, 2),
        "task1_classification": {
            "scored_samples": counts["t1_total"],
            "family_3way_acc_pct": round(100.0 * counts["t1_family_ok"] / max(1, counts["t1_total"]), 2),
            "fine_5way_acc_pct": round(100.0 * counts["t1_fine_ok"] / max(1, counts["t1_total"]), 2),
            "scatter_line_marker_acc_pct": round(100.0 * counts["t1_marker_ok"] / max(1, counts["t1_marker_total"]), 2),
            "scatter_line_marker_total": counts["t1_marker_total"],
            "by_class": {
                k: {
                    "n": v["n"],
                    "family_3way_acc_pct": round(100.0 * v["family_ok"] / max(1, v["n"]), 2),
                    "fine_5way_acc_pct": round(100.0 * v["fine_ok"] / max(1, v["n"]), 2),
                }
                for k, v in sorted(by_class.items())
            },
        },
        "task4_plot_and_axis": {
            "scored_plots": counts["t4_plot_total"],
            "plot_mean_iou_pct": round(100.0 * float(np.mean(plot_ious)), 2) if plot_ious else 0.0,
            "plot_iou50_acc_pct": round(100.0 * counts["t4_plot_iou50"] / max(1, counts["t4_plot_total"]), 2),
            "plot_iou75_acc_pct": round(100.0 * counts["t4_plot_iou75"] / max(1, counts["t4_plot_total"]), 2),
            "tick_anchor_4px_recall_pct": round(100.0 * counts["t4_tick_hit"] / max(1, counts["t4_tick_total"]), 2),
            "tick_anchor_counts": {"hit": counts["t4_tick_hit"], "gt": counts["t4_tick_total"]},
        },
        "task5_legend": {
            "scored_charts": counts["t5_charts"],
            "legend_box_iou40": _f1_dict(counts["t5_tp40"], counts["t5_pred"], counts["t5_gt"]),
            "legend_box_iou50": _f1_dict(counts["t5_tp50"], counts["t5_pred"], counts["t5_gt"]),
            "series_count_mae": round(float(np.mean(series_errs)), 3) if series_errs else None,
            "series_count_charts": len(series_errs),
        },
        "task6a_visual_elements": {
            "scored_charts": counts["t6a_charts"],
            "bar": {
                "charts": counts["t6a_bar_charts"],
                "box_iou50": _f1_dict(counts["t6a_bar_tp50"], counts["t6a_bar_pred"], counts["t6a_bar_gt"]),
                "box_iou75": _f1_dict(counts["t6a_bar_tp75"], counts["t6a_bar_pred"], counts["t6a_bar_gt"]),
                "vertical_box_iou50": _f1_dict(counts["t6a_vbar_tp50"], counts["t6a_vbar_pred"], counts["t6a_vbar_gt"]),
                "horizontal_box_iou50": _f1_dict(counts["t6a_hbar_tp50"], counts["t6a_hbar_pred"], counts["t6a_hbar_gt"]),
                "narrow_le16_recall_pct": round(100.0 * counts["t6a_bar_narrow_tp"] / max(1, counts["t6a_bar_narrow_gt"]), 2),
                "narrow_counts": {"hit": counts["t6a_bar_narrow_tp"], "gt": counts["t6a_bar_narrow_gt"]},
                "matched_orientation_acc_pct": round(100.0 * counts["t6a_bar_orient_ok"] / max(1, counts["t6a_bar_orient_total"]), 2),
                "matched_span_within_2pct": round(100.0 * counts["t6a_bar_span_2pct"] / max(1, counts["t6a_bar_span_total"]), 2),
                "matched_span_within_5pct": round(100.0 * counts["t6a_bar_span_5pct"] / max(1, counts["t6a_bar_span_total"]), 2),
                "matched_span_total": counts["t6a_bar_span_total"],
            },
            "scatter": {
                "charts": counts["t6a_scat_charts"],
                "center_6px": _f1_dict(counts["t6a_scat_tp6px"], counts["t6a_scat_pred"], counts["t6a_scat_gt"]),
                "center_2pct_diag": _f1_dict(counts["t6a_scat_tp2pct"], counts["t6a_scat_pred"], counts["t6a_scat_gt"]),
            },
            "curve": {
                "charts": counts["t6a_curve_charts"],
                "vertex_exact_recall_pct": round(100.0 * counts["t6a_curve_v_hit"] / max(1, counts["t6a_curve_v_total"]), 2),
                "vertex_2px_recall_pct": round(100.0 * counts["t6a_curve_v_hit2px"] / max(1, counts["t6a_curve_v_total"]), 2),
                "vertex_counts": {"hit": counts["t6a_curve_v_hit"], "hit_2px": counts["t6a_curve_v_hit2px"], "gt": counts["t6a_curve_v_total"]},
                "stroke_2px_precision_pct": round(100.0 * c_prec, 2),
                "stroke_2px_recall_pct": round(100.0 * c_rec, 2),
                "stroke_2px_f1_pct": round(100.0 * c_f1, 2),
            },
        },
    }


def _eval_worker(rank: int, devices: list[str], checkpoint_str: str, ckpt_sha: str, dataset_root_str: str, rows: list[dict], score_thr: float, out_queue) -> None:
    dev = torch.device(devices[rank])
    ckpt_path = Path(checkpoint_str)
    root = Path(dataset_root_str)
    state = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
    if state.get("format") != ROUTE_C_WEIGHT_FORMAT:
        raise ValueError(f"Expected {ROUTE_C_WEIGHT_FORMAT}, got {state.get('format')!r}")
    model, _meta = restore_route_c_state(state, ckpt_path, ckpt_sha, dev)

    shard_rows = rows[rank :: len(devices)]
    agg = {
        "counts": defaultdict(int),
        "by_class": defaultdict(lambda: defaultdict(int)),
        "plot_ious": [],
        "series_count_abs_err": [],
    }
    use_bf16 = dev.type == "cuda"
    with torch.inference_mode():
        for idx, row in enumerate(shard_rows):
            with Image.open(root / row["image"]) as img:
                img = img.convert("RGB")
                orig_size = img.size
                canvas, _active, _fwd, _inv = model_canvas(img)
            rgb = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
            ann = json.loads((root / row["annotation"]).read_text())
            target = parse_pmc_annotation(ann, orig_size, (rgb.shape[1], rgb.shape[2]), gt_class=row["gt_class"])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(rgb.to(dev))
            inc = evaluate_sample_prediction(out, target, set(row["scored_task_list"]), score_thr=score_thr)
            for k, v in inc["counts"].items():
                agg["counts"][k] += int(v)
            for cls_name, d in inc["by_class"].items():
                for k, v in d.items():
                    agg["by_class"][cls_name][k] += int(v)
            agg["plot_ious"].extend(inc["plot_ious"])
            agg["series_count_abs_err"].extend(inc["series_count_abs_err"])
            if rank == 0 and (idx + 1) % 250 == 0:
                print(f"[open-eval rank0] {idx + 1}/{len(shard_rows)} shard samples done", flush=True)

    # Convert nested defaultdicts to plain dicts for multiprocessing pickle safety.
    out_queue.put(
        {
            "counts": dict(agg["counts"]),
            "by_class": {k: dict(v) for k, v in agg["by_class"].items()},
            "plot_ious": agg["plot_ious"],
            "series_count_abs_err": agg["series_count_abs_err"],
        }
    )


def evaluate_open_benchmark(
    checkpoint: Path,
    dataset_root: Path,
    *,
    devices: list[str],
    scope: str = "all",
    limit: int | None = None,
    score_thr: float = 0.5,
) -> dict:
    checkpoint = Path(checkpoint).resolve()
    ckpt_sha = sha(checkpoint)
    header = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    cfg = header["config"]
    ckpt_info = {
        "path": str(checkpoint),
        "sha256": ckpt_sha,
        "step": int(header["step"]),
        "vlm_variant": cfg.get("vlm_variant"),
        "bar_stride": int(cfg.get("bar_stride", 4)),
        "attach_vlm_lora": bool(cfg.get("attach_vlm_lora", False)),
        "devices": list(devices),
    }
    del header

    meta, rows = load_open_manifest(dataset_root, scope=scope, limit=limit)
    started = time.monotonic()

    if len(devices) == 1:
        q = _LocalQueue()
        _eval_worker(0, devices, str(checkpoint), ckpt_sha, str(dataset_root), rows, score_thr, q)
        shards = q.items
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_eval_worker,
                args=(r, devices, str(checkpoint), ckpt_sha, str(dataset_root), rows, score_thr, q),
            )
            for r in range(len(devices))
        ]
        for p in procs:
            p.start()
        shards = [q.get() for _ in procs]
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Open-eval worker exited with code {p.exitcode}")

    return aggregate_open_stats(shards, meta=meta, ckpt_info=ckpt_info, duration_seconds=time.monotonic() - started)


class _LocalQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--scope", choices=("all", "task6a"), default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--score-thr", type=float, default=0.5)
    args = parser.parse_args(argv)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    summary = evaluate_open_benchmark(
        args.checkpoint,
        args.dataset,
        devices=devices,
        scope=args.scope,
        limit=args.limit,
        score_thr=args.score_thr,
    )
    atomic_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
