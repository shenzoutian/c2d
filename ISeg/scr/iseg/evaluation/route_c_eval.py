"""Standalone Route-C evaluator on the 1,000-sample stratified real PMC val_internal split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torchvision.ops import nms

from ..assets import PACKAGE_ROOT
from ..data.iseg_v1 import ISegV1Dataset, KINDS
from ..data.pmc_real_train import PMCRealDataset
from ..evaluation.route_c_open_eval import _dilate_bool, _rasterize_polylines
from ..model.iseg_sampling import assignments
from ..training.route_c import build_model_from_config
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


def _match_boxes(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_thr: float) -> tuple[int, list[int]]:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return 0, []
    iou = _iou_matrix(pred_boxes, gt_boxes)
    pairs = assignments(torch.as_tensor(1.0 - iou))
    hits = [g for p, g in pairs if iou[p, g] >= iou_thr]
    return len(hits), hits


def _f1(tp: int, pred: int, gt: int) -> dict:
    p = tp / pred if pred else 0.0
    r = tp / gt if gt else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"tp": tp, "pred": pred, "gt": gt, "precision": round(p * 100, 2), "recall": round(r * 100, 2), "f1": round(f1 * 100, 2)}


@torch.no_grad()
def evaluate_pmc_val(
    checkpoint: Path,
    *,
    device: str = "cuda:0",
    limit: int | None = None,
    score_thr: float = 0.5,
) -> dict:
    checkpoint = Path(checkpoint).resolve()
    ckpt_sha = sha(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    model = build_model_from_config(cfg, load_pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    dev = torch.device(device)
    model.to(dev).eval()

    ds = PMCRealDataset(
        (PACKAGE_ROOT / cfg["real_pmc_dataset"]).resolve(),
        split="val_internal",
        val_size=int(cfg.get("real_pmc_val_size", 1000)),
        seed=str(cfg.get("real_pmc_split_seed", "iseg-route-c-pmc-val-v1")),
    )
    total = len(ds) if limit is None else min(len(ds), int(limit))
    started = time.monotonic()

    counts = defaultdict(int)
    plot_ious = []
    by_class = defaultdict(lambda: defaultdict(int))

    for i in range(total):
        rgb, target = ds[i]
        gt_cls = target["gt_class"]
        out = model(rgb.to(dev))

        # 1. Parent family & scatter-line marker accuracy
        parent = out["parent"]
        probs = parent["type_logits"].softmax(-1)
        exist = parent["existence"].sigmoid()
        admitted = (exist >= score_thr) & (probs.amax(-1) >= score_thr)
        top_idx = (exist * probs.amax(-1)).argmax().item()
        pred_fam = KINDS[int(probs[top_idx].argmax().item())]
        fam_ok = int(pred_fam == target["family"])
        counts["family_ok"] += fam_ok
        counts["family_total"] += 1
        by_class[gt_cls]["family_ok"] += fam_ok
        by_class[gt_cls]["n"] += 1

        if gt_cls in ("line", "scatter-line"):
            active_m = parent["has_markers_logits"][admitted].sigmoid() if admitted.any() else parent["has_markers_logits"][top_idx : top_idx + 1].sigmoid()
            pred_markers = bool(active_m.max().item() >= 0.5)
            counts["marker_ok"] += int(pred_markers == target["has_markers"])
            counts["marker_total"] += 1

        # 2. Plot box IoU
        if target["plot_xyxy"] is not None:
            pbox = out["plot"]["box"].detach().cpu().numpy()[None]
            gbox = np.asarray([target["plot_xyxy"]], dtype=np.float32)
            plot_ious.append(float(_iou_matrix(pbox, gbox)[0, 0]))

        # 3. Legend anchor box F1 (IoU >= 0.4), only on charts with Task 5 annotations present.
        if target.get("has_task5", False):
            counts["leg_charts"] += 1
            leg_gt = np.asarray(target["legend_boxes"], dtype=np.float32)
            leg_keep = out["legend"]["scores"].sigmoid() >= score_thr
            leg_pred = out["legend"]["boxes_xyxy"][leg_keep].detach().cpu().numpy()
            tp_l, _ = _match_boxes(leg_pred, leg_gt, 0.4)
            counts["leg_tp"] += tp_l
            counts["leg_pred"] += len(leg_pred)
            counts["leg_gt"] += len(leg_gt)

        # 4. Bar box F1 (IoU >= 0.5) + narrow bar recall (min(w, h) <= 16 px), only on Task 6 annotated or non-bar charts.
        if target.get("has_task6", False) or target["family"] != "bar":
            bar_gt = np.asarray(target["bar_boxes"], dtype=np.float32)
            bar_scores = out["bars"]["existence"].sigmoid()
            bar_keep = bar_scores >= score_thr
            if bar_keep.any():
                b_boxes = out["bars"]["boxes_xyxy"][bar_keep].float()
                b_scores = bar_scores[bar_keep].float()
                keep_nms = nms(b_boxes, b_scores, 0.5)
                bar_pred = b_boxes[keep_nms].detach().cpu().numpy()
            else:
                bar_pred = np.zeros((0, 4), dtype=np.float32)
            tp_b, hit_b = _match_boxes(bar_pred, bar_gt, 0.5)
            counts["bar_tp"] += tp_b
            counts["bar_pred"] += len(bar_pred)
            counts["bar_gt"] += len(bar_gt)
            if len(bar_gt):
                counts["bar_gt_charts"] += 1
                widths = np.minimum(bar_gt[:, 2] - bar_gt[:, 0], bar_gt[:, 3] - bar_gt[:, 1])
                narrow_idx = set(np.flatnonzero(widths <= 16.0).tolist())
                counts["bar_narrow_gt"] += len(narrow_idx)
                counts["bar_narrow_tp"] += len(narrow_idx.intersection(hit_b))

        # 5. Scatter center F1 (within 6 px), only on Task 6 annotated or non-scatter charts.
        if target.get("has_task6", False) or (target["family"] != "scatter" and not target.get("has_markers")):
            scat_gt = np.concatenate(target["scatter_groups"], axis=0) if target["scatter_groups"] else np.zeros((0, 2), np.float32)
            scat_keep = out["scatters"]["existence"].sigmoid() >= score_thr
            scat_pred = out["scatters"]["centers_xy"][scat_keep].detach().cpu().numpy()
            tp_s = 0
            if len(scat_pred) and len(scat_gt):
                dist = np.linalg.norm(scat_pred[:, None, :] - scat_gt[None, :, :], axis=-1)
                pairs = assignments(torch.as_tensor(dist))
                tp_s = sum(1 for p, g in pairs if dist[p, g] <= 6.0)
            counts["scat_tp"] += tp_s
            counts["scat_pred"] += len(scat_pred)
            counts["scat_gt"] += len(scat_gt)

        # 6. Curve vertex recall + 2-px stroke precision/recall/F1 inside plot region
        if target["line_groups"]:
            fg = out["curves"]["foreground_logits"].sigmoid().detach().cpu().numpy()
            h, w = fg.shape
            fg_mask = fg >= 0.5
            fg_dil2 = _dilate_bool(fg_mask, radius=2)
            pts = np.concatenate(target["line_groups"], axis=0)
            ix = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
            iy = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
            counts["curve_v_hit"] += int(fg_mask[iy, ix].sum())
            counts["curve_v_total"] += len(pts)

            gt_stroke = _rasterize_polylines(target["line_groups"], (h, w), width=3)
            gt_dil2 = _dilate_bool(gt_stroke, radius=2)
            pbox = target["plot_xyxy"] if target["plot_xyxy"] is not None else [0.0, 0.0, float(w), float(h)]
            px0, py0 = max(0, int(np.floor(pbox[0]))), max(0, int(np.floor(pbox[1])))
            px1, py1 = min(w, int(np.ceil(pbox[2]))), min(h, int(np.ceil(pbox[3])))
            pred_roi, gt_roi = fg_mask[py0:py1, px0:px1], gt_stroke[py0:py1, px0:px1]
            counts["curve_px_tp_prec"] += int((pred_roi & gt_dil2[py0:py1, px0:px1]).sum())
            counts["curve_px_pred"] += int(pred_roi.sum())
            counts["curve_px_tp_rec"] += int((gt_roi & fg_dil2[py0:py1, px0:px1]).sum())
            counts["curve_px_gt"] += int(gt_roi.sum())

    c_prec = counts["curve_px_tp_prec"] / max(1, counts["curve_px_pred"])
    c_rec = counts["curve_px_tp_rec"] / max(1, counts["curve_px_gt"])
    c_f1 = 2.0 * c_prec * c_rec / (c_prec + c_rec) if (c_prec + c_rec) else 0.0

    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "step": saved.get("step"),
        "vlm_variant": cfg.get("vlm_variant"),
        "samples_evaluated": total,
        "duration_seconds": round(time.monotonic() - started, 2),
        "family_accuracy_pct": round(100.0 * counts["family_ok"] / max(1, counts["family_total"]), 2),
        "scatter_line_marker_acc_pct": round(100.0 * counts["marker_ok"] / max(1, counts["marker_total"]), 2),
        "plot_mean_iou_pct": round(100.0 * float(np.mean(plot_ious)), 2) if plot_ious else 0.0,
        "legend_box_iou40": _f1(counts["leg_tp"], counts["leg_pred"], counts["leg_gt"]),
        "bar_box_iou50": _f1(counts["bar_tp"], counts["bar_pred"], counts["bar_gt"]),
        "bar_narrow_le16_recall_pct": round(100.0 * counts["bar_narrow_tp"] / max(1, counts["bar_narrow_gt"]), 2),
        "bar_narrow_counts": {"hit": counts["bar_narrow_tp"], "gt": counts["bar_narrow_gt"]},
        "scatter_center_6px": _f1(counts["scat_tp"], counts["scat_pred"], counts["scat_gt"]),
        "curve_vertex_recall_pct": round(100.0 * counts["curve_v_hit"] / max(1, counts["curve_v_total"]), 2),
        "curve_stroke_2px": {
            "precision": round(100.0 * c_prec, 2),
            "recall": round(100.0 * c_rec, 2),
            "f1": round(100.0 * c_f1, 2),
        },
        "by_class_family_acc": {
            k: round(100.0 * v["family_ok"] / max(1, v["n"]), 2) for k, v in sorted(by_class.items())
        },
    }


@torch.no_grad()
def evaluate_strong_legend_match(
    checkpoint: Path,
    *,
    device: str = "cuda:0",
    limit: int = 1000,
) -> dict:
    """Evaluate exact end-to-end legend_box -> series_parent matching accuracy on database-ISeg val."""
    from ISeg.ISeg_f2d.route_c_export import route_c_native_predictions

    checkpoint = Path(checkpoint).resolve()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    model = build_model_from_config(cfg, load_pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    dev = torch.device(device)
    model.to(dev).eval()

    ds = ISegV1Dataset((PACKAGE_ROOT / cfg["strong_dataset"]).resolve(), split="val")
    total = min(len(ds), int(limit))
    gt_pairs_total = 0
    matched_neural = 0
    matched_total = 0
    correct_exact = 0
    started = time.monotonic()

    for i in range(total):
        rgb, target = ds[i]
        gt_parents = [p for p in target.get("parents") or [] if p.get("legend_xyxy") and p.get("series_xyxy")]
        if not gt_parents:
            continue
        rgb_np = rgb.permute(1, 2, 0).numpy()
        out = model(rgb.to(dev))
        native = route_c_native_predictions(out, target.get("id", f"val_{i}"), rgb_np=rgb_np)

        # Compute predicted parent spatial boxes from emitted children for Hungarian alignment to GT parents.
        h, w = target["size"]
        pred_boxes = []
        pred_parents = []
        by_pid = defaultdict(list)
        for ch in native["children"]:
            by_pid[ch["parent_id"]].append(ch)
        for p in native["parents"]:
            chs = by_pid.get(p["id"], [])
            if not chs:
                continue
            xs0, ys0, xs1, ys1 = [], [], [], []
            for ch in chs:
                if ch["kind"] == "bar":
                    pts = np.asarray(ch["ends_xyxy"], dtype=np.float32).reshape(-1, 2)
                    xs0.append(float(pts[:, 0].min())); ys0.append(float(pts[:, 1].min()))
                    xs1.append(float(pts[:, 0].max())); ys1.append(float(pts[:, 1].max()))
                elif ch["kind"] == "scatter":
                    cx, cy = ch["center_xy"]
                    xs0.append(cx - 3); ys0.append(cy - 3); xs1.append(cx + 3); ys1.append(cy + 3)
                else:
                    bb = (ch.get("geometry_mask") or {}).get("xyxy")
                    if bb and bb[2] > bb[0] and bb[3] > bb[1]:
                        xs0.append(bb[0]); ys0.append(bb[1]); xs1.append(bb[2]); ys1.append(bb[3])
            if xs0:
                pred_boxes.append([min(xs0), min(ys0), max(xs1), max(ys1)])
                pred_parents.append(p)

        gt_pairs_total += len(gt_parents)
        if not pred_boxes:
            continue
        gt_sboxes = np.asarray([p["series_xyxy"] for p in gt_parents], dtype=np.float32)
        pr_sboxes = np.asarray(pred_boxes, dtype=np.float32)
        iou = _iou_matrix(pr_sboxes, gt_sboxes)
        pairs = assignments(torch.as_tensor(1.0 - iou))
        for pi, gi in pairs:
            if iou[pi, gi] < 0.25:
                continue
            lm = pred_parents[pi].get("legend_match")
            if not lm:
                continue
            matched_total += 1
            if lm.get("method") == "iseg_v5_legend_prototype_matcher.v1":
                matched_neural += 1
            pred_lbox = np.asarray([lm["box_xyxy"]], dtype=np.float32)
            gt_lbox = np.asarray([gt_parents[gi]["legend_xyxy"]], dtype=np.float32)
            if float(_iou_matrix(pred_lbox, gt_lbox)[0, 0]) >= 0.35:
                correct_exact += 1

    return {
        "checkpoint": str(checkpoint),
        "samples_scanned": total,
        "gt_legend_series_pairs": gt_pairs_total,
        "matched_total": matched_total,
        "matched_neural": matched_neural,
        "correct_exact": correct_exact,
        "precision_pct": round(100.0 * correct_exact / max(1, matched_total), 2),
        "recall_pct": round(100.0 * correct_exact / max(1, gt_pairs_total), 2),
        "neural_share_pct": round(100.0 * matched_neural / max(1, matched_total), 2),
        "duration_seconds": round(time.monotonic() - started, 2),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strong-val-limit", type=int, default=0)
    args = parser.parse_args(argv)
    summary = evaluate_pmc_val(args.checkpoint, device=args.device, limit=args.limit)
    if args.strong_val_limit > 0:
        summary["strong_val_legend_match"] = evaluate_strong_legend_match(
            args.checkpoint, device=args.device, limit=args.strong_val_limit
        )
    atomic_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
