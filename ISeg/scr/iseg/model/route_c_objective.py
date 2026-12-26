"""Unified strong (50k) + real-PMC weak supervision objective for ISeg Route-C."""
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from ..data.iseg_v1 import KINDS, mask_array
from .iseg_fields import plot_loss
from .iseg_route_c import ROUTE_C_ARCHITECTURE
from .iseg_sampling import assignments

ROUTE_C_LOSS_WEIGHT_KEYS = frozenset({
    "parent",
    "legend_anchor",
    "legend_match",
    "coordinate",
    "curve_geometry",
    "scatter_geometry",
    "bar_geometry",
    "ownership",
})


def resolve_route_c_weights(loss_weights: dict | None) -> dict[str, float]:
    weights = dict.fromkeys(ROUTE_C_LOSS_WEIGHT_KEYS, 1.0)
    if loss_weights is None:
        return weights
    unknown = set(loss_weights) - ROUTE_C_LOSS_WEIGHT_KEYS
    if unknown:
        raise ValueError(f"Unknown Route-C loss weight keys: {sorted(unknown)}")
    for key, val in loss_weights.items():
        num = float(val)
        if not np.isfinite(num) or num < 0:
            raise ValueError(f"Invalid Route-C loss weight {key}={val!r}")
        weights[key] = num
    return weights


def _box_iou_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter_x0 = torch.maximum(a[:, None, 0], b[None, :, 0])
    inter_y0 = torch.maximum(a[:, None, 1], b[None, :, 1])
    inter_x1 = torch.minimum(a[:, None, 2], b[None, :, 2])
    inter_y1 = torch.minimum(a[:, None, 3], b[None, :, 3])
    inter = (inter_x1 - inter_x0).clamp_min(0) * (inter_y1 - inter_y0).clamp_min(0)
    area_a = (a[:, 2] - a[:, 0]).clamp_min(0) * (a[:, 3] - a[:, 1]).clamp_min(0)
    area_b = (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)
    union = (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-6)
    return inter / union


def _primitive_contrastive_loss(
    embeds: torch.Tensor | None,
    indices: list[int],
    labels: list[int],
    *,
    tau: float = 0.12,
) -> torch.Tensor | None:
    """Supervised InfoNCE pulling same-series primitives together and pushing distinct series apart."""
    if embeds is None or len(indices) < 2 or len(set(labels)) < 2:
        return None
    z = embeds[indices].float()
    lbl = torch.tensor(labels, dtype=torch.long, device=z.device)
    n = z.shape[0]
    sim = (z @ z.T) / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (lbl[:, None] == lbl[None, :]) & ~eye
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return None
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.float().sum(dim=1).clamp_min(1.0)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt
    return -mean_log_pos[has_pos].mean()


def legend_match_loss(
    legend: dict,
    gt_boxes: list[list[float]],
    size: tuple[int, int],
    zero: torch.Tensor,
    *,
    gt_slots: list[int | None] | None = None,
    active_slots: list[int] | None = None,
) -> torch.Tensor:
    """Supervise end-to-end LegendPrototypeMatcher logits [L, K+1] on strong (exact) and weak PMC (marginal) charts."""
    proto_logits = legend.get("prototype_logits")
    if proto_logits is None or proto_logits.shape[0] == 0:
        return zero
    num_leg, num_cols = proto_logits.shape
    k = num_cols - 1
    pred_boxes = legend["boxes_xyxy"].detach().float()
    h, w = size

    if not gt_boxes:
        unk_t = torch.full((num_leg,), k, dtype=torch.long, device=proto_logits.device)
        return 0.25 * F.cross_entropy(proto_logits, unk_t)

    gt_t = pred_boxes.new_tensor(gt_boxes)
    iou = _box_iou_matrix(pred_boxes, gt_t)  # [L, G]
    pred_c = 0.5 * (pred_boxes[:, :2] + pred_boxes[:, 2:])
    gt_c = 0.5 * (gt_t[:, :2] + gt_t[:, 2:])
    diag = max(1.0, float(np.hypot(h, w)))
    cost = (1.0 - iou) + 0.15 * (torch.cdist(pred_c, gt_c) / diag)
    pairs = assignments(cost)

    # Accept a proposal-to-GT legend match if IoU >= 0.30 or predicted center falls within GT box (+4 px margin).
    accepted: list[tuple[int, int]] = []
    for q, g in pairs:
        cx, cy = float(pred_c[q, 0]), float(pred_c[q, 1])
        gx0, gy0, gx1, gy1 = [float(v) for v in gt_boxes[g]]
        inside = (gx0 - 4.0 <= cx <= gx1 + 4.0) and (gy0 - 4.0 <= cy <= gy1 + 4.0)
        if float(iou[q, g]) >= 0.30 or inside:
            accepted.append((q, g))

    terms = []
    matched_q = {q for q, _ in accepted}
    # Proposals with near-zero overlap against all GT legend boxes must map to no_series (K).
    max_iou = iou.amax(dim=1)
    unmatched_q = [q for q in range(num_leg) if q not in matched_q and float(max_iou[q]) < 0.10]
    if unmatched_q:
        unk_t = torch.full((len(unmatched_q),), k, dtype=torch.long, device=proto_logits.device)
        terms.append(0.4 * F.cross_entropy(proto_logits[unmatched_q], unk_t))

    if gt_slots is not None:
        # Strong supervision: exact legend box -> parent prototype slot bijection.
        pos_q, pos_s = [], []
        seen_slots = set()
        for q, g in accepted:
            slot = gt_slots[g]
            if slot is not None and slot not in seen_slots:
                pos_q.append(q)
                pos_s.append(int(slot))
                seen_slots.add(int(slot))
        if pos_q:
            t_s = torch.tensor(pos_s, dtype=torch.long, device=proto_logits.device)
            terms.append(F.cross_entropy(proto_logits[pos_q], t_s))
            if len(pos_q) >= 2:
                # Bidirectional symmetric CE (slot -> legend) prevents multiple legends collapsing to one prototype.
                sub = proto_logits[pos_q][:, pos_s]  # [M, M]
                eye_t = torch.arange(len(pos_q), dtype=torch.long, device=proto_logits.device)
                terms.append(F.cross_entropy(sub.T, eye_t))
    elif active_slots:
        # Weak PMC Task 5 supervision: matched legend boxes must align to active series slots without collapse.
        pos_q = [q for q, _ in accepted]
        if pos_q:
            act_t = torch.tensor(active_slots, dtype=torch.long, device=proto_logits.device)
            log_p = proto_logits[pos_q].log_softmax(-1)  # [M_l, K+1]
            terms.append(-log_p[:, act_t].logsumexp(dim=-1).mean())
            if len(pos_q) >= 2 and len(active_slots) >= 2:
                # Column coverage encourages every active slot to attract at least one legend symbol.
                col_log_p = proto_logits[pos_q][:, act_t].log_softmax(dim=0)  # [M_l, A]
                terms.append(0.5 * (-col_log_p.amax(dim=0).mean()))

    return torch.stack(terms).mean() if terms else zero


def _box_giou_diag(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter_x0 = torch.maximum(a[:, 0], b[:, 0])
    inter_y0 = torch.maximum(a[:, 1], b[:, 1])
    inter_x1 = torch.minimum(a[:, 2], b[:, 2])
    inter_y1 = torch.minimum(a[:, 3], b[:, 3])
    inter = (inter_x1 - inter_x0).clamp_min(0) * (inter_y1 - inter_y0).clamp_min(0)
    area_a = (a[:, 2] - a[:, 0]).clamp_min(0) * (a[:, 3] - a[:, 1]).clamp_min(0)
    area_b = (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)
    union = (area_a + area_b - inter).clamp_min(1e-6)
    iou = inter / union
    enc_x0 = torch.minimum(a[:, 0], b[:, 0])
    enc_y0 = torch.minimum(a[:, 1], b[:, 1])
    enc_x1 = torch.maximum(a[:, 2], b[:, 2])
    enc_y1 = torch.maximum(a[:, 3], b[:, 3])
    enc_area = ((enc_x1 - enc_x0).clamp_min(0) * (enc_y1 - enc_y0).clamp_min(0)).clamp_min(1e-6)
    return iou - (enc_area - union) / enc_area


def _balanced_bce_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    target_f = target.float()
    pos = target_f.sum()
    if pos > 0:
        pos_loss = F.softplus(-logits[target]).mean()
    else:
        pos_loss = logits.sum() * 0.0
    neg = ~target
    if neg.any():
        neg_vals = logits[neg]
        k = min(neg_vals.numel(), max(256, int(pos.item()) * 4))
        neg_loss = F.softplus(neg_vals.topk(k).values).mean()
    else:
        neg_loss = logits.sum() * 0.0
    probs = logits.sigmoid()
    dice = 1.0 - (2.0 * (probs * target_f).sum() + 1.0) / (probs.sum() + target_f.sum() + 1.0)
    return 0.75 * pos_loss + 0.5 * neg_loss + dice


def legend_anchor_loss(legend: dict, legend_boxes: list[list[float]], size: tuple[int, int], zero: torch.Tensor) -> torch.Tensor:
    heatmap = legend["heatmap"]  # [Hf, Wf]
    extents = legend["extents"]  # [4, Hf, Wf]
    hf, wf = heatmap.shape
    h, w = size
    padded_h, padded_w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    sx, sy = padded_w / wf, padded_h / hf

    truth = torch.zeros_like(heatmap, dtype=torch.bool)
    terms = []
    if legend_boxes:
        boxes = heatmap.new_tensor(legend_boxes)  # [L, 4]
        cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
        cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
        ix = (cx / sx).long().clamp(0, wf - 1)
        iy = (cy / sy).long().clamp(0, hf - 1)
        truth[iy, ix] = True
        terms.append(2.0 * F.softplus(-heatmap[iy, ix]).mean())
        target_ext = torch.stack((cx - boxes[:, 0], cy - boxes[:, 1], boxes[:, 2] - cx, boxes[:, 3] - cy), dim=-1)
        pred_ext = extents[:, iy, ix].T
        terms.append(F.smooth_l1_loss(pred_ext / max(sx, sy), target_ext.clamp_min(0.5) / max(sx, sy)))
    neg = ~F.max_pool2d(truth[None, None].float(), 3, 1, 1)[0, 0].bool()
    if neg.any():
        bg = heatmap[neg]
        scale_neg = 1.0 if legend_boxes else 0.25
        terms.append(scale_neg * F.softplus(bg.topk(min(bg.numel(), max(32, 4 * len(legend_boxes)))).values).mean())
    return torch.stack(terms).mean() if terms else zero


def bottom_up_bar_loss(
    bars: dict,
    bar_boxes: list[list[float]],
    size: tuple[int, int],
    zero: torch.Tensor,
    *,
    bar_meta: list[dict] | None = None,
    suppress_when_empty: bool = True,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    scores_map = bars["scores_map"]  # [S, Hf, Wf]
    centers_map = bars["centers_map"]  # [S, Hf, Wf, 2]
    spans_map = bars["spans_map"]  # [S, Hf, Wf, 2]
    pred_boxes = bars["boxes_xyxy"]
    pred_scores = bars["existence"]
    num_slots, hf, wf = scores_map.shape
    h, w = size
    padded_h, padded_w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    sx, sy = padded_w / wf, padded_h / hf
    scale = pred_boxes.new_tensor([w, h, w, h]).clamp_min(1.0)

    if not bar_boxes:
        if not suppress_when_empty or scores_map.numel() == 0:
            return zero, []
        flat = scores_map.reshape(-1)
        return 0.25 * F.softplus(flat.topk(min(64, flat.numel())).values).mean(), []

    gt = pred_boxes.new_tensor(bar_boxes)
    terms = []

    # 1. Dense multi-slot center-cell supervision (prevents top-k score collapse & resolves narrow-bar collisions).
    gt_cx = (gt[:, 0] + gt[:, 2]) * 0.5
    gt_cy = (gt[:, 1] + gt[:, 3]) * 0.5
    gt_bw = (gt[:, 2] - gt[:, 0]).clamp_min(1.0)
    gt_bh = (gt[:, 3] - gt[:, 1]).clamp_min(1.0)
    ix = (gt_cx / sx).long().clamp(0, wf - 1)
    iy = (gt_cy / sy).long().clamp(0, hf - 1)

    cell_occ: dict[tuple[int, int], int] = {}
    pos_slots, pos_y, pos_x, pos_g = [], [], [], []
    truth_mask = torch.zeros((num_slots, hf, wf), dtype=torch.bool, device=scores_map.device)
    for g_i in range(len(bar_boxes)):
        cy_i, cx_i = int(iy[g_i].item()), int(ix[g_i].item())
        used = cell_occ.get((cy_i, cx_i), 0)
        if used < num_slots:
            slot_i = used
            cell_occ[(cy_i, cx_i)] = used + 1
            truth_mask[slot_i, cy_i, cx_i] = True
            pos_slots.append(slot_i)
            pos_y.append(cy_i)
            pos_x.append(cx_i)
            pos_g.append(g_i)

    if pos_g:
        s_t = torch.tensor(pos_slots, dtype=torch.long, device=scores_map.device)
        y_t = torch.tensor(pos_y, dtype=torch.long, device=scores_map.device)
        x_t = torch.tensor(pos_x, dtype=torch.long, device=scores_map.device)
        g_t = torch.tensor(pos_g, dtype=torch.long, device=scores_map.device)
        # Narrow-bar adaptive weighting boosts recall on <= 16 px bars without hurting wide bars.
        min_span_dense = torch.minimum(gt_bw[g_t], gt_bh[g_t]).clamp(4.0, 16.0)
        w_dense = (16.0 / min_span_dense).sqrt().clamp(1.0, 2.0)
        w_dense_norm = w_dense / w_dense.mean().clamp_min(1e-6)
        # Positive dense classification + direct center/span regression at GT cells.
        terms.append(2.0 * (F.softplus(-scores_map[s_t, y_t, x_t]) * w_dense_norm).mean())
        gt_centers = torch.stack((gt_cx[g_t], gt_cy[g_t]), dim=-1)
        gt_spans = torch.stack((gt_bw[g_t], gt_bh[g_t]), dim=-1)
        stride_vec = scores_map.new_tensor([sx, sy])
        terms.append(
            (F.smooth_l1_loss(centers_map[s_t, y_t, x_t] / stride_vec, gt_centers / stride_vec, reduction="none").mean(-1) * w_dense_norm).mean()
        )
        terms.append(
            (F.smooth_l1_loss(spans_map[s_t, y_t, x_t].log(), gt_spans.log(), reduction="none").mean(-1) * w_dense_norm).mean()
        )

    # Ignore 3x3 neighborhood of each positive cell in its slot (3x3 NMS & proposal-level neg_prop suppress duplicates)
    # so narrow bars with half-cell centers do not suffer conflicting positive/negative gradients on adjacent cells.
    ignore_cells = F.max_pool2d(truth_mask[:, None].float(), 3, 1, 1)[:, 0] > 0.5
    neg_cells = ~ignore_cells
    if neg_cells.any():
        bg = scores_map[neg_cells]
        terms.append(1.5 * F.softplus(bg.topk(min(bg.numel(), max(512, 16 * len(bar_boxes)))).values).mean())

    # 2. Proposal-level Hungarian matching for IoU, orientation, dual endpoints, and ownership pairs.
    cost = torch.cdist(pred_boxes.detach() / scale, gt / scale, p=1)
    pairs = assignments(cost)
    if pairs:
        q_idx, g_idx = [p[0] for p in pairs], [p[1] for p in pairs]
        min_span_prop = torch.minimum(gt_bw[g_idx], gt_bh[g_idx]).clamp(4.0, 16.0)
        w_prop = (16.0 / min_span_prop).sqrt().clamp(1.0, 2.0)
        w_prop_norm = w_prop / w_prop.mean().clamp_min(1e-6)
        # Pixel-scaled L1 (/4 px) + 2.5x GIoU drives subpixel cap localization (1-2 px).
        terms.append((F.l1_loss(pred_boxes[q_idx] / 4.0, gt[g_idx] / 4.0, reduction="none").mean(-1) * w_prop_norm).mean())
        terms.append(2.5 * ((1.0 - _box_giou_diag(pred_boxes[q_idx], gt[g_idx])) * w_prop_norm).mean())
        terms.append((F.softplus(-pred_scores[q_idx]) * w_prop_norm).mean())
        # Directly push down EVERY unmatched top-k bar proposal so false positives cannot survive threshold 0.5.
        neg_prop = torch.ones(pred_scores.shape[0], dtype=torch.bool, device=pred_scores.device)
        neg_prop[q_idx] = False
        if neg_prop.any():
            terms.append(1.5 * F.softplus(pred_scores[neg_prop]).mean())

        if bar_meta is not None:
            orient_targets = pred_scores.new_tensor(
                [1.0 if bar_meta[g]["orientation"] == "horizontal" else 0.0 for g in g_idx]
            )
            terms.append(F.binary_cross_entropy_with_logits(bars["orientation_logits"][q_idx], orient_targets))
            end_terms = []
            vis_terms = []
            for q, g in pairs:
                meta = bar_meta[g]
                eps = meta.get("endpoints") or []
                if len(eps) != 2:
                    continue
                normal = 0 if meta["orientation"] == "horizontal" else 1
                e0, e1 = eps[0], eps[1]
                if e0.get("point_xy") and e1.get("point_xy") and e0["point_xy"][normal] > e1["point_xy"][normal]:
                    e0, e1 = e1, e0
                for ei, ep in enumerate((e0, e1)):
                    status = ep.get("status")
                    if status in ("visible", "occluded"):
                        vis_t = 1.0 if status == "visible" else 0.0
                        vis_terms.append(F.binary_cross_entropy_with_logits(
                            bars["endpoint_visibility"][q, ei], pred_scores.new_tensor(vis_t)
                        ))
                    if status in ("visible", "pmc_cap") and ep.get("point_xy"):
                        gt_pt = pred_boxes.new_tensor(ep["point_xy"])
                        end_terms.append(F.l1_loss(bars["endpoints_xy"][q, ei] / 8.0, gt_pt / 8.0))
            if end_terms:
                terms.append(torch.stack(end_terms).mean())
            if vis_terms:
                terms.append(0.5 * torch.stack(vis_terms).mean())
    return torch.stack(terms).mean(), pairs


def bottom_up_scatter_loss(
    scatters: dict,
    scatter_groups: list[np.ndarray],
    text_boxes: list[list[float]],
    size: tuple[int, int],
    zero: torch.Tensor,
    *,
    suppress_when_empty: bool = True,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    heatmap = scatters["heatmap"]  # [Hs, Ws]
    pred_xy = scatters["centers_xy"]
    pred_scores = scatters["existence"]
    hs, ws = heatmap.shape
    h, w = size
    padded_h, padded_w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    sx, sy = padded_w / ws, padded_h / hs
    terms = []
    pairs: list[tuple[int, int]] = []
    gt_pts = None

    if scatter_groups:
        gt_pts = pred_xy.new_tensor(np.concatenate(scatter_groups, axis=0))
        # Dense center-cell heatmap supervision so missed peaks always receive positive gradient.
        ix = (gt_pts[:, 0] / sx).long().clamp(0, ws - 1)
        iy = (gt_pts[:, 1] / sy).long().clamp(0, hs - 1)
        truth = torch.zeros_like(heatmap, dtype=torch.bool)
        truth[iy, ix] = True
        terms.append(2.0 * F.softplus(-heatmap[iy, ix]).mean())
        neg_cells = ~F.max_pool2d(truth[None, None].float(), 3, 1, 1)[0, 0].bool()
        if neg_cells.any():
            bg = heatmap[neg_cells]
            terms.append(F.softplus(bg.topk(min(bg.numel(), max(64, 4 * len(gt_pts)))).values).mean())

        dist = torch.cdist(pred_xy.detach(), gt_pts)
        pairs = assignments(dist)
        if pairs:
            q_idx, g_idx = [p[0] for p in pairs], [p[1] for p in pairs]
            terms.append(F.smooth_l1_loss(pred_xy[q_idx] / 4.0, gt_pts[g_idx] / 4.0))
            terms.append(F.softplus(-pred_scores[q_idx]).mean())
            # Suppress unmatched top-k scatter proposals far (>8 px) from GT markers without hurting dense cluster recall.
            neg_prop = torch.ones(pred_scores.shape[0], dtype=torch.bool, device=pred_scores.device)
            neg_prop[q_idx] = False
            if neg_prop.any():
                neg_prop &= torch.cdist(pred_xy.detach(), gt_pts).amin(dim=-1) > 8.0
            if neg_prop.any():
                terms.append(0.30 * F.softplus(pred_scores[neg_prop]).mean())
    elif suppress_when_empty and heatmap.numel() > 0:
        flat = heatmap.reshape(-1)
        terms.append(0.25 * F.softplus(flat.topk(min(64, flat.numel())).values).mean())

    # Suppress scatter false positives inside OCR text boxes.
    if text_boxes and pred_xy.numel() > 0:
        tb = pred_xy.new_tensor(text_boxes)
        inside = (
            (pred_xy[:, None, 0] >= tb[None, :, 0]) & (pred_xy[:, None, 0] <= tb[None, :, 2])
            & (pred_xy[:, None, 1] >= tb[None, :, 1]) & (pred_xy[:, None, 1] <= tb[None, :, 3])
        ).any(dim=1)
        if gt_pts is not None and inside.any():
            inside &= torch.cdist(pred_xy.detach(), gt_pts).amin(dim=-1) > 5.0
        if inside.any():
            scores = pred_scores[inside]
            terms.append(0.5 * F.softplus(scores.topk(min(64, scores.numel())).values).mean())
    return (torch.stack(terms).mean() if terms else zero), pairs


def _rasterize_curve_stroke(line_groups: list[np.ndarray], size: tuple[int, int], width: int = 3) -> np.ndarray:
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


def bottom_up_curve_loss(
    curves: dict,
    line_groups: list[np.ndarray],
    size: tuple[int, int],
    zero: torch.Tensor,
    *,
    group_slots: list[int] | None = None,
    candidate_slots: list[int] | None = None,
    dense_fg_mask: torch.Tensor | None = None,
    suppress_when_empty: bool = True,
) -> torch.Tensor:
    fg = curves["foreground_logits"]  # [H, W]
    series_s2 = curves["series_logits_s2"]  # [K, H/2, W/2]
    h, w = size
    num_slots, hs, ws = series_s2.shape
    padded_h, padded_w = (h + 31) // 32 * 32, (w + 31) // 32 * 32

    terms = []
    if dense_fg_mask is not None:
        terms.append(_balanced_bce_dice(fg, dense_fg_mask))
    elif not line_groups and suppress_when_empty:
        bg = fg.flatten()
        terms.append(0.25 * F.softplus(bg.topk(min(256, bg.numel())).values).mean())

    if line_groups:
        fg_terms = []
        group_costs = []
        sampled_s2: list[tuple[torch.Tensor, torch.Tensor]] = []
        for pts in line_groups:
            sampled = pts[:: max(1, len(pts) // 256)]
            xy = fg.new_tensor(sampled)
            ix = xy[:, 0].round().long().clamp(0, w - 1)
            iy = xy[:, 1].round().long().clamp(0, h - 1)
            if dense_fg_mask is None:
                fg_terms.append(1.5 * F.softplus(-fg[iy, ix]).mean())
            sx = (xy[:, 0] * ws / padded_w).round().long().clamp(0, ws - 1)
            sy = (xy[:, 1] * hs / padded_h).round().long().clamp(0, hs - 1)
            sampled_s2.append((sy, sx))
            group_costs.append(F.softplus(-series_s2[:, sy, sx]).mean(dim=-1))

        if dense_fg_mask is None:
            # Rasterize GT polylines with a crisp 2-px stroke and 5x5 ignore halo so real PMC curves stay tight.
            stroke_np = _rasterize_curve_stroke(line_groups, (h, w), width=2)
            stroke_mask = torch.as_tensor(stroke_np, device=fg.device, dtype=torch.bool)
            if stroke_mask.any():
                fg_terms.append(1.5 * F.softplus(-fg[stroke_mask]).mean())
                ignore_halo = F.max_pool2d(stroke_mask[None, None].float(), kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
                neg_mask = ~ignore_halo
                if neg_mask.any():
                    bg_logits = fg[neg_mask]
                    k_hard = min(bg_logits.numel(), max(512, int(stroke_mask.sum().item()) * 4))
                    hard_bg = bg_logits.topk(k_hard).values
                    fg_terms.append(1.5 * F.softplus(hard_bg).mean() + 0.5 * F.softplus(bg_logits).mean())

        if fg_terms:
            terms.append(torch.stack(fg_terms).mean())

        cost_mat = torch.stack(group_costs, dim=-1)  # [K, G]
        matched: list[tuple[int, int]] = []
        if group_slots is not None:
            matched = [(int(s), g) for g, s in enumerate(group_slots) if s is not None]
        elif candidate_slots and len(candidate_slots) >= len(line_groups):
            cand = [int(s) for s in candidate_slots]
            sub_pairs = assignments(cost_mat[cand].detach())
            matched = [(cand[r], g) for r, g in sub_pairs]
        else:
            matched = [(int(r), int(g)) for r, g in assignments(cost_mat.detach())]

        if matched:
            k_idx = [m[0] for m in matched]
            g_idx = [m[1] for m in matched]
            terms.append(cost_mat[k_idx, g_idx].mean())

            # Cross-series pixel repulsion on multi-line charts so distinct curves cannot collapse onto one slot.
            if len(matched) >= 2:
                occ = torch.zeros((len(matched), hs, ws), device=series_s2.device, dtype=torch.float32)
                for m_pos, (_sk, gi) in enumerate(matched):
                    sy_g, sx_g = sampled_s2[gi]
                    occ[m_pos, sy_g, sx_g] = 1.0
                occ_dil = F.max_pool2d(occ[:, None], kernel_size=3, stride=1, padding=1)[:, 0] > 0.5
                overlap_cnt = occ_dil.sum(dim=0)  # [Hs, Ws]
                ce_terms = []
                matched_slots_t = torch.tensor(k_idx, dtype=torch.long, device=series_s2.device)
                for m_pos, (_sk, gi) in enumerate(matched):
                    sy_g, sx_g = sampled_s2[gi]
                    clean = overlap_cnt[sy_g, sx_g] == 1
                    if clean.any():
                        logits_m = series_s2[matched_slots_t][:, sy_g[clean], sx_g[clean]].T  # [N_clean, M]
                        target_m = torch.full((logits_m.shape[0],), m_pos, dtype=torch.long, device=series_s2.device)
                        ce_terms.append(F.cross_entropy(logits_m, target_m))
                if ce_terms:
                    terms.append(3.0 * torch.stack(ce_terms).mean())

            # Suppress unmatched slots at curve pixels so empty prototypes do not steal foreground support.
            matched_set = set(k_idx)
            other_slots = [s for s in range(num_slots) if s not in matched_set]
            if other_slots:
                all_sy = torch.cat([sampled_s2[gi][0] for gi in g_idx])
                all_sx = torch.cat([sampled_s2[gi][1] for gi in g_idx])
                other_t = torch.tensor(other_slots, dtype=torch.long, device=series_s2.device)
                terms.append(0.25 * F.softplus(series_s2[other_t][:, all_sy, all_sx]).mean())
    return torch.stack(terms).mean() if terms else zero


def _extract_strong_supervision(target: dict, size: tuple[int, int], device: torch.device) -> dict:
    """Convert a 50k strong target dict into unified Route-C supervision tensors/lists."""
    h, w = size
    parents = target.get("parents") or []
    children = target.get("children") or []

    legend_boxes = []
    legend_pids = []
    for p in parents:
        box = p.get("legend_xyxy")
        if box and len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
            legend_boxes.append([float(v) for v in box])
            legend_pids.append(p["id"])

    bar_boxes, bar_meta, bar_pids = [], [], []
    scatter_pts, scatter_pids = [], []
    curve_by_pid: dict[str, list[np.ndarray]] = {}
    curve_fg = np.zeros((h, w), dtype=bool)
    has_curve = False

    for c in children:
        kind = c["kind"]
        pid = c["parent_id"]
        if kind == "bar":
            ends = np.asarray(c["ends_xyxy"], dtype=np.float32).reshape(-1, 2)
            x0, y0 = float(ends[:, 0].min()), float(ends[:, 1].min())
            x1, y1 = float(ends[:, 0].max()), float(ends[:, 1].max())
            if x1 > x0 and y1 > y0:
                bar_boxes.append([x0, y0, x1, y1])
                bar_meta.append(c)
                bar_pids.append(pid)
        elif kind == "scatter":
            cx, cy = c["center_xy"]
            scatter_pts.append([float(cx), float(cy)])
            scatter_pids.append(pid)
        elif kind == "curve":
            has_curve = True
            vm = c.get("visible_mask") or c.get("geometry_mask")
            if vm and vm.get("bits"):
                curve_fg |= mask_array(vm, (h, w))
            paths = c.get("paths_xy") or []
            pts_list = [np.asarray(p, dtype=np.float32) for p in paths if len(p) >= 2]
            if pts_list:
                curve_by_pid.setdefault(pid, []).append(np.concatenate(pts_list, axis=0))
            elif vm and vm.get("bits"):
                ys, xs = np.nonzero(mask_array(vm, (h, w)))
                if len(xs):
                    step = max(1, len(xs) // 128)
                    curve_by_pid.setdefault(pid, []).append(
                        np.stack((xs[::step], ys[::step]), axis=-1).astype(np.float32)
                    )

    line_groups, line_pids = [], []
    for pid, arrs in curve_by_pid.items():
        line_groups.append(np.concatenate(arrs, axis=0))
        line_pids.append(pid)

    tick_anchors = {"x": [], "y": []}
    for rec in target.get("axes") or []:
        if rec.get("kind") == "markers" and rec.get("dimension") in ("x", "y"):
            for a in rec.get("anchors") or []:
                if a.get("visible") is True and a.get("xy"):
                    tick_anchors[rec["dimension"]].append([float(a["xy"][0]), float(a["xy"][1])])

    axis_mask = None
    if target.get("axis_mask") and target["axis_mask"].get("bits"):
        axis_mask = torch.as_tensor(mask_array(target["axis_mask"], (h, w)), device=device, dtype=torch.bool)
    tick_mask = None
    if target.get("tick_mask") and target["tick_mask"].get("bits"):
        tick_mask = torch.as_tensor(mask_array(target["tick_mask"], (h, w)), device=device, dtype=torch.bool)

    return {
        "parents": parents,
        "legend_boxes": legend_boxes,
        "legend_pids": legend_pids,
        "bar_boxes": bar_boxes,
        "bar_meta": bar_meta,
        "bar_pids": bar_pids,
        "scatter_groups": [np.asarray(scatter_pts, dtype=np.float32)] if scatter_pts else [],
        "scatter_pids": scatter_pids,
        "line_groups": line_groups,
        "line_pids": line_pids,
        "curve_fg_mask": torch.as_tensor(curve_fg, device=device, dtype=torch.bool) if has_curve else None,
        "plot_xyxy": target.get("plot_xyxy"),
        "tick_anchors": tick_anchors,
        "axis_mask": axis_mask,
        "tick_mask": tick_mask,
    }


def _strong_parent_and_ownership(
    output: dict,
    strong: dict,
    bar_pairs: list[tuple[int, int]],
    scatter_pairs: list[tuple[int, int]],
    zero: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    parent = output["parent"]
    class_logits = parent["class_logits"]  # [K, 4]
    k = class_logits.shape[0]
    gt_parents = strong["parents"][:k]

    # Match GT parents to slots via Hungarian on negative log-probability of true family.
    log_probs = class_logits.detach().log_softmax(-1)
    pid_to_slot: dict[str, int] = {}
    targets = torch.zeros(k, dtype=torch.long, device=class_logits.device)
    if gt_parents:
        gt_fam = [KINDS.index(p["kind"]) + 1 for p in gt_parents]
        cost = -log_probs[:, gt_fam]  # [K, G_p]
        for slot, g_idx in assignments(cost):
            pid_to_slot[gt_parents[g_idx]["id"]] = slot
            targets[slot] = gt_fam[g_idx]
    parent_loss = F.cross_entropy(class_logits, targets)

    # Strong primitive -> parent slot ownership CE (matched positives + unmatched -> unknown).
    own_terms = []
    for prim_key, pairs, pids in (
        ("bars", bar_pairs, strong["bar_pids"]),
        ("scatters", scatter_pairs, strong["scatter_pids"]),
    ):
        logits = output[prim_key]["membership_logits"]  # [M, K+1]
        if logits.shape[0] == 0:
            continue
        pos_q, pos_t = [], []
        matched_q = set()
        for q, g in pairs:
            slot = pid_to_slot.get(pids[g])
            if slot is not None:
                pos_q.append(q)
                pos_t.append(slot)
                matched_q.add(q)
        if pos_q:
            t_tensor = torch.tensor(pos_t, dtype=torch.long, device=logits.device)
            own_terms.append(F.cross_entropy(logits[pos_q], t_tensor))
            c_loss = _primitive_contrastive_loss(output[prim_key].get("match_embed"), pos_q, pos_t)
            if c_loss is not None:
                own_terms.append(0.35 * c_loss)
        unmatched = [i for i in range(logits.shape[0]) if i not in matched_q]
        if unmatched:
            unk_t = torch.full((len(unmatched),), k, dtype=torch.long, device=logits.device)
            own_terms.append(0.5 * F.cross_entropy(logits[unmatched], unk_t))
    ownership_loss = torch.stack(own_terms).mean() if own_terms else zero
    return parent_loss, ownership_loss, pid_to_slot


def _infer_bar_series_count(bar_boxes: list[list[float]], tick_anchors: dict) -> int | None:
    """Infer exact bar series count on legend-free PMC bar charts when ticks clearly partition bars."""
    x_pts = (tick_anchors or {}).get("x") or []
    if not bar_boxes or len(x_pts) < 2:
        return None
    tx = np.array([p[0] for p in x_pts], dtype=np.float32)
    ty = np.array([p[1] for p in x_pts], dtype=np.float32)
    cat_dim = 0 if float(np.ptp(tx)) >= float(np.ptp(ty)) else 1
    tick_coords = tx if cat_dim == 0 else ty
    counts = np.zeros(len(tick_coords), dtype=np.int32)
    for b in bar_boxes:
        c = 0.5 * (b[0] + b[2]) if cat_dim == 0 else 0.5 * (b[1] + b[3])
        counts[int(np.argmin(np.abs(tick_coords - c)))] += 1
    nonzero = counts[counts > 0]
    if len(nonzero) == 0:
        return None
    if int(nonzero.max()) == 1:
        return 1
    if int(nonzero.min()) == int(nonzero.max()):
        return int(nonzero.max())
    return None


def _assign_bar_groups(bar_boxes: list[list[float]], tick_anchors: dict) -> dict[int, list[int]]:
    """Group real PMC bar indices by spatial series rank within each x-tick bucket (grouped or stacked)."""
    x_pts = (tick_anchors or {}).get("x") or []
    if not bar_boxes or len(x_pts) < 2:
        return {}
    tx = np.array([p[0] for p in x_pts], dtype=np.float32)
    ty = np.array([p[1] for p in x_pts], dtype=np.float32)
    cat_dim = 0 if float(np.ptp(tx)) >= float(np.ptp(ty)) else 1
    val_dim = 1 - cat_dim
    tick_coords = tx if cat_dim == 0 else ty

    by_tick: dict[int, list[tuple[int, list[float]]]] = {}
    for g_idx, b in enumerate(bar_boxes):
        c = 0.5 * (b[0] + b[2]) if cat_dim == 0 else 0.5 * (b[1] + b[3])
        t_idx = int(np.argmin(np.abs(tick_coords - c)))
        by_tick.setdefault(t_idx, []).append((g_idx, b))

    # Detect stacked vs grouped to choose ordering axis within each tick.
    stacked_votes = grouped_votes = 0
    for items in by_tick.values():
        if len(items) < 2:
            continue
        cs = [0.5 * (b[0] + b[2]) if cat_dim == 0 else 0.5 * (b[1] + b[3]) for _, b in items]
        ws = [max(1.0, (b[2] - b[0]) if cat_dim == 0 else (b[3] - b[1])) for _, b in items]
        if (max(cs) - min(cs)) <= 0.5 * float(np.median(ws)):
            stacked_votes += 1
        else:
            grouped_votes += 1
    is_stacked = stacked_votes > grouped_votes

    groups: dict[int, list[int]] = {}
    for items in by_tick.values():
        if is_stacked:
            items.sort(key=lambda it: (-(it[1][1] + it[1][3]) if val_dim == 1 else (it[1][0] + it[1][2])))
        else:
            items.sort(key=lambda it: (it[1][0] + it[1][2]) if cat_dim == 0 else (it[1][1] + it[1][3]))
        for rank_i, (g_idx, _b) in enumerate(items):
            groups.setdefault(rank_i, []).append(g_idx)
    return groups


def _weak_parent_and_ownership(
    output: dict,
    target: dict,
    zero: torch.Tensor,
    *,
    bar_pairs: list[tuple[int, int]] | None = None,
    scat_pairs: list[tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    parent = output["parent"]
    class_logits = parent["class_logits"]
    markers_logits = parent["has_markers_logits"]
    k = class_logits.shape[0]

    family = target.get("family", "curve")
    fam_idx = KINDS.index(family) + 1
    has_markers = bool(target.get("has_markers", False))

    if family == "curve" and target.get("line_groups"):
        n_series = min(k, len(target["line_groups"]))
        count_observed = True
    elif family == "scatter" and target.get("scatter_groups"):
        n_series = min(k, len(target["scatter_groups"]))
        count_observed = True
    elif target.get("legend_boxes"):
        n_series = min(k, len(target["legend_boxes"]))
        count_observed = True
    elif family == "bar" and target.get("bar_boxes"):
        inferred = _infer_bar_series_count(target["bar_boxes"], target.get("tick_anchors") or {})
        if inferred is not None:
            n_series = min(k, inferred)
            count_observed = True
        else:
            n_series = 1
            count_observed = False
    else:
        # Series count is unobserved (e.g., real PMC charts without Task 5/6 groups, including scatter-line).
        # Supervise top-1 slot for true family & markers without falsely forcing other slots to empty.
        n_series = 1
        count_observed = False

    probs = class_logits.detach().softmax(-1)[:, fam_idx]
    order = probs.argsort(descending=True)
    active_slots = order[:n_series]
    marker_target = markers_logits.new_full((n_series,), 1.0 if has_markers else 0.0)
    marker_loss = F.binary_cross_entropy_with_logits(markers_logits[active_slots], marker_target)

    if count_observed:
        targets = torch.zeros(k, dtype=torch.long, device=class_logits.device)
        targets[active_slots] = fam_idx
        parent_loss = F.cross_entropy(class_logits, targets) + 0.5 * marker_loss
    else:
        top_t = torch.full((n_series,), fam_idx, dtype=torch.long, device=class_logits.device)
        wrong_fams = [c for c in (1, 2, 3) if c != fam_idx]
        wrong_margin = class_logits[:, wrong_fams] - class_logits[:, 0:1]
        parent_loss = (
            F.cross_entropy(class_logits[active_slots], top_t)
            + 0.25 * F.softplus(wrong_margin).mean()
            + 0.75 * marker_loss
        )

    own_terms = []
    active_list = active_slots.tolist()
    if n_series > 0:
        for prim_key, fam_name in (("bars", "bar"), ("scatters", "scatter")):
            logits = output[prim_key]["membership_logits"]
            if logits.shape[0] == 0:
                continue
            if prim_key == "bars" and family == "bar" and target.get("bar_boxes") and bar_pairs:
                bar_groups = _assign_bar_groups(target["bar_boxes"], target.get("tick_anchors") or {})
                if bar_groups and len(active_list) >= 1:
                    gt_to_gid = {g_i: gid for gid, g_list in bar_groups.items() for g_i in g_list}
                    group_qs: dict[int, list[int]] = {}
                    matched_q = set()
                    for q, g_b in bar_pairs:
                        if g_b in gt_to_gid:
                            group_qs.setdefault(gt_to_gid[g_b], []).append(q)
                            matched_q.add(q)
                    nonempty_gids = sorted(group_qs.keys())
                    if nonempty_gids:
                        log_p = logits.detach().log_softmax(-1)
                        cost = torch.zeros((len(active_list), len(nonempty_gids)), device=logits.device)
                        for r_i, s_slot in enumerate(active_list):
                            for c_i, gid in enumerate(nonempty_gids):
                                cost[r_i, c_i] = -log_p[group_qs[gid], s_slot].mean()
                        g_pairs = assignments(cost)
                        pos_q, pos_t = [], []
                        for r_i, c_i in g_pairs:
                            s_slot = active_list[r_i]
                            for q in group_qs[nonempty_gids[c_i]]:
                                pos_q.append(q)
                                pos_t.append(s_slot)
                        if pos_q:
                            own_terms.append(
                                F.cross_entropy(logits[pos_q], torch.tensor(pos_t, dtype=torch.long, device=logits.device))
                            )
                            c_loss = _primitive_contrastive_loss(output[prim_key].get("match_embed"), pos_q, pos_t)
                            if c_loss is not None:
                                own_terms.append(0.35 * c_loss)
                        unmatched = [i for i in range(logits.shape[0]) if i not in matched_q]
                        if unmatched:
                            unk_t = torch.full((len(unmatched),), k, dtype=torch.long, device=logits.device)
                            own_terms.append(0.5 * F.cross_entropy(logits[unmatched], unk_t))
                        continue

            if prim_key == "scatters" and family == "scatter" and target.get("scatter_groups") and scat_pairs:
                # Exact per-group Hungarian ownership CE on real PMC scatter charts (prevents slot collapse!).
                groups = target["scatter_groups"]
                pt_to_group = [g_id for g_id, arr in enumerate(groups) for _ in range(len(arr))]
                group_qs: dict[int, list[int]] = {}
                matched_q = set()
                for q, g_pt in scat_pairs:
                    if g_pt < len(pt_to_group):
                        gid = pt_to_group[g_pt]
                        group_qs.setdefault(gid, []).append(q)
                        matched_q.add(q)
                nonempty_gids = sorted(group_qs.keys())
                if nonempty_gids and len(active_list) >= 1:
                    log_p = logits.detach().log_softmax(-1)
                    cost = torch.zeros((len(active_list), len(nonempty_gids)), device=logits.device)
                    for r_i, s_slot in enumerate(active_list):
                        for c_i, gid in enumerate(nonempty_gids):
                            cost[r_i, c_i] = -log_p[group_qs[gid], s_slot].mean()
                    g_pairs = assignments(cost)
                    pos_q, pos_t = [], []
                    for r_i, c_i in g_pairs:
                        s_slot = active_list[r_i]
                        for q in group_qs[nonempty_gids[c_i]]:
                            pos_q.append(q)
                            pos_t.append(s_slot)
                    if pos_q:
                        own_terms.append(
                            F.cross_entropy(logits[pos_q], torch.tensor(pos_t, dtype=torch.long, device=logits.device))
                        )
                        c_loss = _primitive_contrastive_loss(output[prim_key].get("match_embed"), pos_q, pos_t)
                        if c_loss is not None:
                            own_terms.append(0.35 * c_loss)
                    unmatched = [i for i in range(logits.shape[0]) if i not in matched_q]
                    if unmatched:
                        unk_t = torch.full((len(unmatched),), k, dtype=torch.long, device=logits.device)
                        own_terms.append(0.5 * F.cross_entropy(logits[unmatched], unk_t))
                    continue

            top_m = min(16, logits.shape[0])
            top_idx = output[prim_key]["existence"].detach().topk(top_m).indices
            if family == fam_name:
                log_p = logits[top_idx].log_softmax(-1)
                own_terms.append(-log_p[:, active_slots].logsumexp(dim=-1).mean())
            else:
                own_terms.append(-logits[top_idx].log_softmax(-1)[:, -1].mean())
    ownership_loss = torch.stack(own_terms).mean() if own_terms else zero
    return parent_loss, ownership_loss, active_list


def _pmc_bar_meta(bar_boxes: list[list[float]], gt_class: str) -> list[dict] | None:
    """Derive exact orientation and cap midpoints from real PMC Task 1 class + Task 6 bar boxes."""
    if not bar_boxes or gt_class not in ("horizontal bar", "vertical bar"):
        return None
    orient = "horizontal" if gt_class == "horizontal bar" else "vertical"
    meta = []
    for box in bar_boxes:
        x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pts = ([x0, cy], [x1, cy]) if orient == "horizontal" else ([cx, y0], [cx, y1])
        meta.append({
            "orientation": orient,
            "endpoints": [{"status": "pmc_cap", "point_xy": pts[0]}, {"status": "pmc_cap", "point_xy": pts[1]}],
        })
    return meta


def coordinate_loss(
    output: dict,
    plot_xyxy,
    tick_anchors: dict,
    size: tuple[int, int],
    zero: torch.Tensor,
    *,
    axis_mask: torch.Tensor | None = None,
    tick_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    terms = []
    if plot_xyxy is not None:
        plot = {k: v.float() if torch.is_tensor(v) else v for k, v in output["plot"].items()}
        terms.append(plot_loss(plot, plot_xyxy, size))
    if axis_mask is not None:
        terms.append(_balanced_bce_dice(output["axis"]["spine"], axis_mask))
    if tick_mask is not None:
        terms.append(_balanced_bce_dice(output["axis"]["tick_fields"][2], tick_mask))
    if axis_mask is not None and tick_mask is not None:
        terms.append(_balanced_bce_dice(output["axis"]["union"], axis_mask | tick_mask))
        # Explicitly suppress tick_fields[2] on bare spine & corner pixels where no true tick stroke exists.
        spine_only = axis_mask & ~tick_mask
        if spine_only.any():
            sp_vals = output["axis"]["tick_fields"][2][spine_only]
            k_sp = min(sp_vals.numel(), max(256, int(tick_mask.sum().item()) * 2))
            terms.append(0.75 * F.softplus(sp_vals.topk(k_sp).values).mean())
    tick_fields = output["axis"]["tick_fields"]
    h, w = size
    # Map each tick anchor list to its true geometric axis (horizontal=0, vertical=1) so PMC horizontal bar
    # charts (whose 'x-axis' is vertical and 'y-axis' is horizontal) supervise the correct tick field channel.
    geom_pts: dict[int, list[list[float]]] = {0: [], 1: []}
    for dim_idx, dim in enumerate(("x", "y")):
        pts = (tick_anchors or {}).get(dim) or []
        if not pts:
            continue
        if len(pts) >= 2:
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            geom_dim = 0 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 1
        else:
            geom_dim = dim_idx
        geom_pts[geom_dim].extend(pts)
    for geom_dim, pts in geom_pts.items():
        if not pts:
            continue
        xy = tick_fields.new_tensor(pts)
        ix = xy[:, 0].round().long().clamp(0, w - 1)
        iy = xy[:, 1].round().long().clamp(0, h - 1)
        terms.append(F.softplus(-tick_fields[geom_dim, iy, ix]).mean())
        if len(pts) >= 2:
            anchor_mask = torch.zeros((h, w), dtype=torch.bool, device=tick_fields.device)
            anchor_mask[iy, ix] = True
            ignore_zone = F.max_pool2d(anchor_mask[None, None].float(), kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
            neg_zone = ~ignore_zone
            if neg_zone.any():
                bg_vals = tick_fields[geom_dim][neg_zone]
                k_bg = min(bg_vals.numel(), max(128, 8 * len(pts)))
                terms.append(0.08 * F.softplus(bg_vals.topk(k_bg).values).mean())
    return torch.stack(terms).mean() if terms else zero


def route_c_objective(
    output: dict,
    target: dict,
    rgb: torch.Tensor,
    *,
    loss_weights: dict | None = None,
) -> tuple[torch.Tensor, dict]:
    if output.get("architecture") != ROUTE_C_ARCHITECTURE:
        raise ValueError(f"Expected {ROUTE_C_ARCHITECTURE} output, got {output.get('architecture')!r}")
    weights = resolve_route_c_weights(loss_weights)
    zero = output["parent"]["existence"].sum() * 0.0
    size = output["size"]

    if target.get("weak_paper"):
        has_task5 = bool(target.get("has_task5", bool(target.get("legend_boxes"))))
        has_task6 = bool(target.get("has_task6", bool(target.get("bar_boxes") or target.get("scatter_groups") or target.get("line_groups"))))
        family = target.get("family", "curve")
        leg_loss = (
            legend_anchor_loss(output["legend"], target.get("legend_boxes") or [], size, zero)
            if has_task5 else zero
        )
        coord_loss = coordinate_loss(output, target.get("plot_xyxy"), target.get("tick_anchors") or {}, size, zero)
        pmc_bars = target.get("bar_boxes") or []
        bar_loss, bar_pairs = bottom_up_bar_loss(
            output["bars"],
            pmc_bars,
            size,
            zero,
            bar_meta=_pmc_bar_meta(pmc_bars, str(target.get("gt_class", ""))),
            suppress_when_empty=(family != "bar"),
        )
        scat_suppress_boxes = list(target.get("text_boxes") or []) + list(target.get("legend_boxes") or [])
        scat_loss, scat_pairs = bottom_up_scatter_loss(
            output["scatters"],
            target.get("scatter_groups") or [],
            scat_suppress_boxes,
            size,
            zero,
            suppress_when_empty=(family != "scatter" and not target.get("has_markers")),
        )
        parent_loss, own_loss, active_slots = _weak_parent_and_ownership(
            output, target, zero, bar_pairs=bar_pairs, scat_pairs=scat_pairs
        )
        leg_match_loss = (
            legend_match_loss(
                output["legend"],
                target.get("legend_boxes") or [],
                size,
                zero,
                active_slots=active_slots,
            )
            if has_task5 else zero
        )
        curve_loss = bottom_up_curve_loss(
            output["curves"],
            target.get("line_groups") or [],
            size,
            zero,
            candidate_slots=active_slots if family == "curve" else None,
            suppress_when_empty=(family != "curve"),
        )
    else:
        strong = _extract_strong_supervision(target, size, rgb.device)
        leg_loss = legend_anchor_loss(output["legend"], strong["legend_boxes"], size, zero)
        coord_loss = coordinate_loss(
            output, strong["plot_xyxy"], strong["tick_anchors"], size, zero,
            axis_mask=strong["axis_mask"], tick_mask=strong["tick_mask"],
        )
        bar_loss, bar_pairs = bottom_up_bar_loss(
            output["bars"], strong["bar_boxes"], size, zero, bar_meta=strong["bar_meta"]
        )
        scat_loss, scat_pairs = bottom_up_scatter_loss(
            output["scatters"], strong["scatter_groups"], strong["legend_boxes"], size, zero
        )
        parent_loss, own_loss, pid_to_slot = _strong_parent_and_ownership(
            output, strong, bar_pairs, scat_pairs, zero
        )
        leg_slots = [pid_to_slot.get(pid) for pid in strong["legend_pids"]]
        leg_match_loss = legend_match_loss(
            output["legend"], strong["legend_boxes"], size, zero, gt_slots=leg_slots
        )
        group_slots = [pid_to_slot.get(pid) for pid in strong["line_pids"]]
        curve_loss = bottom_up_curve_loss(
            output["curves"], strong["line_groups"], size, zero,
            group_slots=group_slots, dense_fg_mask=strong["curve_fg_mask"],
        )

    pieces = {
        "parent": parent_loss,
        "legend_anchor": leg_loss,
        "legend_match": leg_match_loss,
        "coordinate": coord_loss,
        "curve_geometry": curve_loss,
        "scatter_geometry": scat_loss,
        "bar_geometry": bar_loss,
        "ownership": own_loss,
    }
    total = sum(weights[k] * v for k, v in pieces.items())
    metrics = {k: v.detach() for k, v in pieces.items()}
    metrics["loss"] = total.detach()
    return total, metrics
