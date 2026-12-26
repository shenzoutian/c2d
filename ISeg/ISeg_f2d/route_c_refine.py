"""Unified visual refinement, RGB K-Means++/Hungarian ownership, and gutter tick extraction for ISeg Route-C."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import linear_sum_assignment
import torch


# ---------------------------------------------------------------------------
# Shared deterministic RGB K-Means++ & Hungarian slot-affinity matching
# ---------------------------------------------------------------------------


def kmeans_pp_rgb(
    feats: np.ndarray,
    k: int,
    *,
    max_iter: int = 15,
    init_centroids: np.ndarray | None = None,
    buckets: list[list[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-first K-Means++ in RGB space with optional bucket-wise 1-to-1 assignment."""
    n = len(feats)
    if init_centroids is not None:
        centroids = init_centroids.astype(np.float32).copy()
    else:
        centroids = np.zeros((k, 3), dtype=np.float32)
        centroids[0] = feats[0]
        for ci in range(1, k):
            dmin = np.min(np.linalg.norm(feats[:, None, :] - centroids[None, :ci, :], axis=-1), axis=1)
            centroids[ci] = feats[int(np.argmax(dmin))]

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        if buckets is not None:
            new_labels = np.zeros(n, dtype=np.int32)
            for idxs in buckets:
                dmat = np.linalg.norm(feats[idxs][:, None, :] - centroids[None, :, :], axis=-1)
                if len(idxs) <= k:
                    ri, ci = linear_sum_assignment(dmat)
                    for r_i, c_i in zip(ri, ci):
                        new_labels[idxs[r_i]] = int(c_i)
                else:
                    for r_i, b_i in enumerate(idxs):
                        new_labels[b_i] = int(np.argmin(dmat[r_i]))
        else:
            dists = np.linalg.norm(feats[:, None, :] - centroids[None, :, :], axis=-1)
            new_labels = np.argmin(dists, axis=1).astype(np.int32)

        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if mask.any():
                centroids[ci] = feats[mask].mean(axis=0)
    return centroids, labels


def align_clusters_to_slots(
    labels: np.ndarray,
    k: int,
    slots: list[int],
    mem_probs: np.ndarray,
    *,
    valid_indices: np.ndarray | None = None,
) -> dict[int, int]:
    """Map k color clusters/prototypes 1-to-1 onto admitted parent slots maximizing learned membership affinity."""
    affinity = np.zeros((k, len(slots)), dtype=np.float64)
    for ci in range(k):
        members = valid_indices[labels == ci] if valid_indices is not None else np.flatnonzero(labels == ci)
        if members.size:
            for si, slot in enumerate(slots):
                affinity[ci, si] = float(mem_probs[members, slot].mean())
    ri, ci = linear_sum_assignment(-affinity)
    return {int(r): slots[int(c)] for r, c in zip(ri, ci)}


# ---------------------------------------------------------------------------
# Foreground ink RGB & legend prototype extraction
# ---------------------------------------------------------------------------


def _ink_rgb(pixels: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray | None:
    """Extract true non-background ink RGB, robust to thin strokes inside wide masks."""
    if pixels.size == 0 or len(pixels) < 2:
        return None
    dists = np.linalg.norm(pixels - bg_rgb[None, :], axis=-1)
    max_d = float(dists.max())
    if max_d < 0.05:
        return None
    thr = max(0.08, 0.45 * max_d)
    ink_idx = np.flatnonzero(dists >= thr)
    if len(ink_idx) < 2:
        keep = min(len(pixels), max(2, int(round(len(pixels) * 0.15))))
        ink_idx = np.argsort(dists)[-keep:]
    ink_dists = dists[ink_idx]
    sub_keep = max(2, (len(ink_idx) + 1) // 2)
    top_ink = ink_idx[np.argsort(ink_dists)[-sub_keep:]]
    return np.median(pixels[top_ink], axis=0).astype(np.float32)


def _min_pairwise_rgb_dist(colors: list[np.ndarray]) -> float:
    if len(colors) < 2:
        return 1.0
    best = 999.0
    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            d = float(np.linalg.norm(colors[i] - colors[j]))
            if d < best:
                best = d
    return best


def _max_contrast_rgb_3x3(rgb01: np.ndarray, bg_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace each foreground pixel RGB with its 3x3 max-contrast foreground neighbor."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    h, w = mask.shape
    bg_dist = np.linalg.norm(rgb01 - bg_rgb[None, None, :], axis=-1).astype(np.float32)
    bg_dist = np.where(mask, bg_dist, -1.0)
    best_d = bg_dist[ys, xs].copy()
    best_rgb = rgb01[ys, xs].astype(np.float32).copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny = np.clip(ys + dy, 0, h - 1)
            nx = np.clip(xs + dx, 0, w - 1)
            nd = bg_dist[ny, nx]
            better = nd > best_d
            if better.any():
                best_d[better] = nd[better]
                best_rgb[better] = rgb01[ny[better], nx[better]]
    return best_rgb


def _legend_focus_is_full_canvas(box: list[float], size: tuple[int, int]) -> bool:
    """Match workflower/scr/vlm/focus.py fixed-padding rule so full-canvas symbol crops are filtered identically."""
    h, w = size
    x0 = max(0, min(w - 1, int(np.floor(box[0]))))
    y0 = max(0, min(h - 1, int(np.floor(box[1]))))
    x1 = max(x0 + 1, min(w, int(np.ceil(box[2]))))
    y1 = max(y0 + 1, min(h, int(np.ceil(box[3]))))
    px = max(220, 8 * (x1 - x0))
    py = max(16, 2 * (y1 - y0))
    return max(0, x0 - px) == 0 and max(0, y0 - py) == 0 and min(w, x1 + px) == w and min(h, y1 + py) == h


def _extract_valid_legend_entries(
    legend_boxes: list[dict],
    rgb01: np.ndarray | None,
    bg_rgb: np.ndarray | None,
    size: tuple[int, int],
) -> list[dict]:
    if rgb01 is None or bg_rgb is None or not legend_boxes:
        return []
    h, w = size
    valid: list[dict] = []
    for leg in legend_boxes:
        bx = leg["box_xyxy"]
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        if bw < 3.0 or bh < 2.0 or bw > 0.35 * w or bh > 0.25 * h:
            continue
        if _legend_focus_is_full_canvas(bx, size):
            continue
        x0 = max(0, int(np.floor(bx[0])))
        y0 = max(0, int(np.floor(bx[1])))
        x1 = min(w, max(x0 + 1, int(np.ceil(bx[2]))))
        y1 = min(h, max(y0 + 1, int(np.ceil(bx[3]))))
        patch_2d = rgb01[y0:y1, x0:x1]
        col = _ink_rgb(patch_2d.reshape(-1, 3), bg_rgb)
        if col is None:
            continue
        dists_2d = np.linalg.norm(patch_2d - bg_rgb[None, None, :], axis=-1)
        thr = max(0.10, 0.35 * float(dists_2d.max()))
        col_density = float((dists_2d > thr).any(axis=0).mean()) if dists_2d.shape[1] else 0.0
        valid.append(dict(leg=leg, rgb=col, col_density=col_density))
    return valid


# ---------------------------------------------------------------------------
# Bar cap snapping, filtering, and RGB prototype / K-Means++ ownership
# ---------------------------------------------------------------------------


def _snap_bar_edge_1d(
    rgb01: np.ndarray,
    cap_px: float,
    cross_slice: slice,
    *,
    is_lo: bool,
    limit_px: float,
    val_dim: int,
    window_px: int,
    bound_lo: int | None = None,
    bound_hi: int | None = None,
    interior: np.ndarray | None = None,
    bg_ref: np.ndarray | None = None,
) -> float:
    bound = rgb01.shape[1 - val_dim]
    min_lim = 0 if bound_lo is None else max(0, bound_lo)
    max_lim = (bound - 1) if bound_hi is None else min(bound - 1, bound_hi)
    scan_lo = max(min_lim, int(round(cap_px)) - window_px)
    scan_hi = min(max_lim, int(round(cap_px)) + window_px)
    if scan_hi - scan_lo < 2:
        return cap_px
    if val_dim == 1:
        slab = rgb01[scan_lo : scan_hi + 1, cross_slice]
        profile = np.median(slab, axis=1)
    else:
        slab = rgb01[cross_slice, scan_lo : scan_hi + 1].transpose(1, 0, 2)
        profile = np.median(slab, axis=1)
    grads = np.linalg.norm(profile[1:] - profile[:-1], axis=-1)
    if interior is not None and bg_ref is not None and float(np.linalg.norm(interior - bg_ref)) >= 0.08:
        in_tol = max(0.25, 0.65 * float(np.linalg.norm(interior - bg_ref)))
        fill_frac = (np.linalg.norm(slab - interior[None, None, :], axis=-1) <= in_tol).mean(axis=1)
        in_side_frac = fill_frac[1:] if is_lo else fill_frac[:-1]
        in_side = profile[1:] if is_lo else profile[:-1]
        valid = (np.linalg.norm(in_side - interior[None, :], axis=-1) <= in_tol) & (in_side_frac >= 0.50)

        anchor_rel = int(np.clip(int(round(cap_px)) - scan_lo, 0, len(fill_frac) - 1))
        if is_lo:
            seed_i = anchor_rel
            while seed_i < len(fill_frac) - 1 and fill_frac[seed_i] < 0.45:
                seed_i += 1
            gap_run = 0
            min_reach = 0
            for pos in range(seed_i, -1, -1):
                if fill_frac[pos] < 0.40:
                    gap_run += 1
                    if gap_run >= 2:
                        min_reach = pos + 1
                        break
                else:
                    gap_run = 0
            valid[:min_reach] = False
        else:
            seed_i = anchor_rel
            while seed_i > 0 and fill_frac[seed_i] < 0.45:
                seed_i -= 1
            gap_run = 0
            max_reach = len(valid)
            for pos in range(seed_i, len(fill_frac)):
                if fill_frac[pos] < 0.40:
                    gap_run += 1
                    if gap_run >= 2:
                        max_reach = max(0, pos - 1)
                        break
                else:
                    gap_run = 0
            valid[max_reach:] = False

        if valid.any():
            grads = np.where(valid, grads, -1.0)
        else:
            return cap_px
    best_i = int(np.argmax(grads))
    if float(grads[best_i]) < 0.06:
        return cap_px
    snapped = float(scan_lo + best_i + 0.5)
    if is_lo and snapped < limit_px - 1.0:
        return snapped
    if (not is_lo) and snapped > limit_px + 1.0:
        return snapped
    return cap_px


def _refine_bar_box_rgb(
    box: list[float],
    rgb01: np.ndarray,
    orientation: str,
    plot_xyxy: list[float] | None,
    *,
    window_px: int | None = None,
    snap_both_ends: bool = True,
) -> list[float]:
    """Unsupervised RGB contrast edge snapping for predicted bar caps."""
    h, w = rgb01.shape[:2]
    if window_px is None:
        window_px = max(8, min(24, int(round(0.025 * max(h, w)))))
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = x1 - x0, y1 - y0
    if bw < 2.0 or bh < 2.0:
        return box

    val_dim = 1 if orientation == "vertical" else 0
    cross_dim = 1 - val_dim
    shape_wh = (w, h)
    lo_px, hi_px = (x0, x1) if val_dim == 0 else (y0, y1)
    c_lo_f, c_hi_f = (y0, y1) if val_dim == 0 else (x0, x1)
    c_span = c_hi_f - c_lo_f
    v_span = hi_px - lo_px

    p_lo, p_hi = (
        (float(plot_xyxy[val_dim]), float(plot_xyxy[val_dim + 2]))
        if plot_xyxy
        else (0.0, float(shape_wh[val_dim]))
    )
    bound_lo = int(np.floor(min(p_lo, p_hi))) - 3 if plot_xyxy else 0
    bound_hi = int(np.ceil(max(p_lo, p_hi))) + 3 if plot_xyxy else (shape_wh[val_dim] - 1)
    base_px = max(p_lo, p_hi) if val_dim == 1 else min(p_lo, p_hi)
    free_is_lo = abs(lo_px - base_px) >= abs(hi_px - base_px)

    c0 = max(0, int(round(c_lo_f + 0.15 * c_span)))
    c1 = min(shape_wh[cross_dim], max(c0 + 1, int(round(c_hi_f - 0.15 * c_span))))
    v0 = max(0, int(round(lo_px + 0.25 * v_span)))
    v1 = min(shape_wh[val_dim], max(v0 + 1, int(round(hi_px - 0.25 * v_span))))
    if c1 <= c0 or v1 <= v0:
        return box

    cross_slice = slice(c0, c1)
    cap_px = lo_px if free_is_lo else hi_px
    scan_lo = max(max(0, bound_lo), int(round(cap_px)) - window_px)
    scan_hi = min(min(shape_wh[val_dim] - 1, bound_hi), int(round(cap_px)) + window_px)
    if scan_hi - scan_lo < 2:
        return box

    if val_dim == 1:
        profile = np.median(rgb01[scan_lo : scan_hi + 1, cross_slice], axis=1)
        interior = np.median(rgb01[v0:v1, cross_slice].reshape(-1, 3), axis=0)
    else:
        profile = np.median(rgb01[cross_slice, scan_lo : scan_hi + 1], axis=0)
        interior = np.median(rgb01[cross_slice, v0:v1].reshape(-1, 3), axis=0)

    bg_ref = profile[0] if free_is_lo else profile[-1]
    grads = np.linalg.norm(profile[1:] - profile[:-1], axis=-1)
    if float(np.linalg.norm(interior - bg_ref)) < 0.06 and float(grads.max()) < 0.18:
        return box

    snap_kw = dict(val_dim=val_dim, window_px=window_px, bound_lo=bound_lo, bound_hi=bound_hi,
                   interior=interior, bg_ref=bg_ref)
    if free_is_lo:
        lo_px = _snap_bar_edge_1d(rgb01, lo_px, cross_slice, is_lo=True, limit_px=hi_px, **snap_kw)
        if snap_both_ends:
            hi_px = _snap_bar_edge_1d(rgb01, hi_px, cross_slice, is_lo=False, limit_px=lo_px, **snap_kw)
    else:
        hi_px = _snap_bar_edge_1d(rgb01, hi_px, cross_slice, is_lo=False, limit_px=lo_px, **snap_kw)
        if snap_both_ends:
            lo_px = _snap_bar_edge_1d(rgb01, lo_px, cross_slice, is_lo=True, limit_px=hi_px, **snap_kw)

    if val_dim == 0:
        return [float(np.clip(lo_px, 0.0, w)), y0, float(np.clip(hi_px, 0.0, w)), y1]
    return [x0, float(np.clip(lo_px, 0.0, h)), x1, float(np.clip(hi_px, 0.0, h))]


def _filter_and_dedup_bar_indices(
    boxes: list[list[float]],
    orientations: list[str],
    plot_xyxy: list[float] | None,
) -> list[int]:
    """Filter bars completely outside plot_xyxy and suppress split-bar duplicates."""
    indices = list(range(len(boxes)))
    if not indices:
        return []
    if plot_xyxy is not None:
        px0, py0, px1, py1 = [float(v) for v in plot_xyxy]
        in_plot = [
            i for i in indices
            if not (boxes[i][2] < px0 - 6.0 or boxes[i][0] > px1 + 6.0 or boxes[i][3] < py0 - 6.0 or boxes[i][1] > py1 + 6.0)
        ]
        if in_plot:
            indices = in_plot

    suppressed = set()
    for pos_i, i in enumerate(indices):
        if i in suppressed:
            continue
        bi, oi = boxes[i], orientations[i]
        cat_dim = 0 if oi == "vertical" else 1
        val_dim = 1 - cat_dim
        ci0, ci1 = (bi[0], bi[2]) if cat_dim == 0 else (bi[1], bi[3])
        vi0, vi1 = (bi[1], bi[3]) if val_dim == 1 else (bi[0], bi[2])
        for j in indices[pos_i + 1 :]:
            if j in suppressed or orientations[j] != oi:
                continue
            bj = boxes[j]
            cj0, cj1 = (bj[0], bj[2]) if cat_dim == 0 else (bj[1], bj[3])
            vj0, vj1 = (bj[1], bj[3]) if val_dim == 1 else (bj[0], bj[2])
            cat_inter = max(0.0, min(ci1, cj1) - max(ci0, cj0)) / max(1e-6, min(ci1 - ci0, cj1 - cj0))
            val_inter = max(0.0, min(vi1, vj1) - max(vi0, vj0)) / max(1e-6, min(vi1 - vi0, vj1 - vj0))
            if cat_inter >= 0.70 and val_inter >= 0.55:
                suppressed.add(j)
    return [i for i in indices if i not in suppressed]


def _bar_interior_rgbs(boxes: list[list[float]], rgb01: np.ndarray) -> np.ndarray:
    h, w = rgb01.shape[:2]
    feats = np.zeros((len(boxes), 3), dtype=np.float32)
    for i, bx in enumerate(boxes):
        x0, y0, x1, y1 = [float(v) for v in bx]
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        ix0 = max(0, int(round(x0 + 0.25 * bw)))
        ix1 = min(w, max(ix0 + 1, int(round(x1 - 0.25 * bw))))
        iy0 = max(0, int(round(y0 + 0.25 * bh)))
        iy1 = min(h, max(iy0 + 1, int(round(y1 - 0.25 * bh))))
        patch = rgb01[iy0:iy1, ix0:ix1].reshape(-1, 3)
        if len(patch):
            feats[i] = np.median(patch, axis=0)
    return feats


def _bar_category_buckets(boxes: list[list[float]], orientations: list[str]) -> list[list[int]]:
    dominant_ori = "horizontal" if sum(o == "horizontal" for o in orientations) > len(orientations) / 2 else "vertical"
    cat_dim = 0 if dominant_ori == "vertical" else 1
    centers = [0.5 * (b[0] + b[2]) if cat_dim == 0 else 0.5 * (b[1] + b[3]) for b in boxes]
    spans = [(b[0], b[2]) if cat_dim == 0 else (b[1], b[3]) for b in boxes]
    widths = [max(2.0, s[1] - s[0]) for s in spans]
    edge_gap_thr = max(6.0, 0.50 * float(np.median(widths)))
    order = sorted(range(len(boxes)), key=lambda idx: centers[idx])
    buckets: list[list[int]] = [[order[0]]]
    bucket_hi = spans[order[0]][1]
    for idx in order[1:]:
        curr_lo, curr_hi = spans[idx]
        if (curr_lo - bucket_hi) <= edge_gap_thr:
            buckets[-1].append(idx)
            bucket_hi = max(bucket_hi, curr_hi)
        else:
            buckets.append([idx])
            bucket_hi = curr_hi
    return buckets


def _cluster_bar_rgb_buckets(
    boxes: list[list[float]],
    orientations: list[str],
    rgb01: np.ndarray,
    bar_slots: list[int],
    mem_probs: np.ndarray,
) -> list[int] | None:
    """Rescue collapsed multi-series bar ownership via bucket-gated RGB K-Means++."""
    if len(bar_slots) < 2 or len(boxes) < len(bar_slots):
        return None
    buckets = _bar_category_buckets(boxes, orientations)
    b_sizes = [len(b) for b in buckets]
    multi_buckets = sum(1 for sz in b_sizes if sz >= 2)
    if multi_buckets < 2 and not (len(buckets) == 1 and b_sizes[0] >= 2):
        return None
    k = min(len(bar_slots), max(b_sizes))
    if k < 2 or len(boxes) < k:
        return None

    feats = _bar_interior_rgbs(boxes, rgb01)
    full_buckets = [b for b in buckets if len(b) == k]
    init_centroids = None
    if full_buckets:
        fb = full_buckets[0]
        if float(np.linalg.norm(feats[fb] - feats[fb].mean(axis=0), axis=-1).max()) < 0.06:
            return None
        init_centroids = feats[fb]
    elif float(np.linalg.norm(feats - feats.mean(axis=0), axis=-1).max()) < 0.08:
        return None

    _centroids, labels = kmeans_pp_rgb(feats, k, max_iter=15, init_centroids=init_centroids, buckets=buckets)
    if len(set(labels.tolist())) < 2:
        return None
    cluster_to_slot = align_clusters_to_slots(labels, k, bar_slots, mem_probs)
    return [cluster_to_slot[int(lbl)] for lbl in labels.tolist()]


def _assign_bars_with_prototypes(
    boxes: list[list[float]],
    orientations: list[str],
    rgb01: np.ndarray,
    bar_slots: list[int],
    mem_probs: np.ndarray,
    prototypes: list[np.ndarray],
) -> list[int] | None:
    """Assign multi-series bars to distinct RGB prototypes (bucket-constrained) aligned to bar_slots."""
    k = len(prototypes)
    if k < 2 or k != len(bar_slots) or len(boxes) < k:
        return None
    feats = _bar_interior_rgbs(boxes, rgb01)
    proto_arr = np.stack(prototypes, axis=0)
    buckets = _bar_category_buckets(boxes, orientations)

    labels = np.zeros(len(boxes), dtype=np.int32)
    for idxs in buckets:
        dmat = np.linalg.norm(feats[idxs][:, None, :] - proto_arr[None, :, :], axis=-1)
        if 2 <= len(idxs) <= k:
            ri, ci = linear_sum_assignment(dmat)
            for r_i, c_i in zip(ri, ci):
                labels[idxs[r_i]] = int(c_i)
        else:
            for r_i, b_i in enumerate(idxs):
                labels[b_i] = int(np.argmin(dmat[r_i]))

    if len(set(labels.tolist())) < 2:
        return None
    proto_to_slot = align_clusters_to_slots(labels, k, bar_slots, mem_probs)
    return [proto_to_slot[int(lbl)] for lbl in labels.tolist()]


# ---------------------------------------------------------------------------
# Scatter & Curve RGB prototype / K-Means++ ownership
# ---------------------------------------------------------------------------


def _cluster_scatter_rgb(centers: np.ndarray, rgb01: np.ndarray, scat_slots: list[int], mem_probs: np.ndarray) -> list[int]:
    """Deterministic RGB marker-color K-Means++ fallback when learned scatter membership collapses."""
    n = len(centers)
    k = len(scat_slots)
    if k <= 1 or n < k:
        return [scat_slots[0]] * n
    h, w = rgb01.shape[:2]
    feats = np.zeros((n, 3), dtype=np.float32)
    for i, (cx, cy) in enumerate(centers):
        ix, iy = int(round(float(cx))), int(round(float(cy)))
        x0, x1 = max(0, ix - 2), min(w, ix + 3)
        y0, y1 = max(0, iy - 2), min(h, iy + 3)
        patch = rgb01[y0:y1, x0:x1].reshape(-1, 3)
        if len(patch):
            dist_white = np.linalg.norm(1.0 - patch, axis=-1)
            top = np.argsort(dist_white)[max(0, len(patch) // 2) :]
            feats[i] = patch[top].mean(axis=0)
    if float(np.linalg.norm(feats - feats.mean(axis=0), axis=-1).max()) < 0.12:
        return [scat_slots[0]] * n
    _centroids, labels = kmeans_pp_rgb(feats, k, max_iter=15)
    cluster_to_slot = align_clusters_to_slots(labels, k, scat_slots, mem_probs)
    return [cluster_to_slot[int(lbl)] for lbl in labels.tolist()]


def _assign_scatters_with_prototypes(
    centers: np.ndarray,
    rgb01: np.ndarray,
    bg_rgb: np.ndarray,
    scat_slots: list[int],
    mem_probs: np.ndarray,
    learned_slots: list[int],
    prototypes: list[np.ndarray],
) -> list[int]:
    """Refine multi-series scatter ownership against distinct legend RGB prototypes."""
    n = len(centers)
    k = len(prototypes)
    if k < 2 or k != len(scat_slots) or n < k:
        return learned_slots
    h, w = rgb01.shape[:2]
    feats = np.full((n, 3), np.nan, dtype=np.float32)
    for i, (cx, cy) in enumerate(centers):
        ix, iy = int(round(float(cx))), int(round(float(cy)))
        x0, x1 = max(0, ix - 2), min(w, ix + 3)
        y0, y1 = max(0, iy - 2), min(h, iy + 3)
        col = _ink_rgb(rgb01[y0:y1, x0:x1].reshape(-1, 3), bg_rgb)
        if col is not None:
            feats[i] = col
    valid_mask = np.isfinite(feats).all(axis=1)
    if int(valid_mask.sum()) < k:
        return learned_slots
    proto_arr = np.stack(prototypes, axis=0)
    dmat = np.linalg.norm(feats[valid_mask][:, None, :] - proto_arr[None, :, :], axis=-1)
    nearest = np.argmin(dmat, axis=1)
    valid_indices = np.flatnonzero(valid_mask)
    proto_to_slot = align_clusters_to_slots(nearest, k, scat_slots, mem_probs, valid_indices=valid_indices)

    out = list(learned_slots)
    for row_i, pt_idx in enumerate(valid_indices.tolist()):
        order = np.argsort(dmat[row_i])
        d1, d2 = float(dmat[row_i, order[0]]), float(dmat[row_i, order[1]])
        if d1 <= 0.32 and (d2 - d1) >= 0.04:
            out[pt_idx] = proto_to_slot[int(order[0])]
    return out


def _select_family_legend_prototypes(
    family_slots: list[int],
    parents: list[dict],
    valid_legends: list[dict],
    output_legend: dict,
    min_dist: float,
) -> list[np.ndarray] | None:
    """Select distinct legend RGB prototypes for one chart family, supporting both single-family and combo charts."""
    m = len(family_slots)
    if m < 2 or len(valid_legends) < m:
        return None
    if len(family_slots) == len(parents) and len(valid_legends) == m:
        rgbs = [e["rgb"] for e in valid_legends]
        return rgbs if _min_pairwise_rgb_dist(rgbs) >= min_dist else None

    # Multi-family combo chart: use neural LegendPrototypeMatcher probabilities to pick the m legends belonging to family_slots.
    proto_logits = output_legend.get("prototype_logits")
    if proto_logits is None:
        return None
    probs = proto_logits.detach().float().softmax(-1).cpu().numpy()
    scored: list[tuple[int, int]] = []
    for l_i, entry in enumerate(valid_legends):
        raw_i = entry["leg"].get("raw_index")
        if isinstance(raw_i, int) and 0 <= raw_i < probs.shape[0]:
            scored.append((l_i, raw_i))
    if len(scored) < m:
        return None
    cost = np.zeros((m, len(scored)), dtype=np.float64)
    for r, slot in enumerate(family_slots):
        if 0 <= slot < probs.shape[1] - 1:
            for c, (_l_i, raw_i) in enumerate(scored):
                cost[r, c] = -float(probs[raw_i, slot])
    ri, ci = linear_sum_assignment(cost)
    if len(ci) != m or any(-cost[r, c] < 0.25 for r, c in zip(ri, ci)):
        return None
    chosen_rgbs = [valid_legends[scored[int(c)][0]]["rgb"] for c in ci]
    return chosen_rgbs if _min_pairwise_rgb_dist(chosen_rgbs) >= min_dist else None


def _demix_multi_series_curves_rgb(
    fg_np: np.ndarray,
    sel_prob_np: np.ndarray,
    best_slot_np: np.ndarray,
    curve_slots: list[int],
    parents: list[dict],
    valid_legends: list[dict],
    output_legend: dict,
    rgb01: np.ndarray | None,
    bg_rgb: np.ndarray | None,
) -> np.ndarray:
    """Demix multi-series curve pixels using legend RGB prototypes or K-Means++ fallback."""
    ys_fg, xs_fg = np.nonzero(fg_np)
    m_c = len(curve_slots)
    if rgb01 is None or bg_rgb is None or len(ys_fg) < m_c * 4:
        return best_slot_np

    use_protos = _select_family_legend_prototypes(curve_slots, parents, valid_legends, output_legend, min_dist=0.14)
    pix_rgb = None
    if use_protos is not None:
        pix_rgb = _max_contrast_rgb_3x3(rgb01, bg_rgb, fg_np)
    else:
        slot_counts = [int(np.count_nonzero(best_slot_np[ys_fg, xs_fg] == p)) for p in range(m_c)]
        if min(slot_counts) < max(10, int(0.03 * len(ys_fg))):
            pix_rgb = _max_contrast_rgb_3x3(rgb01, bg_rgb, fg_np)
            step = max(1, len(pix_rgb) // 4096)
            cents, _lbls = kmeans_pp_rgb(pix_rgb[::step], m_c, max_iter=15)
            cand_protos = [cents[ci] for ci in range(m_c)]
            if _min_pairwise_rgb_dist(cand_protos) >= 0.18:
                use_protos = cand_protos

    if use_protos is None or pix_rgb is None:
        return best_slot_np

    proto_arr = np.stack(use_protos, axis=0)
    d_raw = np.linalg.norm(pix_rgb[:, None, :] - proto_arr[None, :, :], axis=-1)
    nearest_proto = np.argmin(d_raw, axis=1)
    sel_pix = sel_prob_np[:, ys_fg, xs_fg].T
    pos_map = align_clusters_to_slots(nearest_proto, m_c, list(range(m_c)), sel_pix)
    aligned = np.zeros_like(proto_arr)
    for proto_i, slot_pos in pos_map.items():
        aligned[slot_pos] = proto_arr[proto_i]
    d_slot = np.linalg.norm(pix_rgb[:, None, :] - aligned[None, :, :], axis=-1)
    combined = -(d_slot * d_slot) / (2.0 * 0.10 * 0.10) + 0.35 * np.log(np.clip(sel_pix, 1e-4, 1.0))
    out = best_slot_np.copy()
    out[ys_fg, xs_fg] = np.argmax(combined, axis=1)
    return out


# ---------------------------------------------------------------------------
# WP1 gutter-isolated ink-band + 1D subpixel tick-stroke peak extraction
# ---------------------------------------------------------------------------


def _find_1d_subpixel_peaks(profile: np.ndarray, offset: int, *, min_prob: float = 0.25, min_dist: int = 6) -> list[float]:
    n = len(profile)
    if n < 3:
        return []
    smooth = np.convolve(profile.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    cands = []
    for i in range(1, n - 1):
        if smooth[i] >= min_prob and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            if smooth[i] > smooth[i - 1] or smooth[i] > smooth[i + 1]:
                cands.append((float(smooth[i]), i))
    cands.sort(key=lambda t: t[0], reverse=True)
    kept_idx: list[int] = []
    for _val, idx in cands:
        if all(abs(idx - k) >= min_dist for k in kept_idx):
            kept_idx.append(idx)
    kept_idx.sort()
    peaks = []
    for idx in kept_idx:
        lo, hi = max(0, idx - 2), min(n, idx + 3)
        w = smooth[lo:hi]
        pos = np.arange(lo, hi, dtype=np.float64) + float(offset)
        w_sum = float(w.sum())
        peaks.append(float(np.sum(pos * w) / w_sum) if w_sum > 1e-9 else float(idx + offset))
    return peaks


def _extract_1d_tick_peaks_by_side(
    tick_prob: np.ndarray,
    plot_xyxy: list[float],
    size: tuple[int, int],
    *,
    band_half: int = 10,
    min_prob: float = 0.25,
) -> dict[str, list[float]]:
    h, w = size
    px0, py0, px1, py1 = [float(v) for v in plot_xyxy]
    x_lo, x_hi = max(0, int(round(px0)) - 1), min(w, int(round(px1)) + 2)
    y_lo, y_hi = max(0, int(round(py0)) - 1), min(h, int(round(py1)) + 2)

    def _x_at(y_edge: float) -> list[float]:
        by0, by1 = max(0, int(round(y_edge)) - band_half), min(h, int(round(y_edge)) + band_half + 1)
        if by1 <= by0 or x_hi - x_lo < 3:
            return []
        slab = tick_prob[by0:by1, x_lo:x_hi]
        k = min(3, slab.shape[0])
        prof = np.partition(slab, -k, axis=0)[-k]
        return _find_1d_subpixel_peaks(prof, x_lo, min_prob=min_prob)

    def _y_at(x_edge: float) -> list[float]:
        bx0, bx1 = max(0, int(round(x_edge)) - band_half), min(w, int(round(x_edge)) + band_half + 1)
        if bx1 <= bx0 or y_hi - y_lo < 3:
            return []
        slab = tick_prob[y_lo:y_hi, bx0:bx1]
        k = min(3, slab.shape[1])
        prof = np.partition(slab, -k, axis=1)[:, -k]
        return _find_1d_subpixel_peaks(prof, y_lo, min_prob=min_prob)

    return {"bottom": _x_at(py1), "top": _x_at(py0), "left": _y_at(px0), "right": _y_at(px1)}


def _extract_gutter_ink_peaks_by_side(
    rgb01: np.ndarray,
    plot_xyxy: list[float],
    size: tuple[int, int],
) -> dict[str, list[float]]:
    """WP1 gutter-isolated ink-band centroids strictly outside all 4 plot edges (resolution-adaptive)."""
    h, w = size
    px0, py0, px1, py1 = [float(v) for v in plot_xyxy]
    arr = rgb01 * 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    bg = float(np.median(gray))
    ink = (gray < max(120.0, bg - 35.0)).astype(np.uint8) if bg > 150.0 else (gray > min(180.0, bg + 35.0)).astype(np.uint8)

    v_reach = max(48, min(110, int(round(0.14 * w))))
    h_reach = max(44, min(96, int(round(0.13 * h))))

    def _scan_vertical_gutter(rx0: int, rx1: int, *, reverse_cols: bool) -> list[float]:
        ry0, ry1 = max(0, int(round(py0)) - 12), min(h, int(round(py1)) + 12)
        if rx1 - rx0 < 4 or ry1 - ry0 < 6:
            return []
        patch = ink[ry0:ry1, rx0:rx1]
        cy0 = max(0, int(round(py0)) - 4) - ry0
        cy1 = min(h, int(round(py1)) + 4) - ry0
        core = patch[cy0:cy1, :] if (cy1 - cy0) >= 6 else patch
        col_ink = core.mean(axis=0)
        non_spine = np.where(col_ink <= 0.65, col_ink, 0.0)
        max_col = float(non_spine.max()) if non_spine.size else 0.0
        col_thr = max(0.025, 0.10 * max_col) if max_col >= 0.025 else 0.015
        col_iter = range(len(col_ink) - 1, -1, -1) if reverse_cols else range(len(col_ink))

        bands: list[tuple[int, int]] = []
        in_band = False
        band_l, band_r = 0, rx1 - rx0
        blank_run = 0
        for c in col_iter:
            if non_spine[c] > col_thr:
                if not in_band:
                    in_band = True
                    band_l = band_r = c
                blank_run = 0
                band_l = min(band_l, c)
                band_r = max(band_r, c + 1)
            elif in_band:
                blank_run += 1
                if blank_run >= 4:
                    if (band_r - band_l) >= 3:
                        bands.append((band_l, band_r))
                    in_band = False
                    blank_run = 0
        if in_band and (band_r - band_l) >= 3:
            bands.append((band_l, band_r))

        max_glyph_h = max(32, int(round(0.06 * h)))
        best_fallback: list[float] = []
        for bl, br in bands:
            prof_y = patch[:, bl:br].mean(axis=1)
            hot = prof_y > max(0.04, 0.12 * float(prof_y.max()))
            diffs = np.diff(np.concatenate(([0], hot.view(np.int8), [0])))
            out: list[float] = []
            for s, e in zip(np.flatnonzero(diffs == 1), np.flatnonzero(diffs == -1)):
                if 2 <= (e - s) <= max_glyph_h:
                    w_seg = prof_y[s:e]
                    w_sum = float(w_seg.sum())
                    if w_sum > 1e-6:
                        out.append(float(ry0 + np.sum(np.arange(s, e) * w_seg) / w_sum))
            if len(out) >= 2:
                return out
            if len(out) > len(best_fallback):
                best_fallback = out
        return best_fallback

    def _scan_horizontal_gutter(starts: tuple[int, ...], *, scan_down: bool) -> list[float]:
        bx0, bx1 = max(0, int(round(px0)) - 28), min(w, int(round(px1)) + 28)
        if bx1 - bx0 < 6:
            return []
        # Measure horizontal row ink strictly across the plot width (excluding left/right
        # Y-axis tick labels that often hang slightly below py1 or above py0).
        cx0 = max(0, int(round(px0)) - 4) - bx0
        cx1 = min(w, int(round(px1)) + 4) - bx0
        max_glyph_w = max(120, int(round(0.20 * w)))
        best_fallback: list[float] = []
        for edge_start in starts:
            if scan_down:
                by0 = min(h - 1, edge_start)
                by1 = min(h, by0 + h_reach)
            else:
                by1 = max(1, edge_start)
                by0 = max(0, by1 - h_reach)
            if by1 - by0 < 4:
                continue
            patch = ink[by0:by1, bx0:bx1]
            core = patch[:, cx0:cx1] if (cx1 - cx0) >= 6 else patch
            row_ink = core.mean(axis=1)
            # Exclude residual frame-spine rows (continuous horizontal border lines) from text banding.
            non_spine = np.where(row_ink <= 0.65, row_ink, 0.0)
            max_row = float(non_spine.max()) if non_spine.size else 0.0
            row_thr = max(0.012, 0.06 * max_row) if max_row >= 0.012 else 0.012
            row_iter = range(len(row_ink)) if scan_down else range(len(row_ink) - 1, -1, -1)

            bands: list[tuple[int, int]] = []
            in_band = False
            band_t, band_b = 0, by1 - by0
            blank_run = 0
            for r_i in row_iter:
                if non_spine[r_i] > row_thr:
                    if not in_band:
                        in_band = True
                        band_t = band_b = r_i
                    blank_run = 0
                    band_t = min(band_t, r_i)
                    band_b = max(band_b, r_i + 1)
                elif in_band:
                    blank_run += 1
                    if blank_run >= 4:
                        if (band_b - band_t) >= 4:
                            bands.append((band_t, band_b))
                        in_band = False
                        blank_run = 0
            if in_band and (band_b - band_t) >= 4:
                bands.append((band_t, band_b))

            for bt, bb in bands:
                sub = patch[bt:bb, :]
                sub_d = maximum_filter1d(sub, size=5, axis=1)
                prof_x = sub.mean(axis=0)
                hot = sub_d.max(axis=0) > 0
                diffs = np.diff(np.concatenate(([0], hot.view(np.int8), [0])))
                cands: list[float] = []
                for s, e in zip(np.flatnonzero(diffs == 1), np.flatnonzero(diffs == -1)):
                    if 2 <= (e - s) <= max_glyph_w:
                        w_seg = prof_x[s:e]
                        w_sum = float(w_seg.sum())
                        if w_sum > 1e-6:
                            cx = float(bx0 + np.sum(np.arange(s, e) * w_seg) / w_sum)
                            if (px0 - 18.0) <= cx <= (px1 + 18.0):
                                cands.append(cx)
                if len(cands) >= 2:
                    return cands
                if len(cands) > len(best_fallback):
                    best_fallback = cands
        return best_fallback

    lx1 = max(2, int(round(px0)) - 7)
    lx0 = max(0, lx1 - v_reach)
    rx0 = min(w - 2, int(round(px1)) + 7)
    rx1 = min(w, rx0 + v_reach)
    return {
        "left": _scan_vertical_gutter(lx0, lx1, reverse_cols=True),
        "right": _scan_vertical_gutter(rx0, rx1, reverse_cols=False),
        "bottom": _scan_horizontal_gutter((int(round(py1)) + 6, int(round(py1)) + 2), scan_down=True),
        "top": _scan_horizontal_gutter((int(round(py0)) - 6, int(round(py0)) - 2), scan_down=False),
    }


def _refine_normal_from_spine(
    spine_xy: np.ndarray,
    side: str,
    edge: float,
    along_lo: float,
    along_hi: float,
    size: tuple[int, int],
) -> float:
    """Snap plot edge normal onto Route-C's crisp axis spine when supported within +/-12 px."""
    h, w = size
    vertical = side in ("left", "right")
    plane = spine_xy[1] if vertical else spine_xy[0]
    if vertical:
        a0, a1 = max(0, int(round(along_lo))), min(h, int(round(along_hi)) + 1)
        n0, n1 = max(0, int(round(edge)) - 12), min(w, int(round(edge)) + 13)
        if a1 - a0 < 8 or n1 <= n0:
            return float(np.clip(edge, 0.0, w - 1.0))
        prof = plane[a0:a1, n0:n1].mean(axis=0)
    else:
        a0, a1 = max(0, int(round(along_lo))), min(w, int(round(along_hi)) + 1)
        n0, n1 = max(0, int(round(edge)) - 12), min(h, int(round(edge)) + 13)
        if a1 - a0 < 8 or n1 <= n0:
            return float(np.clip(edge, 0.0, h - 1.0))
        prof = plane[n0:n1, a0:a1].mean(axis=1)
    best_i = int(np.argmax(prof))
    if float(prof[best_i]) >= 0.25:
        lo, hi = max(0, best_i - 1), min(len(prof), best_i + 2)
        weights = prof[lo:hi]
        if float(weights.sum()) > 1e-6:
            return float(n0 + np.sum(np.arange(lo, hi) * weights) / float(weights.sum()))
        return float(n0 + best_i)
    return float(np.clip(edge, 0.0, (w if vertical else h) - 1.0))


def _route_c_gutter_tick_sides(
    output: dict,
    rgb01: np.ndarray | None,
    plot_xyxy: list[float],
    size: tuple[int, int],
) -> dict[str, dict]:
    """Build WP1 subpixel tick slot proposals per side (gutter ink centroids snapped to tick strokes)."""
    h, w = size
    px0 = float(np.clip(plot_xyxy[0], 0.0, max(0.0, w - 1.0)))
    py0 = float(np.clip(plot_xyxy[1], 0.0, max(0.0, h - 1.0)))
    px1 = float(np.clip(plot_xyxy[2], 0.0, max(0.0, w - 1.0)))
    py1 = float(np.clip(plot_xyxy[3], 0.0, max(0.0, h - 1.0)))
    if px1 - px0 < 12.0 or py1 - py0 < 12.0:
        return {}
    clamped_plot = [px0, py0, px1, py1]
    tick_prob = output["axis"]["tick_fields"][2].detach().float().sigmoid().cpu().numpy()
    spine_xy_t = output["axis"].get("spine_xy")
    spine_xy = (
        spine_xy_t.detach().float().sigmoid().cpu().numpy()[0]
        if spine_xy_t is not None
        else np.zeros((2, h, w), dtype=np.float32)
    )
    stroke_by_side = _extract_1d_tick_peaks_by_side(tick_prob, clamped_plot, size, band_half=10, min_prob=0.25)
    gutter_by_side = (
        _extract_gutter_ink_peaks_by_side(rgb01, clamped_plot, size)
        if rgb01 is not None
        else {"bottom": [], "top": [], "left": [], "right": []}
    )

    sides: dict[str, dict] = {}
    specs = (
        ("bottom", py1, py0, px0, px1),
        ("top", py0, py1, px0, px1),
        ("left", px0, px1, py0, py1),
        ("right", px1, px0, py0, py1),
    )
    for side, edge, opposite, alo, ahi in specs:
        gutters = sorted(p for p in gutter_by_side[side] if (alo - 24.0) <= p <= (ahi + 24.0))
        strokes = sorted(p for p in stroke_by_side[side] if (alo - 24.0) <= p <= (ahi + 24.0))
        used_strokes: set[int] = set()
        raw_pairs: list[tuple[float, str]] = []
        if len(gutters) >= 2:
            for g in gutters:
                best_j = None
                best_d = 6.01
                for j, s in enumerate(strokes):
                    if j in used_strokes:
                        continue
                    d = abs(s - g)
                    if d < best_d:
                        best_d = d
                        best_j = j
                if best_j is not None:
                    used_strokes.add(best_j)
                    raw_pairs.append((float(strokes[best_j]), "wp1_gutter_snapped_tick_stroke"))
                else:
                    raw_pairs.append((float(g), "wp1_gutter_ink_centroid"))
        elif len(strokes) >= 2:
            raw_pairs = [(float(s), "route_c_tick_prob_peak") for s in strokes]

        raw_pairs.sort(key=lambda item: item[0])
        positions: list[float] = []
        sources: list[str] = []
        for pos, src in raw_pairs:
            if not positions or (pos - positions[-1]) >= 3.0:
                positions.append(round(pos, 3))
                sources.append(src)
        if len(positions) > 28:
            snapped_idx = [i for i, src in enumerate(sources) if src == "wp1_gutter_snapped_tick_stroke"]
            if 2 <= len(snapped_idx) <= 28:
                keep_i = snapped_idx
            else:
                keep_i = sorted(set(np.linspace(0, len(positions) - 1, 28, dtype=int).tolist()))
            positions = [positions[i] for i in keep_i]
            sources = [sources[i] for i in keep_i]
        if len(positions) >= 2:
            normal = _refine_normal_from_spine(spine_xy, side, edge, alo, ahi, size)
            sides[side] = dict(
                reference_normal=round(float(normal), 3),
                positions=positions,
                slot_sources=sources,
                plot_edge=float(edge),
                opposite_edge=float(opposite),
                plot_along_span=[float(alo), float(ahi)],
                method="wp1_gutter_ink_and_tick_peaks.v1",
            )
    return sides


def _suppress_on_spine_tick_blobs(axis: dict, mask_threshold: float) -> torch.Tensor:
    """Drop tick components lying completely flat along closed orthogonal spines."""
    tick_logits = axis["tick_fields"][2]
    tick_bin = (tick_logits.detach().float().sigmoid().cpu().numpy() >= mask_threshold).astype(np.uint8)
    if not tick_bin.any():
        return tick_logits
    spine_any = (axis["spine"].detach().float().sigmoid().cpu().numpy() >= mask_threshold).astype(np.uint8)
    closed = np.maximum(
        spine_any,
        np.maximum(
            cv2.morphologyEx(spine_any, cv2.MORPH_CLOSE, np.ones((1, 17), np.uint8)),
            cv2.morphologyEx(spine_any, cv2.MORPH_CLOSE, np.ones((17, 1), np.uint8)),
        ),
    )
    spine_xy_raw = axis.get("spine_xy")
    if spine_xy_raw is not None:
        sxy = spine_xy_raw.detach().float().sigmoid().cpu().numpy()
        if sxy.ndim == 4:
            sxy = sxy[0]
        if sxy.ndim == 3 and sxy.shape[0] >= 2:
            sx = (sxy[0] >= mask_threshold).astype(np.uint8)
            sy = (sxy[1] >= mask_threshold).astype(np.uint8)
            sx_closed = cv2.morphologyEx(sx, cv2.MORPH_CLOSE, np.ones((1, 17), np.uint8))
            sy_closed = cv2.morphologyEx(sy, cv2.MORPH_CLOSE, np.ones((17, 1), np.uint8))
            closed = np.maximum(closed, np.maximum(sx_closed, sy_closed))
    if not closed.any():
        return tick_logits
    spine_band = cv2.dilate(closed, np.ones((3, 3), np.uint8)) > 0
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(tick_bin, connectivity=8)
    keep = np.zeros_like(tick_bin, dtype=bool)
    for i in range(1, n_comp):
        x, y, bw, bh, _area = stats[i]
        comp = labels[y : y + bh, x : x + bw] == i
        if np.any(comp & ~spine_band[y : y + bh, x : x + bw]):
            keep[y : y + bh, x : x + bw] |= comp
    keep_t = torch.as_tensor(keep, device=tick_logits.device, dtype=torch.bool)
    return torch.where(keep_t, tick_logits, tick_logits.new_full(tick_logits.shape, -10.0))
