"""Unified multi-metric post-hoc evaluator for external SOTA and F2D models.

Implements four complementary evaluation lenses synthesized from 2021-2026 literature:
1. ICPR-6b / Task 7 continuous similarity + pt@2%/5%/10% + Series MAE (bit-identical to ISeg).
2. RMS-F1 (DePlot, ACL 2023): Relative Mapping Similarity over (row, col, value) mappings.
3. NMS (PaperUnPlot, VLDB 2026): Span-Normalized Mapping Similarity robust to narrow/log axes.
4. RFV & Point Coverage (ChartDensity-Bench, 2026): Output format validity & point recall.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _pt_x(p: dict[str, Any]) -> Any:
    return p["x"] if p.get("x") is not None else p.get("x2")


def _pt_y(p: dict[str, Any]) -> Any:
    return p["y"] if p.get("y") is not None else p.get("y2")


def _norm_cat(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _normalized_levenshtein(a: str, b: str) -> float:
    sa, sb = _norm_cat(a), _norm_cat(b)
    if sa == sb:
        return 0.0
    la, lb = len(sa), len(sb)
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(sa, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(sb, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / float(max(la, lb))


# ---------------------------------------------------------------------------
# 1. ICPR-6b / Task 7 continuous similarity (identical to ISeg route_c_task6b_eval)
# ---------------------------------------------------------------------------

def _series_similarity_discrete(
    pred_pts: list[dict[str, Any]], gt_pts: list[dict[str, Any]], y_span: float
) -> tuple[float, int, int, int, int]:
    gt_valid = [
        (_norm_cat(_pt_x(p)), float(_pt_y(p)))
        for p in gt_pts
        if isinstance(_pt_y(p), (int, float)) and math.isfinite(float(_pt_y(p)))
    ]
    pred_map: dict[str, list[float]] = defaultdict(list)
    for p in pred_pts:
        py = _pt_y(p)
        if isinstance(py, (int, float)) and math.isfinite(float(py)):
            pred_map[_norm_cat(_pt_x(p))].append(float(py))
    if not gt_valid:
        return (1.0 if not pred_pts else 0.0), 0, 0, 0, 0

    sim_sum = 0.0
    hit2 = hit5 = hit10 = 0
    denom_span = max(1e-9, y_span)
    for cat, yg in gt_valid:
        cands = pred_map.get(cat)
        if not cands:
            continue
        best_i = min(range(len(cands)), key=lambda i: abs(cands[i] - yg))
        yp = cands.pop(best_i)
        err = abs(yp - yg)
        tol5 = 0.05 * denom_span
        sim_sum += max(0.0, 1.0 - err / tol5)
        rel = err / denom_span
        if rel <= 0.02:
            hit2 += 1
        if rel <= 0.05:
            hit5 += 1
        if rel <= 0.10:
            hit10 += 1

    n_pred = sum(1 for p in pred_pts if p.get("y") is not None)
    denom = max(len(gt_valid), n_pred)
    return sim_sum / max(1, denom), len(gt_valid), hit2, hit5, hit10


def _series_similarity_scatter(
    pred_pts: list[dict[str, Any]], gt_pts: list[dict[str, Any]], x_span: float, y_span: float
) -> tuple[float, int, int, int, int]:
    gt_xy = np.array(
        [
            [float(_pt_x(p)), float(_pt_y(p))]
            for p in gt_pts
            if isinstance(_pt_x(p), (int, float)) and isinstance(_pt_y(p), (int, float))
        ],
        dtype=np.float64,
    )
    pred_xy = np.array(
        [
            [float(_pt_x(p)), float(_pt_y(p))]
            for p in pred_pts
            if isinstance(_pt_x(p), (int, float)) and isinstance(_pt_y(p), (int, float))
        ],
        dtype=np.float64,
    )
    if len(gt_xy) == 0:
        return (1.0 if len(pred_xy) == 0 else 0.0), 0, 0, 0, 0
    if len(pred_xy) == 0:
        return 0.0, len(gt_xy), 0, 0, 0

    sx, sy = max(1e-9, x_span), max(1e-9, y_span)
    dx = (pred_xy[:, None, 0] - gt_xy[None, :, 0]) / sx
    dy = (pred_xy[:, None, 1] - gt_xy[None, :, 1]) / sy
    dist = np.hypot(dx, dy)
    ri, ci = linear_sum_assignment(dist)
    sim_sum = 0.0
    hit2 = hit5 = hit10 = 0
    for r, c in zip(ri, ci):
        d = float(dist[r, c])
        sim_sum += max(0.0, 1.0 - d / 0.05)
        if d <= 0.02:
            hit2 += 1
        if d <= 0.05:
            hit5 += 1
        if d <= 0.10:
            hit10 += 1
    return sim_sum / max(len(gt_xy), len(pred_xy)), len(gt_xy), hit2, hit5, hit10


def _series_similarity_line(
    pred_pts: list[dict[str, Any]], gt_pts: list[dict[str, Any]], x_span: float, y_span: float
) -> tuple[float, int, int, int, int]:
    gt_xy = np.array(
        [
            [float(_pt_x(p)), float(_pt_y(p))]
            for p in gt_pts
            if isinstance(_pt_x(p), (int, float)) and isinstance(_pt_y(p), (int, float))
        ],
        dtype=np.float64,
    )
    pred_xy = np.array(
        [
            [float(_pt_x(p)), float(_pt_y(p))]
            for p in pred_pts
            if isinstance(_pt_x(p), (int, float)) and isinstance(_pt_y(p), (int, float))
        ],
        dtype=np.float64,
    )
    if len(gt_xy) == 0:
        return (1.0 if len(pred_xy) == 0 else 0.0), 0, 0, 0, 0
    if len(pred_xy) == 0:
        return 0.0, len(gt_xy), 0, 0, 0

    order = np.argsort(pred_xy[:, 0])
    px_s, py_s = pred_xy[order, 0], pred_xy[order, 1]
    sx, sy = max(1e-9, x_span), max(1e-9, y_span)
    x_lo, x_hi = float(px_s[0]) - 0.02 * sx, float(px_s[-1]) + 0.02 * sx

    sim_sum = 0.0
    hit2 = hit5 = hit10 = 0
    for xg, yg in gt_xy:
        if x_lo <= xg <= x_hi and len(px_s) >= 2:
            yp_interp = float(np.interp(xg, px_s, py_s))
            err_interp = abs(yp_interp - yg) / sy
        else:
            err_interp = float("inf")
        d_near = float(np.min(np.hypot((pred_xy[:, 0] - xg) / sx, (pred_xy[:, 1] - yg) / sy)))
        err = min(err_interp, d_near)
        sim_sum += max(0.0, 1.0 - err / 0.05)
        if err <= 0.02:
            hit2 += 1
        if err <= 0.05:
            hit5 += 1
        if err <= 0.10:
            hit10 += 1
    return sim_sum / len(gt_xy), len(gt_xy), hit2, hit5, hit10


def score_icpr6b(pred_series: list[dict[str, Any]], gt_series: list[dict[str, Any]], gt_class: str) -> dict[str, Any]:
    all_y = [
        float(_pt_y(p))
        for s in gt_series
        for p in (s.get("data") or [])
        if isinstance(_pt_y(p), (int, float)) and math.isfinite(float(_pt_y(p)))
    ]
    all_x_num = [
        float(_pt_x(p))
        for s in gt_series
        for p in (s.get("data") or [])
        if isinstance(_pt_x(p), (int, float)) and math.isfinite(float(_pt_x(p)))
    ]
    y_span = max(float(max(all_y) - min(all_y)), abs(float(max(all_y))), 1e-6) if all_y else 1.0
    x_span = max(float(max(all_x_num) - min(all_x_num)), abs(float(max(all_x_num))), 1e-6) if all_x_num else 1.0
    is_discrete = gt_class in ("vertical bar", "horizontal bar") or any(
        isinstance(_pt_x(p), str) for s in gt_series for p in (s.get("data") or [])
    )

    n_p, n_g = len(pred_series), len(gt_series)
    if n_g == 0:
        return {"score": 1.0 if n_p == 0 else 0.0, "gt_pts": 0, "hit2": 0, "hit5": 0, "hit10": 0, "n_pred_series": n_p, "n_gt_series": 0}
    if n_p == 0:
        gt_total = sum(sum(1 for p in (s.get("data") or []) if _pt_y(p) is not None) for s in gt_series)
        return {"score": 0.0, "gt_pts": gt_total, "hit2": 0, "hit5": 0, "hit10": 0, "n_pred_series": 0, "n_gt_series": n_g}

    sim_mat = np.zeros((n_p, n_g), dtype=np.float64)
    meta: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for i, ps in enumerate(pred_series):
        for j, gs in enumerate(gt_series):
            if is_discrete:
                sim, n_gt, h2, h5, h10 = _series_similarity_discrete(ps.get("data") or [], gs.get("data") or [], y_span)
            elif gt_class == "scatter":
                sim, n_gt, h2, h5, h10 = _series_similarity_scatter(ps.get("data") or [], gs.get("data") or [], x_span, y_span)
            else:
                sim, n_gt, h2, h5, h10 = _series_similarity_line(ps.get("data") or [], gs.get("data") or [], x_span, y_span)
            sim_mat[i, j] = sim
            meta[(i, j)] = (n_gt, h2, h5, h10)

    ri, ci = linear_sum_assignment(-sim_mat)
    total_sim = float(sum(sim_mat[r, c] for r, c in zip(ri, ci)))
    chart_score = total_sim / max(n_p, n_g)

    matched_g = set(ci.tolist())
    gt_pts = hit2 = hit5 = hit10 = 0
    for r, c in zip(ri, ci):
        n_gt, h2, h5, h10 = meta[(int(r), int(c))]
        gt_pts += n_gt
        hit2 += h2
        hit5 += h5
        hit10 += h10
    for j in range(n_g):
        if j not in matched_g:
            gt_pts += sum(1 for p in (gt_series[j].get("data") or []) if _pt_y(p) is not None)

    return {
        "score": chart_score,
        "gt_pts": gt_pts,
        "hit2": hit2,
        "hit5": hit5,
        "hit10": hit10,
        "n_pred_series": n_p,
        "n_gt_series": n_g,
    }


def score_official_metric6b(pred_series: list[dict[str, Any]], gt_series: list[dict[str, Any]], gt_class: str) -> float:
    """M2: Official named ICPR CHART-Info metric6b.py score (with series legend name similarity)."""
    import sys
    from pathlib import Path
    wf = Path(__file__).resolve().parents[3] / "workflower"
    if str(wf) not in sys.path:
        sys.path.insert(0, str(wf))
    from scr.metric.chartinfo import data_score

    if not gt_series or not any(s.get("data") for s in gt_series):
        return 1.0 if not pred_series else 0.0
    if not pred_series:
        return 0.0
    kind = gt_class.strip().lower()
    if kind == "scatter-line":
        kind = "line"
    clean_pred = []
    for s in pred_series:
        pts = []
        for p in s.get("data") or []:
            xv, yv = _pt_x(p), _pt_y(p)
            if xv is None or not isinstance(yv, (int, float)) or not math.isfinite(float(yv)):
                continue
            pts.append({"x": xv, "y": float(yv)})
        if pts:
            clean_pred.append({"name": str(s.get("name") or ""), "data": pts})
    clean_gt = []
    for s in gt_series:
        pts = []
        for p in s.get("data") or []:
            xv, yv = _pt_x(p), _pt_y(p)
            if xv is None or not isinstance(yv, (int, float)) or not math.isfinite(float(yv)):
                continue
            pts.append({"x": xv, "y": float(yv)})
        if pts:
            clean_gt.append({"name": str(s.get("name") or ""), "data": pts})
    if not clean_gt:
        return 1.0 if not clean_pred else 0.0
    if not clean_pred:
        return 0.0
    try:
        with np.errstate(all="ignore"):
            val = float(data_score(kind, clean_pred, clean_gt))
        return val if math.isfinite(val) else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# 2. RMS-F1 (DePlot, ACL 2023) & 3. NMS (PaperUnPlot, VLDB 2026)
# ---------------------------------------------------------------------------

def _series_to_mappings(series_list: list[dict[str, Any]], max_entries: int = 200) -> list[tuple[str, str, float]]:
    """Flatten series list into (x_key_str, series_name_str, y_float) mappings for RMS/NMS."""
    mappings: list[tuple[str, str, float]] = []
    for s_idx, s in enumerate(series_list):
        sname = str(s.get("name") or f"series_{s_idx}")
        pts = [
            p
            for p in (s.get("data") or [])
            if isinstance(_pt_y(p), (int, float)) and math.isfinite(float(_pt_y(p)))
        ]
        # Uniformly subsample dense curves (>200 points) to keep Hungarian matching bounded & fair.
        if len(pts) > max_entries:
            idxs = np.linspace(0, len(pts) - 1, max_entries, dtype=int)
            pts = [pts[i] for i in idxs]
        for p in pts:
            xv = _pt_x(p)
            x_key = f"{float(xv):.4g}" if isinstance(xv, (int, float)) else str(xv or "")
            mappings.append((x_key, sname, float(_pt_y(p))))
    return mappings


def score_rms_and_nms(
    pred_series: list[dict[str, Any]],
    gt_series: list[dict[str, Any]],
    *,
    tau: float = 0.5,
    theta: float = 0.1,
    nms_alpha: float = 0.05,
) -> dict[str, float]:
    """Compute DePlot RMS-F1 and PaperUnPlot span-normalized NMS F1 over table mappings."""
    p_maps = _series_to_mappings(pred_series)
    g_maps = _series_to_mappings(gt_series)
    if not g_maps and not p_maps:
        return {"rms_precision": 1.0, "rms_recall": 1.0, "rms_f1": 1.0, "nms_f1": 1.0}
    if not g_maps or not p_maps:
        return {"rms_precision": 0.0, "rms_recall": 0.0, "rms_f1": 0.0, "nms_f1": 0.0}

    # Cap total mapping entries at 250 per side for O(N^3) Hungarian efficiency on dense curves.
    if len(p_maps) > 250:
        p_maps = [p_maps[i] for i in np.linspace(0, len(p_maps) - 1, 250, dtype=int)]
    if len(g_maps) > 250:
        g_maps = [g_maps[i] for i in np.linspace(0, len(g_maps) - 1, 250, dtype=int)]

    g_vals = np.array([g[2] for g in g_maps], dtype=np.float64)
    y_span = max(float(np.ptp(g_vals)), abs(float(np.max(np.abs(g_vals)))), 1e-6)
    use_log_nms = bool(np.all(g_vals > 0) and (float(np.max(g_vals)) / max(1e-12, float(np.min(g_vals)))) >= 100.0)
    log_span = max(1e-6, float(np.ptp(np.log10(np.clip(g_vals, 1e-12, None))))) if use_log_nms else 1.0

    np_len, ng_len = len(p_maps), len(g_maps)
    rms_sim = np.zeros((np_len, ng_len), dtype=np.float64)
    nms_sim = np.zeros((np_len, ng_len), dtype=np.float64)

    for i, (px, ps, py) in enumerate(p_maps):
        for j, (gx, gs, gy) in enumerate(g_maps):
            # Key distance: combine x-key and series-name (if multi-series); when GT has unnamed/single series, rely on x-key.
            dx_key = _normalized_levenshtein(px, gx)
            if len(gt_series) > 1 and not gs.startswith("unnamed data series"):
                d_key = 0.5 * (dx_key + _normalized_levenshtein(ps, gs))
            else:
                d_key = dx_key
            key_factor = max(0.0, 1.0 - min(1.0, d_key / max(1e-9, tau)))
            if key_factor <= 0.0:
                continue

            # DePlot RMS numeric distance: min(1, |p - g| / max(|g|, eps)) / theta
            rel_rms = abs(py - gy) / max(abs(gy), 1e-9)
            num_rms = max(0.0, 1.0 - min(1.0, rel_rms / max(1e-9, theta)))
            rms_sim[i, j] = key_factor * num_rms

            # PaperUnPlot NMS numeric distance: normalized by axis span (or log10 span on log-scale axes)
            if use_log_nms and py > 0 and gy > 0:
                rel_nms = abs(math.log10(py) - math.log10(gy)) / log_span
            else:
                rel_nms = abs(py - gy) / y_span
            num_nms = max(0.0, 1.0 - min(1.0, rel_nms / max(1e-9, nms_alpha)))
            nms_sim[i, j] = key_factor * num_nms

    def _assign_f1(mat: np.ndarray) -> tuple[float, float, float]:
        ri, ci = linear_sum_assignment(-mat)
        matched = float(sum(mat[r, c] for r, c in zip(ri, ci)))
        prec = matched / float(np_len)
        rec = matched / float(ng_len)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
        return prec, rec, f1

    rms_p, rms_r, rms_f1 = _assign_f1(rms_sim)
    _, _, nms_f1 = _assign_f1(nms_sim)
    return {
        "rms_precision": rms_p,
        "rms_recall": rms_r,
        "rms_f1": rms_f1,
        "nms_f1": nms_f1,
    }


def score_prediction(
    pred_series: list[dict[str, Any]],
    gt_series: list[dict[str, Any]],
    gt_class: str,
    *,
    parser_used: str = "unknown",
    tau: float = 0.5,
    theta: float = 0.1,
    nms_alpha: float = 0.05,
) -> dict[str, Any]:
    icpr = score_icpr6b(pred_series, gt_series, gt_class)
    official_named = score_official_metric6b(pred_series, gt_series, gt_class)
    tab = score_rms_and_nms(pred_series, gt_series, tau=tau, theta=theta, nms_alpha=nms_alpha)
    return {
        **icpr,
        "icpr_6b_official_named": official_named,
        **tab,
        "rfv_valid": bool(len(pred_series) > 0 and parser_used != "failed"),
        "parser_used": parser_used,
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"count": 0}
        gt_pts = sum(int(r["gt_pts"]) for r in sub)
        h2 = sum(int(r["hit2"]) for r in sub)
        h5 = sum(int(r["hit5"]) for r in sub)
        h10 = sum(int(r["hit10"]) for r in sub)
        lats = [float(r["latency_ms"]) for r in sub if r.get("latency_ms") is not None]
        named_vals = [float(r["icpr_6b_official_named"]) for r in sub if r.get("icpr_6b_official_named") is not None]
        return {
            "count": n,
            "icpr6b_mean_score_pct": round(100.0 * float(np.mean([r["score"] for r in sub])), 2),
            "official_named_icpr6b_mean_score_pct": round(100.0 * float(np.mean(named_vals)), 2) if named_vals else None,
            "rms_f1_pct": round(100.0 * float(np.mean([r["rms_f1"] for r in sub])), 2),
            "nms_f1_pct": round(100.0 * float(np.mean([r["nms_f1"] for r in sub])), 2),
            "rfv_valid_pct": round(100.0 * float(np.mean([1.0 if r["rfv_valid"] else 0.0 for r in sub])), 2),
            "gt_points": gt_pts,
            "pt_acc_2pct": round(100.0 * h2 / max(1, gt_pts), 2),
            "pt_acc_5pct": round(100.0 * h5 / max(1, gt_pts), 2),
            "pt_acc_10pct": round(100.0 * h10 / max(1, gt_pts), 2),
            "series_count_mae": round(float(np.mean([abs(r["n_pred_series"] - r["n_gt_series"]) for r in sub])), 3),
            "mean_latency_ms": round(float(np.mean(lats)), 1) if lats else None,
            "median_latency_ms": round(float(np.median(lats)), 1) if lats else None,
        }

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_class[r["gt_class"]].append(r)
        for t in r.get("scored_task_list") or []:
            if t in ("6b", "7"):
                by_task[f"task_{t}"].append(r)

    return {
        "overall": _agg(records),
        "by_class": {k: _agg(v) for k, v in sorted(by_class.items())},
        "by_task": {k: _agg(v) for k, v in sorted(by_task.items())},
    }
