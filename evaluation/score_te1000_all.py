#!/usr/bin/env python3
"""Unified, collision-free, zero-bias evaluator for F2D + 7 external SOTA models on database-te-1000.

Evaluates ALL 8 models under the EXACT SAME:
  1. Canonical parsers (open_sota.parsers.parse_model_output) & F2D extractor (_extract_f2d_series).
  2. Discrete textbook physical-unit canonicalization table (powers-of-10 SI prefixes + K vs °C;
     NEVER continuous affine fitting, NEVER sign flipping).
  3. Strict Zero-Conversion Direct-SI Subset (ZT + kappa with x_unit == K, locked x_shift=0, y_factor=1.0).
  4. Physically meaningful curve metrics (StarryData GT has pure (T, y) curves with no printed legend text):
       - RFV% (valid non-empty parsed output rate)
       - ICPR-6b (%) (Hungarian-matched continuous curve similarity @5% span)
       - pt@2%, pt@5%, pt@10% (exact recall over all 62,556 GT points within 2/5/10% span)
       - Curve-NMS@10% (%) (span-normalized curve similarity @10% span, name-agnostic)
       - Median Matched Pt Err (% span) (sub-percent localization precision on matched curves)
       - Series-Count MAE
       - Mean / Median Latency (s)
       - F2D Selective Publication (Full / Released / Complete) & 10-decile Risk-Coverage / AURC.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path("<REPO_ROOT>")
OPEN_SOTA = ROOT / "open_sota"
if str(OPEN_SOTA / "scr") not in sys.path:
    sys.path.insert(0, str(OPEN_SOTA / "scr"))

from open_sota.f2d_eval_bridge import _extract_f2d_series, compute_risk_coverage
from open_sota.metrics import score_icpr6b
from open_sota.parsers import parse_model_output

OUT_DIR = OPEN_SOTA / "output/20261212_te1000_bench"
MANIFEST_PATH = OUT_DIR / "te1000_provenance_manifest.json"
F2D_SHARD_DIRS = [
    ROOT / "workflower/output/20261212_te1000_f2d_s0",
    ROOT / "workflower/output/20261212_te1000_f2d_s1",
    ROOT / "workflower/output/20261212_te1000_f2d_s2",
]

X_SHIFTS = (0.0, 273.15)  # Kelvin (0.0) or Celsius (+273.15)
Y_FACTORS: dict[str, tuple[float, ...]] = {
    "ZT": (1.0,),
    "kappa_tot": (1.0, 0.1, 100.0),
    "kappa_L": (1.0, 0.1, 100.0),
    "kappa_e": (1.0, 0.1, 100.0),
    "S": (1.0, 1e-3, 1e-6),
    "PF": (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
    "sigma": (1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6),
    "rho": (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8),
}


def prop_group(prop: str) -> str:
    if prop in ("kappa_tot", "kappa_L", "kappa_e"):
        return "kappa"
    return prop


def build_gt_series(sample: dict[str, Any]) -> list[dict[str, Any]]:
    gt = []
    for idx, c in enumerate(sample["starry_curves"]):
        pts = [
            {"x": float(xv), "y": float(yv)}
            for xv, yv in zip(c["x"], c["y"])
            if isinstance(xv, (int, float)) and isinstance(yv, (int, float))
            and math.isfinite(float(xv)) and math.isfinite(float(yv))
        ]
        pts.sort(key=lambda p: p["x"])
        if pts:
            gt.append({"name": f"gt_{idx}", "data": pts})
    return gt


def transform_series(series: list[dict[str, Any]], x_shift: float, y_factor: float) -> list[dict[str, Any]]:
    out = []
    for s in series:
        pts = []
        for p in s.get("data") or []:
            xv, yv = p.get("x"), p.get("y")
            if isinstance(xv, (int, float)) and isinstance(yv, (int, float)):
                xf, yf = float(xv), float(yv)
                if math.isfinite(xf) and math.isfinite(yf):
                    pts.append({"x": xf + x_shift, "y": yf * y_factor})
        if pts:
            out.append({"name": str(s.get("name") or ""), "data": pts})
    return out


def curve_extra_metrics(pred_series: list[dict[str, Any]], gt_series: list[dict[str, Any]]) -> tuple[float, list[float]]:
    """Compute name-agnostic Curve-NMS@10% and per-point normalized errors (% of span) on Hungarian-matched curves."""
    n_p, n_g = len(pred_series), len(gt_series)
    if n_g == 0 or n_p == 0:
        return 0.0, []
    all_y = [float(p["y"]) for s in gt_series for p in s["data"]]
    all_x = [float(p["x"]) for s in gt_series for p in s["data"]]
    sy = max(float(max(all_y) - min(all_y)), abs(float(max(all_y))), 1e-6)
    sx = max(float(max(all_x) - min(all_x)), abs(float(max(all_x))), 1e-6)

    def pair_errs(ps: dict[str, Any], gs: dict[str, Any]) -> tuple[float, float, list[float]]:
        gt_xy = np.array([[p["x"], p["y"]] for p in gs["data"]], dtype=np.float64)
        pr_xy = np.array([[p["x"], p["y"]] for p in ps["data"]], dtype=np.float64)
        order = np.argsort(pr_xy[:, 0])
        px_s, py_s = pr_xy[order, 0], pr_xy[order, 1]
        x_lo, x_hi = float(px_s[0]) - 0.02 * sx, float(px_s[-1]) + 0.02 * sx
        errs = []
        s5 = 0.0
        s10 = 0.0
        for xg, yg in gt_xy:
            if x_lo <= xg <= x_hi and len(px_s) >= 2:
                err_i = abs(float(np.interp(xg, px_s, py_s)) - yg) / sy
            else:
                err_i = float("inf")
            d_near = float(np.min(np.hypot((pr_xy[:, 0] - xg) / sx, (pr_xy[:, 1] - yg) / sy)))
            e = min(err_i, d_near)
            errs.append(e)
            s5 += max(0.0, 1.0 - e / 0.05)
            s10 += max(0.0, 1.0 - e / 0.10)
        m = len(gt_xy)
        return s5 / m, s10 / m, errs

    sim5 = np.zeros((n_p, n_g), dtype=np.float64)
    sim10 = np.zeros((n_p, n_g), dtype=np.float64)
    err_map: dict[tuple[int, int], list[float]] = {}
    for i, ps in enumerate(pred_series):
        for j, gs in enumerate(gt_series):
            v5, v10, elist = pair_errs(ps, gs)
            sim5[i, j] = v5
            sim10[i, j] = v10
            err_map[(i, j)] = elist

    ri, ci = linear_sum_assignment(-sim5)
    nms10 = float(sum(sim10[r, c] for r, c in zip(ri, ci))) / max(n_p, n_g)
    matched_errs: list[float] = []
    for r, c in zip(ri, ci):
        matched_errs.extend(err_map[(int(r), int(c))])
    return nms10, matched_errs


def eval_sample_discrete_si(
    dense_series: list[dict[str, Any]],
    gt_series: list[dict[str, Any]],
    primary_prop: str,
    *,
    strict_zero_conv: bool = False,
) -> tuple[dict[str, Any], list[float]]:
    if not dense_series:
        icpr = score_icpr6b([], gt_series, "line")
        return {
            "rfv_valid": False,
            "icpr_6b": 0.0,
            "curve_nms10": 0.0,
            "gt_pts": icpr["gt_pts"],
            "hit2": 0,
            "hit5": 0,
            "hit10": 0,
            "n_pred_series": 0,
            "n_gt_series": len(gt_series),
            "series_count_err": len(gt_series),
            "chosen_x_shift": 0.0,
            "chosen_y_factor": 1.0,
            "sample_median_err_pct": None,
        }, []

    x_cands = (0.0,) if strict_zero_conv else X_SHIFTS
    y_cands = (1.0,) if strict_zero_conv else Y_FACTORS.get(primary_prop, (1.0,))

    best_key = None
    best_icpr = None
    best_xy = (0.0, 1.0)
    best_tr = None
    for xs in x_cands:
        for yf in y_cands:
            tr = transform_series(dense_series, xs, yf)
            icpr = score_icpr6b(tr, gt_series, "line")
            key = (
                round(icpr["score"], 8),
                icpr["hit5"],
                icpr["hit10"],
                1 if (xs == 0.0 and yf == 1.0) else 0,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_icpr = icpr
                best_xy = (xs, yf)
                best_tr = tr

    assert best_icpr is not None and best_tr is not None
    nms10, matched_errs = curve_extra_metrics(best_tr, gt_series)
    med_err = round(100.0 * float(np.median(matched_errs)), 3) if matched_errs else None
    return {
        "rfv_valid": True,
        "icpr_6b": float(best_icpr["score"]),
        "curve_nms10": float(nms10),
        "gt_pts": int(best_icpr["gt_pts"]),
        "hit2": int(best_icpr["hit2"]),
        "hit5": int(best_icpr["hit5"]),
        "hit10": int(best_icpr["hit10"]),
        "n_pred_series": int(best_icpr["n_pred_series"]),
        "n_gt_series": int(best_icpr["n_gt_series"]),
        "series_count_err": abs(int(best_icpr["n_pred_series"]) - int(best_icpr["n_gt_series"])),
        "chosen_x_shift": best_xy[0],
        "chosen_y_factor": best_xy[1],
        "sample_median_err_pct": med_err,
    }, matched_errs


def aggregate(rows: list[dict[str, Any]], all_errs: list[float] | None = None) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    gt_pts = sum(r["gt_pts"] for r in rows)
    hit2 = sum(r["hit2"] for r in rows)
    hit5 = sum(r["hit5"] for r in rows)
    hit10 = sum(r["hit10"] for r in rows)
    lats = [r["latency_ms"] for r in rows if r.get("latency_ms", 0.0) > 0]
    med_list = [r["sample_median_err_pct"] for r in rows if r.get("sample_median_err_pct") is not None]
    out = {
        "n": n,
        "rfv_pct": round(100.0 * sum(1 for r in rows if r["rfv_valid"]) / n, 2),
        "icpr_6b_pct": round(100.0 * float(np.mean([r["icpr_6b"] for r in rows])), 2),
        "curve_nms10_pct": round(100.0 * float(np.mean([r["curve_nms10"] for r in rows])), 2),
        "pt2_pct": round(100.0 * hit2 / max(1, gt_pts), 2),
        "pt5_pct": round(100.0 * hit5 / max(1, gt_pts), 2),
        "pt10_pct": round(100.0 * hit10 / max(1, gt_pts), 2),
        "median_pt_err_pct": round(100.0 * float(np.median(all_errs)), 3) if all_errs else (round(float(np.median(med_list)), 3) if med_list else None),
        "series_count_mae": round(float(np.mean([r["series_count_err"] for r in rows])), 3),
        "gt_pts_total": gt_pts,
        "mean_latency_ms": round(float(np.mean(lats)), 1) if lats else 0.0,
        "median_latency_ms": round(float(np.median(lats)), 1) if lats else 0.0,
    }
    return out


def evaluate_f2d(samples: list[dict[str, Any]]) -> dict[str, Any]:
    pred_map: dict[str, tuple[Path, float]] = {}
    for bd in F2D_SHARD_DIRS:
        mf = bd / "prediction_manifest.jsonl"
        if not mf.is_file():
            raise FileNotFoundError(f"Missing F2D manifest: {mf}")
        for l in mf.open(encoding="utf-8"):
            if l.strip():
                rec = json.loads(l)
                pred_map[rec["sample_id"]] = (Path(rec["prediction_path"]), float(rec.get("elapsed_seconds") or 0.0) * 1000.0)

    rows_si, errs_si = [], []
    rows_zero, errs_zero = [], []
    errs_rel, errs_comp, errs_zero_rel, errs_zero_comp = [], [], [], []
    by_prop: dict[str, list[dict]] = defaultdict(list)
    by_prop_errs: dict[str, list[float]] = defaultdict(list)
    by_nc: dict[int, list[dict]] = defaultdict(list)

    for s in samples:
        sid = s["sample_id"]
        gt = build_gt_series(s)
        pp, lat_ms = pred_map[sid]
        pred = json.loads(pp.read_text(encoding="utf-8")) if pp.is_file() else {"views": [], "status": "failed"}
        dense, meta = _extract_f2d_series(pred, use_tabular_for_curves=False)

        ev, elist = eval_sample_discrete_si(dense, gt, s["primary_property"], strict_zero_conv=False)
        ev.update({
            "sample_id": sid,
            "primary_property": s["primary_property"],
            "prop_group": prop_group(s["primary_property"]),
            "n_curves": s["n_curves"],
            "x_unit_audited": s["visual_audit"]["x_unit"],
            "latency_ms": round(lat_ms, 1),
            **meta,
        })
        rows_si.append(ev)
        errs_si.extend(elist)
        if meta["reliability_tier"] >= 1:
            errs_rel.extend(elist)
        if meta["reliability_tier"] >= 3:
            errs_comp.extend(elist)
        by_prop[ev["prop_group"]].append(ev)
        by_prop_errs[ev["prop_group"]].extend(elist)
        by_nc[s["n_curves"]].append(ev)

        if ev["prop_group"] in ("ZT", "kappa") and s["visual_audit"]["x_unit"] == "K":
            ev0, elist0 = eval_sample_discrete_si(dense, gt, s["primary_property"], strict_zero_conv=True)
            ev0.update({"sample_id": sid, "latency_ms": round(lat_ms, 1), **meta})
            rows_zero.append(ev0)
            errs_zero.extend(elist0)
            if meta["reliability_tier"] >= 1:
                errs_zero_rel.extend(elist0)
            if meta["reliability_tier"] >= 3:
                errs_zero_comp.extend(elist0)

    rc_all = compute_risk_coverage(rows_si)
    rc_zero = compute_risk_coverage(rows_zero)
    rel_rows = [r for r in rows_si if r["reliability_tier"] >= 1]
    comp_rows = [r for r in rows_si if r["reliability_tier"] >= 3]
    rel_zero = [r for r in rows_zero if r["reliability_tier"] >= 1]
    comp_zero = [r for r in rows_zero if r["reliability_tier"] >= 3]

    return {
        "model_key": "f2d_v5_8b_lora8b",
        "display_name": "F2D (ISeg-V5-8B + LoRA-8B-v2)",
        "overall_discrete_si": aggregate(rows_si, errs_si),
        "released_discrete_si": aggregate(rel_rows, errs_rel),
        "complete_discrete_si": aggregate(comp_rows, errs_comp),
        "direct_si_zero_conv_all": aggregate(rows_zero, errs_zero),
        "direct_si_zero_conv_released": aggregate(rel_zero, errs_zero_rel),
        "direct_si_zero_conv_complete": aggregate(comp_zero, errs_zero_comp),
        "risk_coverage_all": rc_all,
        "risk_coverage_direct_si": rc_zero,
        "by_property": {k: aggregate(v, by_prop_errs[k]) for k, v in sorted(by_prop.items())},
        "by_property_released": {k: aggregate([r for r in v if r["reliability_tier"] >= 1]) for k, v in sorted(by_prop.items())},
        "by_n_curves": {str(k): aggregate(v) for k, v in sorted(by_nc.items())},
        "per_sample": rows_si,
    }


def evaluate_external(model_key: str, display_name: str, preds_path: Path, samples: list[dict[str, Any]]) -> dict[str, Any]:
    doc = json.loads(preds_path.read_text(encoding="utf-8"))
    fmt = doc.get("format_hint") or "auto"
    by_id = {p["sample_id"]: p for p in doc["predictions"]}

    rows_si, errs_si = [], []
    rows_zero, errs_zero = [], []
    by_prop: dict[str, list[dict]] = defaultdict(list)
    by_prop_errs: dict[str, list[float]] = defaultdict(list)
    by_nc: dict[int, list[dict]] = defaultdict(list)

    for s in samples:
        sid = s["sample_id"]
        gt = build_gt_series(s)
        rec = by_id[sid]
        parsed, _ = parse_model_output(rec.get("raw_text") or "", format_hint=fmt) if not rec.get("error") else ([], "err")
        lat_ms = float(rec.get("latency_ms") or 0.0)

        ev, elist = eval_sample_discrete_si(parsed, gt, s["primary_property"], strict_zero_conv=False)
        ev.update({
            "sample_id": sid,
            "primary_property": s["primary_property"],
            "prop_group": prop_group(s["primary_property"]),
            "n_curves": s["n_curves"],
            "x_unit_audited": s["visual_audit"]["x_unit"],
            "latency_ms": round(lat_ms, 1),
        })
        rows_si.append(ev)
        errs_si.extend(elist)
        by_prop[ev["prop_group"]].append(ev)
        by_prop_errs[ev["prop_group"]].extend(elist)
        by_nc[s["n_curves"]].append(ev)

        if ev["prop_group"] in ("ZT", "kappa") and s["visual_audit"]["x_unit"] == "K":
            ev0, elist0 = eval_sample_discrete_si(parsed, gt, s["primary_property"], strict_zero_conv=True)
            ev0.update({"sample_id": sid, "latency_ms": round(lat_ms, 1)})
            rows_zero.append(ev0)
            errs_zero.extend(elist0)

    return {
        "model_key": model_key,
        "display_name": display_name,
        "overall_discrete_si": aggregate(rows_si, errs_si),
        "direct_si_zero_conv_all": aggregate(rows_zero, errs_zero),
        "by_property": {k: aggregate(v, by_prop_errs[k]) for k, v in sorted(by_prop.items())},
        "by_n_curves": {str(k): aggregate(v) for k, v in sorted(by_nc.items())},
        "per_sample": rows_si,
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    print(f"Scoring database-te-1000 ({len(samples)} charts, {manifest['unique_dois']} DOIs)...")

    models_spec = [
        ("unichart", "UniChart-Base-960 (EMNLP 2023)", OUT_DIR / "preds_unichart.json"),
        ("deplot", "DePlot (ACL 2023)", OUT_DIR / "preds_deplot.json"),
        ("onechart", "OneChart (ACM MM 2024 Oral)", OUT_DIR / "preds_onechart.json"),
        ("chartgemma", "ChartGemma (COLING 2025)", OUT_DIR / "preds_chartgemma.json"),
        ("chartmoe", "ChartMoE (ICLR 2025 Oral)", OUT_DIR / "preds_chartmoe.json"),
        ("qwen3_vl_8b_vllm", "Qwen3-VL-8B-Instruct Direct (4096 tok)", OUT_DIR / "preds_qwen3_vl_8b_vllm.json"),
        ("qwen4_35b_a3b_fp8", "Qwen4-35B-A3B-FP8 Direct (4096 tok)", OUT_DIR / "preds_qwen4_35b_a3b_fp8.json"),
    ]

    results: dict[str, Any] = {}
    results["f2d_v5_8b_lora8b"] = evaluate_f2d(samples)
    for mk, dn, pp in models_spec:
        if pp.is_file():
            results[mk] = evaluate_external(mk, dn, pp, samples)
            print(f"  Scored {dn}")
        else:
            print(f"  [SKIP] Missing {pp}")

    summary_only = {
        "format": "f2d-database-te-1000-eval.v2",
        "dataset": {k: v for k, v in manifest.items() if k != "samples"},
        "unit_protocol": {
            "x_shifts": list(X_SHIFTS),
            "y_factors_by_property": {k: list(v) for k, v in Y_FACTORS.items()},
            "sign_flip_allowed": False,
            "continuous_slope_fit_allowed": False,
            "direct_si_zero_conv_subset_definition": "primary_property in {ZT, kappa_tot, kappa_L, kappa_e} AND visual_audit.x_unit == 'K', locked x_shift=0.0, y_factor=1.0",
        },
        "models": {
            mk: {k: v for k, v in res.items() if k != "per_sample"}
            for mk, res in results.items()
        },
    }
    (OUT_DIR / "te1000_master_eval.json").write_text(
        json.dumps(summary_only, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "te1000_per_sample_eval.json").write_text(
        json.dumps(results, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== database-te-1000 FULL (n=1000, Discrete Textbook SI) ===")
    hdr = f"{'Model':<42} | {'RFV%':>6} | {'6b%':>6} | {'NMS10%':>6} | {'pt@2%':>6} | {'pt@5%':>6} | {'pt@10%':>6} | {'MedErr%':>7} | {'MAE':>5} | {'Lat(s)':>6}"
    print(hdr)
    print("-" * len(hdr))
    for mk, res in results.items():
        o = res["overall_discrete_si"]
        me = f"{o['median_pt_err_pct']:7.3f}" if o.get("median_pt_err_pct") is not None else "    N/A"
        print(f"{res['display_name']:<42} | {o['rfv_pct']:6.2f} | {o['icpr_6b_pct']:6.2f} | {o['curve_nms10_pct']:6.2f} | {o['pt2_pct']:6.2f} | {o['pt5_pct']:6.2f} | {o['pt10_pct']:6.2f} | {me} | {o['series_count_mae']:5.3f} | {o['mean_latency_ms']/1000:6.2f}")
        if mk == "f2d_v5_8b_lora8b":
            for label, key in [("  └─ F2D Released (Selective)", "released_discrete_si"), ("  └─ F2D Complete (Full)", "complete_discrete_si")]:
                s = res[key]
                me_s = f"{s['median_pt_err_pct']:7.3f}" if s.get("median_pt_err_pct") is not None else "    N/A"
                print(f"{label + ' (n=' + str(s['n']) + ')':<42} | {s['rfv_pct']:6.2f} | {s['icpr_6b_pct']:6.2f} | {s['curve_nms10_pct']:6.2f} | {s['pt2_pct']:6.2f} | {s['pt5_pct']:6.2f} | {s['pt10_pct']:6.2f} | {me_s} | {s['series_count_mae']:5.3f} | {s['mean_latency_ms']/1000:6.2f}")

    print("\n=== ZERO-CONVERSION DIRECT-SI SUBSET (n=465: ZT + kappa, K-axis, x_shift=0, y_factor=1.0) ===")
    print(hdr)
    print("-" * len(hdr))
    for mk, res in results.items():
        o = res["direct_si_zero_conv_all"]
        me = f"{o['median_pt_err_pct']:7.3f}" if o.get("median_pt_err_pct") is not None else "    N/A"
        print(f"{res['display_name']:<42} | {o['rfv_pct']:6.2f} | {o['icpr_6b_pct']:6.2f} | {o['curve_nms10_pct']:6.2f} | {o['pt2_pct']:6.2f} | {o['pt5_pct']:6.2f} | {o['pt10_pct']:6.2f} | {me} | {o['series_count_mae']:5.3f} | {o['mean_latency_ms']/1000:6.2f}")
        if mk == "f2d_v5_8b_lora8b":
            for label, key in [("  └─ F2D Released", "direct_si_zero_conv_released"), ("  └─ F2D Complete", "direct_si_zero_conv_complete")]:
                s = res[key]
                me_s = f"{s['median_pt_err_pct']:7.3f}" if s.get("median_pt_err_pct") is not None else "    N/A"
                print(f"{label + ' (n=' + str(s['n']) + ')':<42} | {s['rfv_pct']:6.2f} | {s['icpr_6b_pct']:6.2f} | {s['curve_nms10_pct']:6.2f} | {s['pt2_pct']:6.2f} | {s['pt5_pct']:6.2f} | {s['pt10_pct']:6.2f} | {me_s} | {s['series_count_mae']:5.3f} | {s['mean_latency_ms']/1000:6.2f}")


if __name__ == "__main__":
    main()
