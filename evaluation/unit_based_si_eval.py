#!/usr/bin/env python3
"""TMM revision W4: Strictly GT-FREE unit-text SI conversion evaluation on Sci-TE Easy-1000.

Reads ONLY Chart2data's own persisted Host-VLM axis `title`, `unit_raw`, and `annotations` from
workflower/output/20261215_te1000_f2d_v3_s*/predictions/*.json (zero GT peeking!) to deterministically
select (x_shift, y_factor) to SI units, then compares against:
  1. GT-Assisted Discrete-SI (existing protocol)
  2. Strictly GT-Free Unit-Text SI (this script)
  3. Zero-Conversion Direct-SI subset (ZT + kappa in K)
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("<REPO_ROOT>")
sys.path.insert(0, str(ROOT / "open_sota/scr"))
sys.path.insert(0, str(ROOT / "workflower/docs/12/14/paper_archive"))

import score_te1000_all as sc_std  # noqa: E402
from open_sota.f2d_eval_bridge import _extract_f2d_series  # noqa: E402
from open_sota.metrics import score_icpr6b  # noqa: E402

SHARDS = [ROOT / f"workflower/output/20261215_te1000_f2d_v3_s{i}" for i in range(3)]
OUT = ROOT / ".scratch/tmm_revision/w4_stats/te1000_unit_based_si_eval.json"


def _axis_texts(pred: dict[str, Any]) -> tuple[str, str]:
    """Extract Host-VLM observed x-axis and y-axis title/unit text (zero GT)."""
    x_parts, y_parts = [], []
    for v in pred.get("views") or []:
        for b in v.get("branches") or []:
            axes = (((b.get("semantic") or {}).get("coordinate") or {}).get("axes")) or []
            for ax in axes:
                dim = ax.get("dimension")
                txt = " ".join(
                    str(x) for x in [ax.get("title"), ax.get("unit_raw"), *(ax.get("annotations") or [])]
                    if x
                ).strip()
                if dim == "x" and txt:
                    x_parts.append(txt)
                elif dim == "y" and txt:
                    y_parts.append(txt)
    return " | ".join(x_parts), " | ".join(y_parts)


def _parse_power_of_10(text: str) -> float:
    """Parse explicit multiplier like 10^3, 10^-4, 10^{-3}, x10^2 if present in axis title/unit."""
    t = text.replace("−", "-").replace("–", "-")
    m = re.search(r"10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?", t)
    if m:
        p = int(m.group(1))
        if -9 <= p <= 9:
            return 10.0 ** p
    return 1.0


def infer_si_from_text(x_txt: str, y_txt: str, primary_prop: str) -> tuple[float, float, str]:
    """Deterministic physical SI factor from Host-VLM observed axis text ONLY (zero GT)."""
    xl = x_txt.lower()
    # Temperature shift: Celsius -> Kelvin (+273.15)
    if any(k in xl for k in ("°c", "deg c", "celsius", "(c)", "[c]", "/c", "t / c", "t(c)", "℃")):
        x_shift = 273.15
    else:
        x_shift = 0.0

    yt = y_txt.replace("μ", "u").replace("µ", "u").replace("Ω", "ohm").replace("−", "-").replace("–", "-")
    yl = yt.lower()
    prop = sc_std.prop_group(primary_prop)
    # Note: axis labels like "(10^3 S m^-1)" mean plotted numbers are divided by 10^3 -> multiply by 10^3
    # whereas "(10^-3 W m^-1 K^-2)" means plotted values are in units of 10^-3 -> multiply by 10^-3.
    p10 = _parse_power_of_10(yl)

    if prop == "ZT":
        return x_shift, 1.0, "zt_dimensionless"

    if prop == "kappa":
        if "mw" in yl and "cm" in yl:
            return x_shift, 0.1 * p10, "kappa_mW_cm"
        if "mw" in yl and ("m-1" in yl or "/m" in yl or "m^" in yl):
            return x_shift, 1e-3 * p10, "kappa_mW_m"
        if "cm" in yl and "w" in yl:
            return x_shift, 100.0 * p10, "kappa_W_cm"
        return x_shift, 1.0 * p10, "kappa_default_W_mK"

    if prop == "S":
        if "uv" in yl or "microv" in yl or "\\mu v" in yl:
            return x_shift, 1e-6 * p10, "S_uV_K"
        if "mv" in yl:
            return x_shift, 1e-3 * p10, "S_mV_K"
        return x_shift, 1.0 * p10, "S_default_V_K"

    if prop == "PF":
        if ("uw" in yl or "\\mu w" in yl) and "cm" in yl:
            return x_shift, 1e-4 * p10, "PF_uW_cmK2"
        if ("uw" in yl or "\\mu w" in yl):
            return x_shift, 1e-6 * p10, "PF_uW_mK2"
        if "mw" in yl and "cm" in yl:
            return x_shift, 1e-1 * p10, "PF_mW_cmK2"
        if "mw" in yl:
            return x_shift, 1e-3 * p10, "PF_mW_mK2"
        if "cm" in yl:
            return x_shift, 100.0 * p10, "PF_W_cmK2"
        return x_shift, 1.0 * p10, "PF_default_W_mK2"

    if prop == "sigma":
        # S/cm = 100 S/m; 10^3 S/cm = 1e5 S/m; 10^4 S/m = 1e4 S/m; S/m = 1
        if "cm" in yl:
            base = 100.0
            if "ms" in yl or "mill" in yl:
                base = 0.1
            elif "ks" in yl:
                base = 1e5
            return x_shift, base * p10, f"sigma_cm_p10={p10:g}"
        if "ks" in yl:
            return x_shift, 1e3 * p10, "sigma_kS_m"
        return x_shift, 1.0 * p10, f"sigma_m_p10={p10:g}"

    if prop == "rho":
        # uOhm*cm = 1e-8 Ohm*m; uOhm*m = 1e-6 Ohm*m; mOhm*cm = 1e-5 Ohm*m; mOhm*m = 1e-3 Ohm*m; Ohm*cm = 1e-2 Ohm*m
        if ("uohm" in yl or "\\mu ohm" in yl or "u\\omega" in yl) and "cm" in yl:
            return x_shift, 1e-8 * p10, "rho_uOhm_cm"
        if "uohm" in yl or "\\mu ohm" in yl or "u\\omega" in yl:
            return x_shift, 1e-6 * p10, "rho_uOhm_m"
        if ("mohm" in yl or "m\\omega" in yl) and "cm" in yl:
            return x_shift, 1e-5 * p10, "rho_mOhm_cm"
        if "mohm" in yl or "m\\omega" in yl:
            return x_shift, 1e-3 * p10, "rho_mOhm_m"
        if "cm" in yl:
            return x_shift, 1e-2 * p10, "rho_Ohm_cm"
        return x_shift, 1.0 * p10, f"rho_default_p10={p10:g}"

    return x_shift, 1.0, "fallback"


def eval_fixed(dense: list[dict], gt: list[dict], x_shift: float, y_factor: float) -> tuple[dict[str, Any], list[float]]:
    if not dense:
        icpr = score_icpr6b([], gt, "line")
        return {
            "rfv_valid": False, "icpr_6b": 0.0, "curve_nms10": 0.0,
            "gt_pts": icpr["gt_pts"], "hit2": 0, "hit5": 0, "hit10": 0,
            "sample_median_err_pct": None,
        }, []
    tr = sc_std.transform_series(dense, x_shift, y_factor)
    icpr = score_icpr6b(tr, gt, "line")
    nms10, elist = sc_std.curve_extra_metrics(tr, gt)
    med = round(100.0 * float(statistics.median(elist)), 3) if elist else None
    return {
        "rfv_valid": True,
        "icpr_6b": float(icpr["score"]),
        "curve_nms10": float(nms10),
        "gt_pts": int(icpr["gt_pts"]),
        "hit2": int(icpr["hit2"]),
        "hit5": int(icpr["hit5"]),
        "hit10": int(icpr["hit10"]),
        "sample_median_err_pct": med,
    }, elist


def summarize(rows: list[dict], errs: list[float]) -> dict[str, Any]:
    n = len(rows)
    gt_pts = sum(r["gt_pts"] for r in rows)
    h2 = sum(r["hit2"] for r in rows)
    h5 = sum(r["hit5"] for r in rows)
    h10 = sum(r["hit10"] for r in rows)
    meds = [r["sample_median_err_pct"] for r in rows if r["sample_median_err_pct"] is not None]
    return {
        "n": n,
        "rfv_pct": round(100.0 * sum(1 for r in rows if r["rfv_valid"]) / max(1, n), 2),
        "icpr_6b_pct": round(100.0 * float(np.mean([r["icpr_6b"] for r in rows])), 2),
        "curve_nms10_pct": round(100.0 * float(np.mean([r["curve_nms10"] for r in rows])), 2),
        "pt2_pct": round(100.0 * h2 / max(1, gt_pts), 2),
        "pt5_pct": round(100.0 * h5 / max(1, gt_pts), 2),
        "pt10_pct": round(100.0 * h10 / max(1, gt_pts), 2),
        "median_sample_err_pct": round(float(statistics.median(meds)), 3) if meds else None,
        "median_point_err_pct": round(100.0 * float(statistics.median(errs)), 3) if errs else None,
    }


def main() -> None:
    manifest = json.loads(sc_std.MANIFEST_PATH.read_text(encoding="utf-8"))
    pred_map = {}
    for sd in SHARDS:
        for line in (sd / "prediction_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                pred_map[rec["sample_id"]] = Path(rec["prediction_path"])

    rows_gt_si, errs_gt_si = [], []
    rows_unit_si, errs_unit_si = [], []
    rows_direct0, errs_direct0 = [], []
    by_prop_gt, by_prop_unit = {}, {}
    rules = Counter()
    factor_match = Counter()

    for s in manifest["samples"]:
        sid = s["sample_id"]
        prop = s["primary_property"]
        pg = sc_std.prop_group(prop)
        gt = sc_std.build_gt_series(s)
        pp = pred_map.get(sid)
        pred = json.loads(pp.read_text(encoding="utf-8")) if (pp and pp.is_file()) else {"views": []}
        dense, _ = _extract_f2d_series(pred, use_tabular_for_curves=False)

        # 1. GT-assisted Discrete-SI
        ev_gt, el_gt = sc_std.eval_sample_discrete_si(dense, gt, prop, strict_zero_conv=False)
        rows_gt_si.append(ev_gt); errs_gt_si.extend(el_gt)
        by_prop_gt.setdefault(pg, []).append(ev_gt)

        # 2. Strictly GT-FREE Unit-Text SI
        x_txt, y_txt = _axis_texts(pred)
        xs, yf, rule = infer_si_from_text(x_txt, y_txt, prop)
        rules[rule] += 1
        ev_u, el_u = eval_fixed(dense, gt, xs, yf)
        rows_unit_si.append(ev_u); errs_unit_si.extend(el_u)
        by_prop_unit.setdefault(pg, []).append(ev_u)

        if ev_gt.get("rfv_valid"):
            same_x = abs(xs - float(ev_gt.get("best_x_shift", 0.0))) < 1e-3
            same_y = abs(math.log10(max(1e-12, yf)) - math.log10(max(1e-12, float(ev_gt.get("best_y_factor", 1.0))))) < 0.05
            factor_match["exact_match" if (same_x and same_y) else ("x_only" if same_x else "mismatch")] += 1

        # 3. Direct-SI zero-conversion subset (ZT + kappa in K)
        if pg in ("ZT", "kappa") and s["visual_audit"]["x_unit"] == "K":
            ev_0, el_0 = eval_fixed(dense, gt, 0.0, 1.0)
            rows_direct0.append(ev_0); errs_direct0.extend(el_0)

    report = {
        "format": "tmm-w4-unit-based-si-eval.v1",
        "dataset": "te1000_easy (n=1,000, Flagship 63a194cb)",
        "gt_assisted_discrete_si": summarize(rows_gt_si, errs_gt_si),
        "gt_free_unit_text_si": summarize(rows_unit_si, errs_unit_si),
        "direct_si_zero_conv_subset": summarize(rows_direct0, errs_direct0),
        "unit_factor_agreement_vs_gt_si": dict(factor_match),
        "by_property": {
            pg: {
                "n": len(by_prop_gt[pg]),
                "gt_assisted_6b": round(100.0 * float(np.mean([r["icpr_6b"] for r in by_prop_gt[pg]])), 2),
                "gt_free_unit_6b": round(100.0 * float(np.mean([r["icpr_6b"] for r in by_prop_unit[pg]])), 2),
                "gt_assisted_pt2": round(100.0 * sum(r["hit2"] for r in by_prop_gt[pg]) / max(1, sum(r["gt_pts"] for r in by_prop_gt[pg])), 2),
                "gt_free_unit_pt2": round(100.0 * sum(r["hit2"] for r in by_prop_unit[pg]) / max(1, sum(r["gt_pts"] for r in by_prop_unit[pg])), 2),
            }
            for pg in sorted(by_prop_gt)
        },
        "top_rules_used": dict(rules.most_common(15)),
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

