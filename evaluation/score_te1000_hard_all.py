#!/usr/bin/env python3
"""Unified, fair, zero-fitting Discrete Textbook SI + per-panel Hungarian evaluator for database-te-hard-1000."""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "<REPO_ROOT>/workflower/.scratch")
sys.path.insert(0, "<REPO_ROOT>/open_sota/scr")
import score_te1000_all as sc
from open_sota.parsers import parse_model_output

OUT_DIR = Path("<REPO_ROOT>/open_sota/output/20261214_te1000_hard_bench")
MANIFEST_PATH = OUT_DIR / "te1000_hard_provenance_manifest.json"
F2D_V3_SHARD_DIRS = [
    Path("<REPO_ROOT>/workflower/output/20261214_te1000_hard_f2d_v3_s0"),
    Path("<REPO_ROOT>/workflower/output/20261214_te1000_hard_f2d_v3_s1"),
    Path("<REPO_ROOT>/workflower/output/20261214_te1000_hard_f2d_v3_s2"),
]
F2D_V2_SHARD_DIRS = [
    Path("<REPO_ROOT>/workflower/output/20261214_te1000_hard_f2d_s0"),
    Path("<REPO_ROOT>/workflower/output/20261214_te1000_hard_f2d_s1"),
    Path("<REPO_ROOT>/workflower/output/20261214_te1000_hard_f2d_s2"),
]


def _extract_f2d_panels(prediction: dict[str, Any]) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Extract per-view series lists from an F2D result.json plus zero-GT reliability metadata."""
    panels: list[list[dict[str, Any]]] = []
    warnings_cnt = 0
    confs: list[float] = []
    for view in prediction.get("views") or []:
        groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"name": "", "data": []})
        comps = (view.get("measurement") or {}).get("components") or []
        if not comps:
            for br in view.get("branches") or []:
                comps.extend((br.get("measurement") or {}).get("components") or [])
        for comp in comps:
            kind = comp.get("kind")
            if kind not in ("bar", "curve", "scatter"):
                continue
            warnings_cnt += len(comp.get("quality_warnings") or [])
            c_conf = (comp.get("geometry") or {}).get("confidence")
            if isinstance(c_conf, (int, float)) and math.isfinite(c_conf):
                confs.append(float(c_conf))
            key = (kind, str(comp.get("group_id") or "g0"))
            grp = groups[key]
            for row in comp.get("rows") or []:
                if row.get("legend_text") and not grp["name"]:
                    grp["name"] = str(row["legend_text"])
                if not row.get("measurement_valid") or not row.get("released", True):
                    continue
                if kind == "bar":
                    x = row.get("category") if row.get("category") is not None else row.get("numeric_category_position")
                    y = row.get("value")
                else:
                    x, y = row.get("x"), row.get("y")
                if isinstance(x, dict):
                    x = x.get("text")
                if isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isfinite(float(x)) and math.isfinite(float(y)):
                    grp["data"].append({"x": float(x), "y": float(y)})
        p_series = [{"name": g["name"], "data": g["data"]} for g in groups.values() if g["data"]]
        if p_series:
            panels.append(p_series)

    status = str(prediction.get("status") or "held")
    released = int(prediction.get("released_count") or 0)
    tier = (
        4 if (status == "complete" and warnings_cnt == 0 and released > 0)
        else 3 if (status == "complete" and released > 0)
        else 2 if (status == "partial" and released > 0)
        else 1 if released > 0
        else 0
    )
    rel_summary = prediction.get("reliability_summary")
    if isinstance(rel_summary, dict) and isinstance(rel_summary.get("confidence"), (int, float)):
        score_rank = float(rel_summary["confidence"])
        if released <= 0:
            score_rank = min(score_rank, 0.0)
    else:
        mean_conf = float(np.mean(confs)) if confs else 0.0
        score_rank = tier * 10.0 + mean_conf - 0.05 * min(warnings_cnt, 20)
    return panels, {
        "status": status,
        "released_count": released,
        "warning_count": warnings_cnt,
        "reliability_tier": tier,
        "reliability_rank": round(score_rank, 6),
    }


def _clean_series_list(raw_series: Any) -> list[dict[str, Any]]:
    out = []
    if not isinstance(raw_series, list):
        return out
    for s in raw_series:
        if not isinstance(s, dict):
            continue
        pts = []
        for pt in s.get("data") or []:
            if isinstance(pt, dict):
                xv, yv = pt.get("x"), pt.get("y")
                try:
                    xf, yf = float(xv), float(yv)
                    if math.isfinite(xf) and math.isfinite(yf):
                        pts.append({"x": xf, "y": yf})
                except Exception:
                    pass
            elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                try:
                    xf, yf = float(pt[0]), float(pt[1])
                    if math.isfinite(xf) and math.isfinite(yf):
                        pts.append({"x": xf, "y": yf})
                except Exception:
                    pass
        if pts:
            out.append({"name": str(s.get("name") or ""), "data": pts})
    return out


def _salvage_truncated_json(text: str) -> Any | None:
    """Attempt lossless suffix-closure recovery if a 4096-token JSON response got truncated mid-stream."""
    s = text.strip()
    m = re.search(r"\{[\s\S]*", s)
    if not m:
        return None
    frag = m.group(0)
    try:
        return json.loads(frag)
    except Exception:
        pass
    # Trim back to last complete object '}' or complete pair and close open brackets/braces
    for cut_pat in (r"\}\s*,?\s*$", r"\}\s*\]\s*,?\s*$"):
        idx = frag.rfind("}")
        while idx > 20:
            sub = frag[: idx + 1]
            # Strip trailing comma
            sub = re.sub(r",\s*$", "", sub)
            stack = []
            in_str = False
            esc = False
            for ch in sub:
                if esc:
                    esc = False
                    continue
                if ch == "\\":
                    esc = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch in "{[":
                    stack.append("}" if ch == "{" else "]")
                elif ch in "}]" and stack and stack[-1] == ch:
                    stack.pop()
            if not in_str:
                candidate = sub + "".join(reversed(stack))
                try:
                    return json.loads(candidate)
                except Exception:
                    pass
            idx = frag.rfind("}", 0, idx)
    return None


def _parse_external_panels(raw_text: str, format_hint: str) -> tuple[list[list[dict[str, Any]]], bool]:
    """Parse external model output into list of panels (each panel = list of series) + truncated flag."""
    if not raw_text or not raw_text.strip():
        return [], False
    if format_hint in ("qwen_multipanel", "qwen"):
        # Try clean parse first, then salvage truncated JSON
        s = raw_text.strip()
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        obj = None
        truncated = False
        try:
            m = re.search(r"\{[\s\S]*\}", s)
            if m:
                obj = json.loads(m.group(0))
        except Exception:
            obj = None
        if obj is None:
            obj = _salvage_truncated_json(s)
            if obj is not None:
                truncated = True
        if isinstance(obj, dict):
            if isinstance(obj.get("panels"), list):
                panels = []
                for p in obj["panels"]:
                    if isinstance(p, dict):
                        sl = _clean_series_list(p.get("series"))
                        if sl:
                            panels.append(sl)
                if panels:
                    return panels, truncated
            if isinstance(obj.get("series"), list):
                sl = _clean_series_list(obj["series"])
                if sl:
                    return [sl], truncated
        # Final fallback to open_sota parser
        ser, _ = parse_model_output(raw_text, format_hint="qwen")
        return ([ser] if ser else []), truncated

    ser, _ = parse_model_output(raw_text, format_hint=format_hint)
    return ([ser] if ser else []), False


def _gt_panel_series(panel: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    curves = panel["curves"]
    prop = curves[0].get("prop_code") or curves[0].get("prop_y") or "ZT"
    gt = []
    for idx, c in enumerate(curves):
        gt.append({
            "name": str(c.get("composition") or f"gt_{idx}"),
            "data": [{"x": float(x), "y": float(y)} for x, y in zip(c["x"], c["y"])],
        })
    return gt, str(prop)


def eval_figure_multipanel(
    pred_panels: list[list[dict[str, Any]]],
    sample: dict[str, Any],
    *,
    strict_zero_conv: bool = False,
) -> tuple[dict[str, Any], list[float]]:
    gt_panels = sample["gt_panels"]
    n_gt_p = len(gt_panels)
    clean_p = int(sample.get("clean_panel_count") or n_gt_p)
    n_pred_p = len(pred_panels)
    total_gt_pts = sum(p["n_points"] for p in gt_panels)
    total_gt_curves = sum(p["n_curves"] for p in gt_panels)
    total_pred_curves = sum(len(p) for p in pred_panels)

    # Extra-panel penalty ONLY beyond clean_panel_count (so 1-GT clean inset with 2 visual panels is not penalized!)
    extra_p = max(0, n_pred_p - clean_p)
    denom_p = n_gt_p + extra_p

    if n_pred_p == 0:
        return {
            "rfv_valid": False,
            "icpr_6b": 0.0,
            "curve_nms10": 0.0,
            "gt_pts": total_gt_pts,
            "hit2": 0,
            "hit5": 0,
            "hit10": 0,
            "sample_median_err_pct": None,
            "n_gt_panels": n_gt_p,
            "clean_panel_count": clean_p,
            "n_pred_panels": 0,
            "exact_panel_count": False,
            "n_gt_series": total_gt_curves,
            "n_pred_series": 0,
            "series_count_err": total_gt_curves,
        }, []

    # Build (n_pred_p x n_gt_p) score matrix via Discrete Textbook SI evaluator
    mat_6b = np.zeros((n_pred_p, n_gt_p), dtype=np.float64)
    pair_res: dict[tuple[int, int], tuple[dict[str, Any], list[float]]] = {}
    for i, pp in enumerate(pred_panels):
        for j, gp in enumerate(gt_panels):
            gt_ser, prop = _gt_panel_series(gp)
            ev, elist = sc.eval_sample_discrete_si(pp, gt_ser, prop, strict_zero_conv=strict_zero_conv)
            mat_6b[i, j] = ev["icpr_6b"]
            pair_res[(i, j)] = (ev, elist)

    r_ind, c_ind = linear_sum_assignment(-mat_6b)
    sum_6b, sum_nms = 0.0, 0.0
    h2, h5, h10 = 0, 0, 0
    all_errs: list[float] = []
    for i, j in zip(r_ind, c_ind):
        ev, elist = pair_res[(int(i), int(j))]
        sum_6b += ev["icpr_6b"]
        sum_nms += ev["curve_nms10"]
        h2 += ev["hit2"]
        h5 += ev["hit5"]
        h10 += ev["hit10"]
        all_errs.extend(elist)

    med_err = round(100.0 * float(statistics.median(all_errs)), 3) if all_errs else None
    return {
        "rfv_valid": True,
        "icpr_6b": round(sum_6b / max(1, denom_p), 6),
        "curve_nms10": round(sum_nms / max(1, denom_p), 6),
        "gt_pts": total_gt_pts,
        "hit2": h2,
        "hit5": h5,
        "hit10": h10,
        "sample_median_err_pct": med_err,
        "n_gt_panels": n_gt_p,
        "clean_panel_count": clean_p,
        "n_pred_panels": n_pred_p,
        "exact_panel_count": bool(n_pred_p == clean_p),
        "n_gt_series": total_gt_curves,
        "n_pred_series": total_pred_curves,
        "series_count_err": abs(total_pred_curves - total_gt_curves),
    }, all_errs


def aggregate(rows: list[dict[str, Any]], errs: list[float] | None = None) -> dict[str, Any]:
    base = sc.aggregate(rows, errs)
    if rows:
        base["exact_panel_count_pct"] = round(100.0 * sum(1 for r in rows if r.get("exact_panel_count")) / len(rows), 2)
        base["truncated_pct"] = round(100.0 * sum(1 for r in rows if r.get("truncated")) / len(rows), 2)
    return base


def evaluate_f2d(samples: list[dict[str, Any]], shard_dirs: list[Path], model_key: str, display_name: str) -> dict[str, Any]:
    pred_map: dict[str, tuple[Path, float]] = {}
    for bd in shard_dirs:
        mf = bd / "prediction_manifest.jsonl"
        for l in mf.open(encoding="utf-8"):
            if l.strip():
                rec = json.loads(l)
                pred_map[rec["sample_id"]] = (Path(rec["prediction_path"]), float(rec.get("elapsed_seconds") or 0.0) * 1000.0)

    rows_all, errs_all = [], []
    errs_rel, errs_comp = [], []
    by_st: dict[str, list[dict]] = defaultdict(list)
    by_st_errs: dict[str, list[float]] = defaultdict(list)
    by_st_rel: dict[str, list[dict]] = defaultdict(list)
    by_st_comp: dict[str, list[dict]] = defaultdict(list)
    by_sub: dict[str, list[dict]] = defaultdict(list)
    by_sub_errs: dict[str, list[float]] = defaultdict(list)
    status_counts: dict[str, int] = defaultdict(int)

    for s in samples:
        sid = s["sample_id"]
        pp, lat_ms = pred_map[sid]
        pred = json.loads(pp.read_text(encoding="utf-8")) if pp.is_file() else {"views": [], "status": "failed"}
        panels, meta = _extract_f2d_panels(pred)
        status_counts[meta["status"]] += 1
        ev, elist = eval_figure_multipanel(panels, s, strict_zero_conv=False)
        ev.update({
            "sample_id": sid,
            "stratum": s["stratum"],
            "sub_stratum": s["sub_stratum"],
            "latency_ms": round(lat_ms, 1),
            "truncated": False,
            **meta,
        })
        rows_all.append(ev)
        errs_all.extend(elist)
        if meta["reliability_tier"] >= 1:
            errs_rel.extend(elist)
            by_st_rel[s["stratum"]].append(ev)
        if meta["reliability_tier"] >= 3:
            errs_comp.extend(elist)
            by_st_comp[s["stratum"]].append(ev)
        by_st[s["stratum"]].append(ev)
        by_st_errs[s["stratum"]].extend(elist)
        by_sub[s["sub_stratum"]].append(ev)
        by_sub_errs[s["sub_stratum"]].extend(elist)

    rel_rows = [r for r in rows_all if r["reliability_tier"] >= 1]
    comp_rows = [r for r in rows_all if r["reliability_tier"] >= 3]
    return {
        "model_key": model_key,
        "display_name": display_name,
        "status_counts": dict(status_counts),
        "overall": aggregate(rows_all, errs_all),
        "released": aggregate(rel_rows, errs_rel),
        "complete": aggregate(comp_rows, errs_comp),
        "risk_coverage_all": sc.compute_risk_coverage(rows_all),
        "by_stratum": {k: aggregate(v, by_st_errs[k]) for k, v in sorted(by_st.items())},
        "by_stratum_released": {k: aggregate(by_st_rel[k]) for k in sorted(by_st.keys())},
        "by_stratum_complete": {k: aggregate(by_st_comp[k]) for k in sorted(by_st.keys())},
        "by_sub_stratum": {k: aggregate(v, by_sub_errs[k]) for k, v in sorted(by_sub.items())},
        "per_sample": rows_all,
    }


def evaluate_external(model_key: str, display_name: str, pred_path: Path, samples: list[dict[str, Any]]) -> dict[str, Any]:
    doc = json.loads(pred_path.read_text(encoding="utf-8"))
    fmt = doc.get("format_hint") or model_key
    by_id = {p["sample_id"]: p for p in doc["predictions"]}
    rows_all, errs_all = [], []
    by_st: dict[str, list[dict]] = defaultdict(list)
    by_st_errs: dict[str, list[float]] = defaultdict(list)

    for s in samples:
        sid = s["sample_id"]
        rec = by_id[sid]
        panels, trunc = _parse_external_panels(rec.get("raw_text") or "", fmt)
        ev, elist = eval_figure_multipanel(panels, s, strict_zero_conv=False)
        ev.update({
            "sample_id": sid,
            "stratum": s["stratum"],
            "sub_stratum": s["sub_stratum"],
            "latency_ms": round(float(rec.get("latency_ms") or 0.0), 1),
            "truncated": trunc,
        })
        rows_all.append(ev)
        errs_all.extend(elist)
        by_st[s["stratum"]].append(ev)
        by_st_errs[s["stratum"]].extend(elist)

    return {
        "model_key": model_key,
        "display_name": display_name,
        "overall": aggregate(rows_all, errs_all),
        "by_stratum": {k: aggregate(v, by_st_errs[k]) for k, v in sorted(by_st.items())},
        "per_sample": rows_all,
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    print(f"Scoring database-te-hard-1000 ({len(samples)} charts, {manifest['unique_dois']} DOIs, {manifest['total_gt_panels']} GT panels, {manifest['total_points']} pts)...")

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
    if all((bd / "prediction_manifest.jsonl").is_file() for bd in F2D_V3_SHARD_DIRS):
        results["f2d_originpro_ft_v3_lora8b"] = evaluate_f2d(
            samples, F2D_V3_SHARD_DIRS, "f2d_originpro_ft_v3_lora8b", "F2D (ISeg FT-v3 + P0-P2 + LoRA-8B)"
        )
    if all((bd / "prediction_manifest.jsonl").is_file() for bd in F2D_V2_SHARD_DIRS):
        results["f2d_originpro_ft_v2_lora8b"] = evaluate_f2d(
            samples, F2D_V2_SHARD_DIRS, "f2d_originpro_ft_v2_lora8b", "F2D Pre-Fix (ISeg FT-v2 + LoRA-8B)"
        )
    for mk, dn, pp in models_spec:
        if pp.is_file():
            results[mk] = evaluate_external(mk, dn, pp, samples)
            print(f"  Scored {dn}")
        else:
            print(f"  [SKIP] Missing {pp}")

    summary_only = {
        "format": "f2d-database-te-hard-1000-eval.v1",
        "dataset": {k: v for k, v in manifest.items() if k != "samples"},
        "models": {mk: {k: v for k, v in res.items() if k != "per_sample"} for mk, res in results.items()},
    }
    (OUT_DIR / "te1000_hard_master_eval.json").write_text(json.dumps(summary_only, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "te1000_hard_per_sample_eval.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")

    hdr = f"{'Model':<44} | {'RFV%':>6} | {'Pan%':>5} | {'6b%':>6} | {'NMS10%':>6} | {'pt@2%':>6} | {'pt@5%':>6} | {'MedErr%':>7} | {'MAE':>5} | {'Lat(s)':>6}"
    print("\n=== FULL database-te-hard-1000 (n=1,000, 1,413 GT panels, 140,190 pts) ===")
    print(hdr)
    print("-" * len(hdr))
    def prow(name, o):
        me = f"{o['median_pt_err_pct']:7.3f}" if o.get("median_pt_err_pct") is not None else "    N/A"
        print(f"{name:<44} | {o['rfv_pct']:6.2f} | {o.get('exact_panel_count_pct',0):5.1f} | {o['icpr_6b_pct']:6.2f} | {o['curve_nms10_pct']:6.2f} | {o['pt2_pct']:6.2f} | {o['pt5_pct']:6.2f} | {me} | {o['series_count_mae']:5.3f} | {o['mean_latency_ms']/1000:6.2f}")

    for mk, res in results.items():
        prow(res["display_name"], res["overall"])
        if mk in ("f2d_originpro_ft_v3_lora8b", "f2d_originpro_ft_v2_lora8b"):
            print(f"     statuses={res['status_counts']} | AURC={res['risk_coverage_all']['aurc']:.4f}")
            prow(f"  └─ F2D Released (n={res['released']['n']})", res["released"])
            prow(f"  └─ F2D Complete (n={res['complete']['n']})", res["complete"])

    print("\n=== BY STRATUM (ICPR-6b% / pt@2%) ===")
    shdr = f"{'Model':<42} | {'S1 Subplot(300)':>16} | {'S2 Inset(150)':>16} | {'S3 Many>=6(300)':>16} | {'S4 Dense(250)':>16}"
    print(shdr)
    print("-" * len(shdr))
    for mk, res in results.items():
        bs = res["by_stratum"]
        vals = [f"{bs[k]['icpr_6b_pct']:5.2f} / {bs[k]['pt2_pct']:5.2f}" for k in ("S1_subplot_multi", "S2_inset_nested", "S3_single_many_curves", "S4_single_dense_pts")]
        print(f"{res['display_name']:<42} | {vals[0]:>16} | {vals[1]:>16} | {vals[2]:>16} | {vals[3]:>16}")


if __name__ == "__main__":
    main()
