#!/usr/bin/env python3
"""Stage C1: Symmetric zero-GT ICPR unnamed-series schema normalization audit across ALL models.

Evaluates on UB699 non-dev and CI2320 non-dev:
  - No-VLM 6ep (0.206B)
  - Qwen4-35B-A3B (16k budget)
  - SFT-Direct-Full (45.6k, 16k budget)

Applies the EXACT same zero-GT output-side placeholder normalization rule symmetrically to every model:
  Empty string "" or generic placeholder ("series_0", "Series 1", "Data Series 1", "unnamed...", etc.)
  -> "[unnamed data series #{idx}]" (matching ICPR CHART-Info 2022/2024 GT schema).
Reports:
  1. Verbatim Official Named 6b (raw)
  2. Symmetric Zero-GT Schema-Normalized Official Named 6b
  3. with_legend vs legend_free breakdown for both
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("<REPO_ROOT>")
sys.path.insert(0, str(ROOT / "open_sota/scr"))

from open_sota.datasets import load_gt_series, load_public_samples
from open_sota.f2d_eval_bridge import _extract_f2d_series
from open_sota.metrics import score_icpr6b, score_official_metric6b
from open_sota.parsers import parse_model_output

PLACEHOLDER_RE = re.compile(
    r"^(?:|series[\s_\-#]*\d*|data[\s_\-]*series[\s_\-#]*\d*|unnamed[\s\w#\-\[\]]*|value|values|y|data|curve[\s_\-#]*\d*|bar[\s_\-#]*\d*|line[\s_\-#]*\d*)$",
    re.IGNORECASE,
)


def normalize_unnamed_schema(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pure zero-GT, model-agnostic ICPR unnamed-series schema normalizer."""
    out = []
    unnamed_idx = 0
    for s in series:
        raw_name = str(s.get("name") or "").strip()
        if PLACEHOLDER_RE.match(raw_name):
            norm_name = f"[unnamed data series #{unnamed_idx}]"
            unnamed_idx += 1
        else:
            norm_name = raw_name
        out.append({"name": norm_name, "data": s.get("data") or []})
    return out


def load_f2d_preds(shard_dirs: list[Path]) -> dict[str, Path]:
    mp: dict[str, Path] = {}
    for bd in shard_dirs:
        mf = bd / "prediction_manifest.jsonl"
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                mp[r["sample_id"]] = Path(r["prediction_path"])
    return mp


def load_jsonl_preds(path: Path) -> dict[str, str]:
    mp: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            mp[r["sample_id"]] = str(r.get("raw_text") or "")
    return mp


def has_legend_gt(ann_path: Path) -> bool:
    doc = json.loads(ann_path.read_text(encoding="utf-8"))
    t5 = ((doc.get("task5") or {}).get("output") or {}).get("legend_pairs") or []
    return len(t5) > 0


def summarize_rows(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "unnamed_6b": round(100.0 * float(np.mean([r["u6b"] for r in rows])), 2),
        "raw_named_6b": round(100.0 * float(np.mean([r["raw_n6b"] for r in rows])), 2),
        "sym_named_6b": round(100.0 * float(np.mean([r["sym_n6b"] for r in rows])), 2),
        "gain_pp": round(100.0 * float(np.mean([r["sym_n6b"] - r["raw_n6b"] for r in rows])), 2),
    }


def main() -> None:
    MAN = ROOT / "workflower/docs/12/12/paper_results/05_scripts_and_manifests/manifests"
    W1 = ROOT / ".scratch/tmm_revision/w1_eval"
    SB = ROOT / "open_sota/output/20261220_tmm_revision_stage_b"
    OUT = ROOT / "open_sota/output/20261220_tmm_revision_stage_c/c1_legend_schema_symmetry.json"

    datasets = {
        "ub699_non_dev": {
            "root": ROOT / "database/database-open/UB-PMC 2022-v1/test",
            "dev_manifest": MAN / "ub_pmc_2022_strat100.json",
            "models": {
                "No-VLM 6ep (0.21B)": ("f2d", [W1 / f"aligned_novlm_6ep_ub799_s{k}" for k in range(3)]),
                "Qwen4-35B (16k)": ("jsonl", SB / "e2a_qwen4_16k/ub_pmc_2022_merged_16384.jsonl"),
                "SFT-Direct-Full (16k)": ("jsonl", SB / "t3_sft_direct_full/ub_pmc_2022.jsonl"),
            },
        },
        "ci2320_non_dev": {
            "root": ROOT / "database/database-open/CHART-lnfo 2024-v1/test",
            "dev_manifest": MAN / "chartinfo_2024_strat100.json",
            "models": {
                "No-VLM 6ep (0.21B)": ("f2d", [W1 / f"aligned_novlm_6ep_ci2420_s{k}" for k in range(3)]),
                "Qwen4-35B (16k)": ("jsonl", SB / "e2a_qwen4_16k/chartinfo_2024_merged_16384.jsonl"),
                "SFT-Direct-Full (16k)": ("jsonl", SB / "t3_sft_direct_full/chartinfo_2024.jsonl"),
            },
        },
    }

    report: dict[str, Any] = {"format": "tmm-stage-c1-legend-schema-symmetry.v1", "datasets": {}}
    for ds_name, cfg in datasets.items():
        dev_ids = {x["sample_id"] for x in json.loads(cfg["dev_manifest"].read_text())["datasets"][0]["inputs"]}
        _, pub_rows = load_public_samples(cfg["root"], task_filter="6b_or_7")
        non_dev_rows = [r for r in pub_rows if r["id"] not in dev_ids]
        gt_cache = {r["id"]: (load_gt_series(r["annotation"]), r["gt_class"], has_legend_gt(Path(r["annotation"]))) for r in non_dev_rows}

        ds_out: dict[str, Any] = {"n_non_dev": len(non_dev_rows), "models": {}}
        print(f"\n=== {ds_name} (n={len(non_dev_rows)}) ===")
        for mname, (kind, src) in cfg["models"].items():
            if kind == "f2d":
                fmap = load_f2d_preds(src)
            else:
                jmap = load_jsonl_preds(src)

            all_r, leg_r, free_r = [], [], []
            for r in non_dev_rows:
                sid = r["id"]
                gt_ser, gt_cls, has_leg = gt_cache[sid]
                if kind == "f2d":
                    pp = fmap.get(sid)
                    pred = json.loads(pp.read_text(encoding="utf-8")) if (pp and pp.is_file()) else {"views": [], "status": "failed"}
                    ser, _ = _extract_f2d_series(pred, use_tabular_for_curves=False)
                else:
                    ser, _ = parse_model_output(jmap.get(sid, ""), format_hint="qwen")

                u6 = float(score_icpr6b(ser, gt_ser, gt_cls)["score"])
                raw_n = float(score_official_metric6b(ser, gt_ser, gt_cls))
                sym_ser = normalize_unnamed_schema(ser)
                sym_n = float(score_official_metric6b(sym_ser, gt_ser, gt_cls))
                rec = {"u6b": u6, "raw_n6b": raw_n, "sym_n6b": sym_n}
                all_r.append(rec)
                (leg_r if has_leg else free_r).append(rec)

            msum = {
                "overall": summarize_rows(all_r),
                "with_legend": summarize_rows(leg_r),
                "legend_free": summarize_rows(free_r),
            }
            ds_out["models"][mname] = msum
            o, wl, lf = msum["overall"], msum["with_legend"], msum["legend_free"]
            print(
                f"  {mname:22s} | ALL: u6b={o['unnamed_6b']:5.2f} rawN={o['raw_named_6b']:5.2f} -> symN={o['sym_named_6b']:5.2f} ({o['gain_pp']:+5.2f})"
                f" | LEG(n={wl['n']}): {wl['raw_named_6b']:5.2f}->{wl['sym_named_6b']:5.2f}"
                f" | FREE(n={lf['n']}): {lf['raw_named_6b']:5.2f}->{lf['sym_named_6b']:5.2f} ({lf['gain_pp']:+5.2f})"
            )
        report["datasets"][ds_name] = ds_out

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
