"""Host VLM protocol for reading printed numeric data labels on bars (value-label-first).

CV measurement remains strictly raw-RGB-free: this Host module crops local bar tiles
using only ISeg-derived bar geometry, asks the VLM to transcribe any printed numeric
value directly annotating each highlighted bar, and passes transcribed numbers to
measurement so printed bar values take priority over geometric pixel-height inversion
while unlabeled bars fall back seamlessly to calibrated geometry.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from scr.cv_measure.calibration.numeric import number
from .io import save_json, sha256

_THOUSANDS_RE = re.compile(r'^([+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?)\s*(%|k|M|B)?$')
_EURO_DECIMAL_RE = re.compile(r'^([+-]?\d+),(\d+)\s*(%|k|M|B)?$')
_MAX_BARS_PER_SHEET = 16
_MAX_TOTAL_BARS = 64


def parse_bar_number(raw) -> float | None:
    """Parse a transcribed printed bar value (supporting %, k/M/B, minus signs, thousands & decimal commas)."""
    if not isinstance(raw, str):
        return None
    text = raw.replace('\u00a0', ' ').replace('\u2009', ' ').replace('\u202f', ' ').strip()
    if not text:
        return None
    m = _THOUSANDS_RE.fullmatch(text)
    if m:
        text = m.group(1).replace(',', '') + (m.group(2) or '')
    else:
        em = _EURO_DECIMAL_RE.fullmatch(text)
        if em:
            int_part, frac_part, suffix = em.group(1), em.group(2), em.group(3) or ''
            # Treat "0,178" or 1-2 decimal digits ("12,5", "0,22") as European decimal comma.
            if int_part in ('0', '-0', '+0') or len(frac_part) != 3:
                text = f"{int_part}.{frac_part}{suffix}"
    val = number(text)
    if val is None or not math.isfinite(val):
        return None
    return float(val)


def _adaptive_bar_crop(tgt: dict, w: int, h: int) -> list[int]:
    """Compute a context crop covering both the bar body/interior and exterior space beyond its free tip."""
    ori = tgt["orientation"]
    tx, ty = tgt["tip_xy"]
    bx, by = tgt["base_xy"]
    bbox = tgt.get("bbox")
    if bbox is not None and len(bbox) == 4:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    else:
        x0, x1 = min(tx, bx) - 6.0, max(tx, bx) + 6.0
        y0, y1 = min(ty, by) - 6.0, max(ty, by) + 6.0

    if ori == "vertical":
        # Cover full bar height up to 96 px from the tip (captures both interior and above/below tip labels).
        grow_up = ty <= by
        if grow_up:
            top = ty - 48.0
            bottom = min(y1 + 12.0, ty + 84.0)
        else:
            top = max(y0 - 12.0, ty - 84.0)
            bottom = ty + 48.0
        half_w = max(28.0, 0.5 * (x1 - x0) + 14.0)
        cx = 0.5 * (x0 + x1)
        left, right = cx - half_w, cx + half_w
    else:
        grow_right = tx >= bx
        if grow_right:
            left = max(x0 - 12.0, tx - 96.0)
            right = tx + 72.0
        else:
            left = tx - 72.0
            right = min(x1 + 12.0, tx + 96.0)
        half_h = max(22.0, 0.5 * (y1 - y0) + 10.0)
        cy = 0.5 * (y0 + y1)
        top, bottom = cy - half_h, cy + half_h

    il = max(0, int(math.floor(left)))
    it = max(0, int(math.floor(top)))
    ir = min(w, int(math.ceil(right)))
    ib = min(h, int(math.ceil(bottom)))
    if ir <= il:
        ir = min(w, il + 1)
    if ib <= it:
        ib = min(h, it + 1)
    return [il, it, ir, ib]


def _bar_tip_sheet(image_path: Path, bar_targets: list[dict], destination: Path) -> list[list[int]]:
    """Render a numbered contact sheet highlighting each target bar and its local value-label zone."""
    with Image.open(image_path) as im:
        raw = im.convert("RGB")
    w, h = raw.size
    boxes = [_adaptive_bar_crop(tgt, w, h) for tgt in bar_targets]
    max_cw = max((b[2] - b[0] for b in boxes), default=96)
    max_ch = max((b[3] - b[1] for b in boxes), default=64)
    # Keep tiles uniform inside the sheet while capping runaway sizes on huge canvases.
    slot_w = min(220, max(96, max_cw))
    slot_h = min(180, max(64, max_ch))
    tile_w, tile_h = slot_w + 8, slot_h + 22
    cols = max(1, min(4, len(bar_targets)))
    rows_n = max(1, (len(bar_targets) + cols - 1) // cols)
    sheet = Image.new("RGB", (tile_w * cols, tile_h * rows_n), "#e8eef0")
    draw = ImageDraw.Draw(sheet)

    for idx, (tgt, box) in enumerate(zip(bar_targets, boxes)):
        left, top, right, bottom = box
        patch = raw.crop((left, top, right, bottom))
        pw, ph = patch.size
        scale = min(1.0, slot_w / max(1, pw), slot_h / max(1, ph))
        if scale < 1.0:
            nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
            patch = patch.resize((nw, nh), Image.Resampling.LANCZOS)
        mark = ImageDraw.Draw(patch)
        bbox = tgt.get("bbox")
        if bbox is not None and len(bbox) == 4:
            rx0 = int(round((float(bbox[0]) - left) * scale))
            ry0 = int(round((float(bbox[1]) - top) * scale))
            rx1 = int(round((float(bbox[2]) - left) * scale))
            ry1 = int(round((float(bbox[3]) - top) * scale))
            mark.rectangle((rx0, ry0, rx1, ry1), outline="#c80051", width=1)
        tx, ty = tgt["tip_xy"]
        cx = int(round((tx - left) * scale))
        cy = int(round((ty - top) * scale))
        mark.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline="#c80051", width=2)

        ox, oy = (idx % cols) * tile_w, (idx // cols) * tile_h
        draw.text((ox + 4, oy + 2), tgt["key"], fill="#14191b")
        sheet.paste(patch, (ox + 4, oy + 18))

    # Upscale compact sheets for razor-sharp small-font reading while respecting VLM max_pixels.
    if sheet.width * sheet.height <= 420_000:
        sheet = sheet.resize((sheet.width * 2, sheet.height * 2), Image.Resampling.LANCZOS)
    sheet.save(destination)
    return boxes


def _is_tile_index_hallucination(bar_targets: list[dict], overrides: dict[str, dict]) -> bool:
    """Detect when a VLM copies tile indices (0,1,2... or 1,2,3...) instead of printed bar values."""
    ordered = [overrides[t["child_id"]] for t in bar_targets if t["child_id"] in overrides]
    if len(ordered) < 3:
        return False
    vals = [float(o["value"]) for o in ordered]
    n = len(vals)
    is_zero_seq = all(abs(v - i) < 1e-6 for i, v in enumerate(vals))
    is_one_seq = all(abs(v - (i + 1)) < 1e-6 for i, v in enumerate(vals))
    if not (is_zero_seq or is_one_seq):
        return False
    spans = np.asarray([float(o.get("span_px", 0.0)) for o in ordered], dtype=np.float64)
    v_arr = np.asarray(vals, dtype=np.float64)
    if float(np.std(spans)) < 1e-6:
        return True
    corr = float(np.corrcoef(v_arr, spans)[0, 1])
    return (not math.isfinite(corr)) or corr < 0.90


def verify_bar_tip_readings(
    bar_targets: list[dict],
    readings: dict[str, dict],
) -> tuple[dict[str, dict], dict]:
    """Parse VLM-transcribed printed numeric bar values directly (with tile-index hallucination guard)."""
    overrides: dict[str, dict] = {}
    for tgt in bar_targets:
        key = tgt["key"]
        rec = readings.get(key) or {}
        if rec.get("has_label") is False:
            continue
        conf = rec.get("confidence")
        if conf not in ("high", "medium"):
            continue
        val = parse_bar_number(rec.get("text"))
        if val is None:
            continue
        overrides[tgt["child_id"]] = {
            "value": val,
            "text": str(rec["text"]).strip(),
            "confidence": conf,
            "span_px": float(tgt.get("span_px", 0.0)),
        }

    if overrides and _is_tile_index_hallucination(bar_targets, overrides):
        receipt = {
            "method": "vlm_bar_value_label_first.v2",
            "total_bars": len(bar_targets),
            "readable_bars": 0,
            "coverage": 0.0,
            "accepted": False,
            "reason": "rejected_tile_index_sequence_hallucination",
        }
        return {}, receipt

    coverage = len(overrides) / max(1, len(bar_targets))
    receipt = {
        "method": "vlm_bar_value_label_first.v2",
        "total_bars": len(bar_targets),
        "readable_bars": len(overrides),
        "coverage": round(coverage, 4),
        "accepted": bool(overrides),
        "reason": None if overrides else "no_printed_bar_values_observed",
    }
    return overrides, receipt


def _collect_bar_targets(geometry: dict) -> list[dict]:
    """Build ordered bar reading targets from ISeg geometry alone (supports vertical, horizontal, negative bars)."""
    bar_children = []
    for inst in geometry.get("instances") or []:
        if inst.get("kind") != "bar":
            continue
        for ch in inst.get("children") or []:
            ori = (ch.get("orientation_evidence") or {}).get("orientation")
            ea, eb = ch.get("end_a"), ch.get("end_b")
            if ori in ("vertical", "horizontal") and ea is not None and eb is not None:
                bar_children.append((ori, ch))
    if not bar_children:
        return []

    vert_count = sum(1 for ori, _ in bar_children if ori == "vertical")
    dom_ori = "vertical" if vert_count >= len(bar_children) / 2 else "horizontal"
    same_ori = [ch for ori, ch in bar_children if ori == dom_ori]
    if not same_ori:
        return []

    # Estimate shared baseline coordinate across bars to orient negative/diverging bars accurately.
    val_dim = 1 if dom_ori == "vertical" else 0
    end_coords = []
    for ch in same_ori:
        end_coords.append(float(ch["end_a"][val_dim]))
        end_coords.append(float(ch["end_b"][val_dim]))
    # Most bars share one baseline end (bottom for vertical, left for horizontal); detect cluster mode.
    default_base_hi = (dom_ori == "vertical")  # larger y = bottom; smaller x = left
    near_default = [
        max(float(ch["end_a"][val_dim]), float(ch["end_b"][val_dim])) if default_base_hi
        else min(float(ch["end_a"][val_dim]), float(ch["end_b"][val_dim]))
        for ch in same_ori
    ]
    baseline_est = float(np.median(near_default)) if len(near_default) >= 2 else None

    targets = []
    for ch in same_ori[:_MAX_TOTAL_BARS]:
        ea, eb = ch["end_a"], ch["end_b"]
        pa, pb = float(ea[val_dim]), float(eb[val_dim])
        span = abs(pa - pb)
        if span < 1.5:
            continue
        if baseline_est is not None and len(same_ori) >= 2:
            # The end closer to the shared baseline is the base; the farther end is the free tip.
            if abs(pa - baseline_est) <= abs(pb - baseline_est):
                base, tip = ea, eb
            else:
                base, tip = eb, ea
        elif dom_ori == "vertical":
            tip, base = (ea, eb) if pa <= pb else (eb, ea)
        else:
            tip, base = (ea, eb) if pa >= pb else (eb, ea)
        targets.append({
            "key": f"bar_{len(targets)}",
            "child_id": ch["child_id"],
            "orientation": dom_ori,
            "tip_xy": [float(tip[0]), float(tip[1])],
            "base_xy": [float(base[0]), float(base[1])],
            "bbox": ch.get("bbox"),
            "span_px": float(span),
        })
    return targets


def observe_bar_tip_values(
    vlm,
    image_path: Path,
    geometry: dict,
    coordinate: dict | None,
    folder: Path,
    *,
    max_vlm_workers: int = 1,
) -> tuple[dict[str, dict], dict | None]:
    """Read printed numeric values on bar charts via VLM whenever bar instances are present."""
    targets = _collect_bar_targets(geometry)
    if not targets:
        return {}, None

    folder = Path(folder)
    presence = None
    if hasattr(vlm, "detect_bar_value_labels"):
        try:
            presence = vlm.detect_bar_value_labels(Path(image_path))
        except Exception as exc:
            receipt = {
                "method": "vlm_bar_value_label_first.v2",
                "total_bars": len(targets),
                "readable_bars": 0,
                "coverage": 0.0,
                "accepted": False,
                "reason": f"presence_check_error: {exc}",
            }
            save_json(folder / "bar_tip_values.json", receipt)
            return {}, receipt
        has_labels = bool((presence or {}).get("has_bar_value_labels"))
        matches_axis = (presence or {}).get("labels_match_value_axis")
        sample_vals = (presence or {}).get("sample_values") or []
        valid_samples = [v for v in sample_vals if parse_bar_number(v) is not None]
        if not has_labels or not valid_samples:
            receipt = {
                "method": "vlm_bar_value_label_first.v2",
                "total_bars": len(targets),
                "readable_bars": 0,
                "coverage": 0.0,
                "accepted": False,
                "reason": "no_bar_value_labels_on_chart",
                "presence": presence,
            }
            save_json(folder / "bar_tip_values.json", receipt)
            return {}, receipt
        if matches_axis is False:
            receipt = {
                "method": "vlm_bar_value_label_first.v2",
                "total_bars": len(targets),
                "readable_bars": 0,
                "coverage": 0.0,
                "accepted": False,
                "reason": "bar_labels_auxiliary_or_axis_mismatch",
                "presence": presence,
            }
            save_json(folder / "bar_tip_values.json", receipt)
            return {}, receipt

    chunks = [targets[i : i + _MAX_BARS_PER_SHEET] for i in range(0, len(targets), _MAX_BARS_PER_SHEET)]

    def _run_chunk(chunk_idx: int, chunk_targets: list[dict]) -> tuple[dict, dict]:
        suffix = "" if len(chunks) == 1 else f"-{chunk_idx}"
        sheet_path = folder / f"bar-tip-sheet{suffix}.png"
        boxes = _bar_tip_sheet(Path(image_path), chunk_targets, sheet_path)
        keys = [t["key"] for t in chunk_targets]
        readings = vlm.read_bar_tip_values(sheet_path, keys)
        meta = {"sheet": sheet_path.name, "sheet_sha256": sha256(sheet_path), "crop_boxes": boxes}
        return readings, meta

    all_readings: dict[str, dict] = {}
    sheet_metas: list[dict] = []
    try:
        if max_vlm_workers > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_vlm_workers, len(chunks))) as pool:
                futs = [pool.submit(_run_chunk, i, ch) for i, ch in enumerate(chunks)]
                for fut in futs:
                    rds, meta = fut.result()
                    all_readings.update(rds)
                    sheet_metas.append(meta)
        else:
            for i, ch in enumerate(chunks):
                rds, meta = _run_chunk(i, ch)
                all_readings.update(rds)
                sheet_metas.append(meta)
    except Exception as exc:
        receipt = {"method": "vlm_bar_value_label_first.v2", "accepted": False, "reason": f"vlm_error: {exc}"}
        save_json(folder / "bar_tip_values.json", receipt)
        return {}, receipt

    overrides, receipt = verify_bar_tip_readings(targets, all_readings)
    receipt.update(presence=presence, sheets=sheet_metas, raw_readings=all_readings)
    save_json(folder / "bar_tip_values.json", receipt)
    return overrides, receipt
