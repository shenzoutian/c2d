"""Real PMC paper chart dataset (CHART-UB-PMC-merged-train-v1) with paper-grouped stratified split."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .canvas import model_canvas

PMC_CLASSES = ("horizontal bar", "line", "scatter", "scatter-line", "vertical bar")
DEFAULT_VAL_SIZE = 1000
DEFAULT_SPLIT_SEED = "iseg-route-c-pmc-val-v1"


def paper_group_id(sample_id: str) -> str:
    """Group multi-panel figures from the same PMC paper together to prevent paper leakage."""
    return sample_id.split("___", 1)[0]


def _proportional_quotas(counts: Counter, total_target: int) -> dict[str, int]:
    total = sum(counts.values())
    if total_target < 0 or total_target > total:
        raise ValueError(f"Invalid val_size {total_target} for dataset of size {total}")
    exact = {k: counts[k] * total_target / total for k in sorted(counts)}
    quotas = {k: int(v) for k, v in exact.items()}
    remainder = total_target - sum(quotas.values())
    for k in sorted(counts, key=lambda name: (-(exact[name] - quotas[name]), name))[:remainder]:
        quotas[k] += 1
    return quotas


def build_stratified_pmc_split(
    manifest_path: Path,
    *,
    val_size: int = DEFAULT_VAL_SIZE,
    seed: str = DEFAULT_SPLIT_SEED,
) -> dict:
    """Partition deduplicated PMC training samples into train and val_internal with zero paper overlap."""
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    manifest_sha = sha256(raw).hexdigest()
    samples = json.loads(raw)["samples"]
    class_totals = Counter(row["gt_class"] for row in samples)
    quotas = _proportional_quotas(class_totals, val_size)

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in samples:
        groups[paper_group_id(row["id"])].append(row)

    # Sort deterministically by hash(seed:group_id), preferring smaller groups last only when filling exact remainders.
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: sha256(f"{seed}:{item[0]}".encode()).hexdigest(),
    )

    val_groups: set[str] = set()
    val_counts: Counter = Counter()
    val_total = 0

    # Pass 1: assign whole paper groups whose class counts stay within remaining class quotas.
    for gid, rows in ordered_groups:
        if val_total >= val_size:
            break
        if val_total + len(rows) > val_size:
            continue
        group_classes = Counter(r["gt_class"] for r in rows)
        if all(val_counts[c] + n <= quotas[c] for c, n in group_classes.items()):
            val_groups.add(gid)
            val_counts.update(group_classes)
            val_total += len(rows)

    # Pass 2: if multi-panel group granularity left a small residual, fill with single-sample groups first.
    if val_total < val_size:
        remaining = [
            (gid, rows) for gid, rows in ordered_groups
            if gid not in val_groups and val_total + len(rows) <= val_size
        ]
        remaining.sort(key=lambda item: (len(item[1]), sha256(f"{seed}:fill:{item[0]}".encode()).hexdigest()))
        for gid, rows in remaining:
            if val_total >= val_size:
                break
            if val_total + len(rows) > val_size:
                continue
            # Prefer groups that reduce remaining class deficit.
            group_classes = Counter(r["gt_class"] for r in rows)
            if any(val_counts[c] < quotas[c] for c in group_classes) or len(rows) == 1:
                val_groups.add(gid)
                val_counts.update(group_classes)
                val_total += len(rows)

    train_rows, val_rows = [], []
    for row in samples:
        if paper_group_id(row["id"]) in val_groups:
            val_rows.append(row)
        else:
            train_rows.append(row)

    train_gids = {paper_group_id(r["id"]) for r in train_rows}
    val_gids = {paper_group_id(r["id"]) for r in val_rows}
    if train_gids & val_gids:
        raise RuntimeError("Paper-group overlap detected between train and val_internal")
    if len(val_rows) != val_size:
        raise RuntimeError(f"Expected exactly {val_size} validation samples, got {len(val_rows)}")

    return {
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "total": len(samples),
        "val_size": len(val_rows),
        "train_size": len(train_rows),
        "val_quotas": quotas,
        "val_class_counts": dict(Counter(r["gt_class"] for r in val_rows)),
        "train_class_counts": dict(Counter(r["gt_class"] for r in train_rows)),
        "train_paper_groups": len(train_gids),
        "val_paper_groups": len(val_gids),
        "train": train_rows,
        "val_internal": val_rows,
    }


def verify_no_test_overlap(train_manifest: Path, test_manifests: list[Path]) -> dict[str, int]:
    """Check that no sample ID in train_manifest appears in any public test manifest."""
    train_ids = {row["id"] for row in json.loads(Path(train_manifest).read_text())["samples"]}
    overlaps = {}
    for path in test_manifests:
        path = Path(path)
        data = json.loads(path.read_text())
        samples = data.get("samples", {})
        test_ids = set(samples.keys()) if isinstance(samples, dict) else {r["id"] for r in samples}
        overlaps[str(path)] = len(train_ids & test_ids)
    return overlaps


def _polygon_to_xyxy(poly: dict, sx: float, sy: float, w: int, h: int) -> list[float] | None:
    xs = [float(poly[k]) * sx for k in ("x0", "x1", "x2", "x3") if k in poly]
    ys = [float(poly[k]) * sy for k in ("y0", "y1", "y2", "y3") if k in poly]
    if not xs or not ys:
        return None
    x0, x1 = max(0.0, min(xs)), min(float(w), max(xs))
    y0, y1 = max(0.0, min(ys)), min(float(h), max(ys))
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def _bb_to_xyxy(bb: dict, sx: float, sy: float, w: int, h: int) -> list[float] | None:
    if not isinstance(bb, dict):
        return None
    x0 = float(bb.get("x0", 0.0)) * sx
    y0 = float(bb.get("y0", 0.0)) * sy
    bw = float(bb.get("width", 0.0)) * sx
    bh = float(bb.get("height", 0.0)) * sy
    if bw <= 0 or bh <= 0:
        return None
    x1, y1 = min(float(w), x0 + bw), min(float(h), y0 + bh)
    x0, y0 = max(0.0, x0), max(0.0, y0)
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def parse_pmc_annotation(
    annotation: dict,
    orig_size: tuple[int, int],
    target_size: tuple[int, int],
    *,
    gt_class: str,
) -> dict:
    """Parse Task 2/4/5/6 real-paper annotations into Route-C model_canvas coordinates."""
    w0, h0 = orig_size
    h, w = target_size
    sx, sy = w / max(1, w0), h / max(1, h0)

    if gt_class in ("horizontal bar", "vertical bar"):
        family, has_markers = "bar", False
    elif gt_class == "scatter":
        family, has_markers = "scatter", False
    elif gt_class == "scatter-line":
        family, has_markers = "curve", True
    else:
        family, has_markers = "curve", False

    # Task 2: text blocks for negative suppression and legend text linkage.
    text_by_id: dict[int, dict] = {}
    text_boxes: list[list[float]] = []
    task2_blocks = ((annotation.get("task2") or {}).get("output") or {}).get("text_blocks") or []
    for block in task2_blocks:
        box = _polygon_to_xyxy(block.get("polygon") or {}, sx, sy, w, h)
        if box is not None:
            text_boxes.append(box)
            if "id" in block:
                text_by_id[block["id"]] = {"box": box, "text": str(block.get("text", ""))}

    # Task 4: plot box and axis tick anchors.
    task4_out = (annotation.get("task4") or {}).get("output") or {}
    has_task4 = bool(task4_out)
    plot_xyxy = _bb_to_xyxy(task4_out.get("_plot_bb") or {}, sx, sy, w, h)
    axes_raw = task4_out.get("axes") or {}
    tick_anchors = {"x": [], "y": []}
    for dim, key in (("x", "x-axis"), ("y", "y-axis")):
        for item in (axes_raw.get(key) or axes_raw.get(f"{key}-2") or []):
            pt = item.get("tick_pt")
            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                tx, ty = float(pt["x"]) * sx, float(pt["y"]) * sy
                if 0.0 <= tx < w and 0.0 <= ty < h:
                    tick_anchors[dim].append([tx, ty])

    # Task 5: exact legend symbol bounding boxes + linked text.
    task5_out = (annotation.get("task5") or {}).get("output") or {}
    has_task5 = bool(task5_out)
    legend_boxes: list[list[float]] = []
    legend_texts: list[str] = []
    legend_pairs = task5_out.get("legend_pairs") or []
    for pair in legend_pairs:
        box = _bb_to_xyxy(pair.get("bb") or {}, sx, sy, w, h)
        if box is not None:
            legend_boxes.append(box)
            linked = text_by_id.get(pair.get("id"))
            legend_texts.append(linked["text"] if linked else "")

    # Task 6: visual elements (bars, lines, scatter points).
    visual = ((annotation.get("task6") or {}).get("output") or {}).get("visual elements") or {}
    bar_boxes: list[list[float]] = []
    for bar in visual.get("bars") or []:
        box = _bb_to_xyxy(bar, sx, sy, w, h)
        if box is not None:
            bar_boxes.append(box)

    def _parse_point_groups(raw_groups) -> list[np.ndarray]:
        parsed = []
        for group in raw_groups or []:
            if not isinstance(group, list):
                continue
            pts = []
            for p in group:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    px, py = float(p["x"]) * sx, float(p["y"]) * sy
                    if 0.0 <= px < w and 0.0 <= py < h:
                        pts.append((px, py))
            if pts:
                parsed.append(np.asarray(pts, dtype=np.float32))
        return parsed

    line_groups = _parse_point_groups(visual.get("lines"))
    scatter_groups = _parse_point_groups(visual.get("scatter points"))
    has_task6 = bool(bar_boxes or line_groups or scatter_groups)

    return {
        "weak_paper": True,
        "has_task4": has_task4,
        "has_task5": has_task5,
        "has_task6": has_task6,
        "gt_class": gt_class,
        "family": family,
        "has_markers": has_markers,
        "size": (h, w),
        "plot_xyxy": plot_xyxy,
        "tick_anchors": tick_anchors,
        "legend_boxes": legend_boxes,
        "legend_texts": legend_texts,
        "text_boxes": text_boxes,
        "bar_boxes": bar_boxes,
        "line_groups": line_groups,
        "scatter_groups": scatter_groups,
    }


class PMCRealDataset(Dataset):
    """Deduplicated real PMC paper chart dataset with deterministic 1,000-sample internal val split."""

    def __init__(
        self,
        root: Path,
        *,
        split: str = "train",
        val_size: int = DEFAULT_VAL_SIZE,
        seed: str = DEFAULT_SPLIT_SEED,
    ):
        if split not in ("train", "val_internal"):
            raise ValueError(f"Expected split in ('train', 'val_internal'), got {split!r}")
        self.root = Path(root).resolve()
        self.split = split
        info = build_stratified_pmc_split(self.root / "train_manifest.json", val_size=val_size, seed=seed)
        self.contract = {k: v for k, v in info.items() if k not in ("train", "val_internal")}
        self.rows = info[split]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as img:
            img = img.convert("RGB")
            orig_size = img.size
            canvas, _active, _fwd, _inv = model_canvas(img)
        rgb = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        annotation = json.loads((self.root / row["annotation"]).read_text())
        target = parse_pmc_annotation(
            annotation, orig_size, (rgb.shape[1], rgb.shape[2]), gt_class=row["gt_class"]
        )
        target["id"] = row["id"]
        target["paper_group"] = paper_group_id(row["id"])
        return rgb, target
