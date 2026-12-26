"""CPU-only unit tests for Route-C ISeg_f2d export contract and open-benchmark evaluator."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ISeg.ISeg_f2d.export import export_prediction
from ISeg.ISeg_f2d.predictor import ISegPredictor, load_checkpoint
from ISeg.ISeg_f2d.route_c_export import ROUTE_C_NATIVE_SCHEMA, ROUTE_C_WEIGHT_FORMAT, route_c_native_predictions
from ISeg.ISeg_f2d.storage import sha
from ISeg.scr.iseg.evaluation.route_c_open_eval import (
    aggregate_open_stats,
    evaluate_sample_prediction,
    load_open_manifest,
)
from ISeg.scr.iseg.model.iseg_route_c import ISegRouteC, ROUTE_C_ARCHITECTURE, RouteCConfig
from ISeg.scr.iseg.training.route_c import save_route_c_checkpoint
from workflower.scr.route.contracts.masks import validate_masks


class _TinyVisualBackbone(nn.Module):
    channels = (16, 32, 64, 64)

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 4, stride=4)
        self.c2 = nn.Conv2d(16, 32, 2, stride=2)
        self.c3 = nn.Conv2d(32, 64, 2, stride=2)
        self.c4 = nn.Conv2d(64, 64, 2, stride=2)

    def forward(self, x):
        f1 = self.c1(x)
        f2 = self.c2(f1)
        f3 = self.c3(f2)
        f4 = self.c4(f3)
        return [f1, f2, f3, f4]


def _synthetic_route_c_output(h: int = 96, w: int = 128, k: int = 8) -> dict:
    # Slot 0: curve (scatter-line with markers), Slot 1: scatter, Slot 2: bar, others empty.
    class_logits = torch.full((k, 4), -4.0)
    class_logits[:, 0] = 4.0
    class_logits[0] = torch.tensor([-4.0, 4.0, -4.0, -4.0])  # curve
    class_logits[1] = torch.tensor([-4.0, -4.0, 4.0, -4.0])  # scatter
    class_logits[2] = torch.tensor([-4.0, -4.0, -4.0, 4.0])  # bar
    existence = torch.logsumexp(class_logits[:, 1:], dim=-1) - class_logits[:, 0]
    type_logits = class_logits[:, 1:]
    has_markers = torch.full((k,), -4.0)
    has_markers[0] = 3.5

    spine = torch.full((h, w), -4.0)
    spine[80, 16:112] = 4.0
    spine[12:81, 16] = 4.0
    tick_fields = torch.full((3, h, w), -4.0)
    tick_fields[2, 80:84, 30] = 4.0
    tick_fields[2, 80:84, 60] = 4.0
    union = torch.maximum(spine, tick_fields[2])

    # 3 bars: 2 valid assigned to slot 2, 1 abstained (unknown slot k).
    bar_boxes = torch.tensor(
        [
            [24.0, 30.0, 34.0, 80.0],  # vertical narrow bar (width 10 <= 16)
            [50.0, 45.0, 66.0, 80.0],  # vertical normal bar
            [90.0, 50.0, 100.0, 80.0],  # abstained
        ],
        dtype=torch.float32,
    )
    bar_mem = torch.full((3, k + 1), -5.0)
    bar_mem[0, 2] = 5.0
    bar_mem[1, 2] = 5.0
    bar_mem[2, k] = 5.0
    bar_ends = torch.tensor(
        [
            [[29.0, 30.0], [29.0, 80.0]],
            [[58.0, 45.0], [58.0, 80.0]],
            [[95.0, 50.0], [95.0, 80.0]],
        ],
        dtype=torch.float32,
    )

    # 2 scatters assigned to slot 1.
    scat_centers = torch.tensor([[32.0, 40.0], [72.0, 52.0]], dtype=torch.float32)
    scat_mem = torch.full((2, k + 1), -5.0)
    scat_mem[:, 1] = 5.0

    # Curve foreground & series_logits_s2
    fg = torch.full((h, w), -4.0)
    fg[20:23, 20:100] = 4.0
    series_s2 = torch.full((k, h // 2, w // 2), -4.0)
    series_s2[0, 9:13, 9:51] = 4.0

    # Legend boxes
    leg_boxes = torch.tensor([[85.0, 10.0, 98.0, 18.0], [85.0, 22.0, 98.0, 30.0]], dtype=torch.float32)
    leg_centers = torch.tensor([[91.5, 14.0], [91.5, 26.0]], dtype=torch.float32)
    leg_scores = torch.tensor([3.0, 2.5], dtype=torch.float32)

    return {
        "architecture": ROUTE_C_ARCHITECTURE,
        "size": (h, w),
        "parent": {
            "class_logits": class_logits,
            "existence": existence,
            "type_logits": type_logits,
            "has_markers_logits": has_markers,
        },
        "axis": {"spine": spine, "tick_fields": tick_fields, "union": union},
        "plot": {"box": torch.tensor([16.0, 12.0, 112.0, 80.0]), "confidence": torch.tensor(0.95)},
        "legend": {"boxes_xyxy": leg_boxes, "centers_xy": leg_centers, "scores": leg_scores},
        "bars": {
            "existence": torch.tensor([4.0, 3.5, 3.0]),
            "boxes_xyxy": bar_boxes,
            "orientation_logits": torch.tensor([-3.0, -3.0, -3.0]),  # vertical
            "endpoints_xy": bar_ends,
            "endpoint_visibility": torch.full((3, 2), 4.0),
            "membership_logits": bar_mem,
        },
        "scatters": {
            "existence": torch.tensor([4.0, 3.5]),
            "centers_xy": scat_centers,
            "radii": torch.tensor([3.0, 3.5]),
            "membership_logits": scat_mem,
        },
        "curves": {
            "foreground_logits": fg,
            "series_logits_s2": series_s2,
        },
    }


def test_route_c_export_passes_f2d_mask_contract(tmp_path: Path):
    output = _synthetic_route_c_output()
    native = route_c_native_predictions(output, "synth_001")
    assert native["schema"] == ROUTE_C_NATIVE_SCHEMA
    assert len(native["parents"]) == 3
    assert len(native["legend_boxes"]) == 2
    assert native["abstained"] == 1
    assert sum(1 for c in native["children"] if c["kind"] == "bar") == 2
    assert sum(1 for c in native["children"] if c["kind"] == "scatter") == 2
    assert sum(1 for c in native["children"] if c["kind"] == "curve") == 1

    index = export_prediction(output, tmp_path / "export", "synth_001", child_threshold=0.5, support_threshold=0.5)
    validated = validate_masks(index)
    assert validated["model_architecture"] == ROUTE_C_ARCHITECTURE
    assert len(validated["parents"]) == 3
    bar_parent = next(p for p in validated["parents"] if p["kind"] == "bar")
    assert len(bar_parent["children"]) == 2
    for ch in bar_parent["children"]:
        assert ch["span_px"] is not None and ch["span_px"] > 0
        assert all(role in ch for role in ("geometry_mask", "visible_mask", "end_a_mask", "end_b_mask"))
    assert (tmp_path / "export" / "native-prediction.json").is_file()


def test_route_c_checkpoint_weights_only_and_predictor_e2e(tmp_path: Path, monkeypatch):
    cfg = RouteCConfig(
        vlm_variant="none",
        entries=6,
        hidden=32,
        heads=4,
        ffn=64,
        fpn_channels=32,
        detail_channels=16,
        curve_channels=16,
        bar_stride=2,
        bar_topk=16,
        scatter_topk=16,
        legend_topk=8,
        backbone_channels=(16, 32, 64, 64),
    )
    model = ISegRouteC(cfg, visual_backbone=_TinyVisualBackbone(), load_pretrained=False).eval()
    ckpt_path = tmp_path / "tiny-route-c.pt"
    receipt = save_route_c_checkpoint(
        model,
        ckpt_path,
        {"vlm_variant": "none", "bar_stride": 2, "entries": 6},
        {"note": "unit_test"},
        step=7,
    )
    state = load_checkpoint(ckpt_path, expected_sha256=receipt["sha256"])
    assert state["format"] == ROUTE_C_WEIGHT_FORMAT
    assert state["step"] == 7

    # Run full ISegPredictor.predict() on CPU with the tiny Route-C model.
    img_path = tmp_path / "sample.png"
    Image.fromarray(np.full((64, 96, 3), 240, dtype=np.uint8)).save(img_path)

    def _fake_load(_checkpoint, _sha, _device):
        return model, {"backend": "iseg", "model_version": "ISeg", "architecture": ROUTE_C_ARCHITECTURE}

    monkeypatch.setattr("ISeg.ISeg_f2d.predictor._load_model", _fake_load)
    predictor = ISegPredictor(ckpt_path, expected_sha256=receipt["sha256"], device="cpu")
    out_dir = tmp_path / "pred_out"
    index = predictor.predict(img_path, out_dir, sample_id="cpu_smoke")
    validate_masks(index)
    assert (out_dir / "inference.json").is_file()
    assert (out_dir / "annotations" / "cpu_smoke.json").is_file()
    assert index["provenance"]["model_version"] == "ISeg"


def test_open_eval_metrics_and_real_manifests():
    # 1. Verify synthetic metric computation across Task 1, 4, 5, 6a (bar, scatter, line).
    out = _synthetic_route_c_output()
    # Force bar as top parent for bar test sample.
    out_bar = {**out, "parent": dict(out["parent"])}
    out_bar["parent"]["existence"] = torch.tensor([-4.0, -4.0, 5.0, -4.0, -4.0, -4.0, -4.0, -4.0])
    target_bar = {
        "gt_class": "vertical bar",
        "family": "bar",
        "has_markers": False,
        "size": (96, 128),
        "plot_xyxy": [16.0, 12.0, 112.0, 80.0],
        "tick_anchors": {"x": [[30.0, 81.0], [60.0, 81.0]], "y": []},
        "has_task5": True,
        "legend_boxes": [[85.0, 10.0, 98.0, 18.0], [85.0, 22.0, 98.0, 30.0]],
        "has_task6": True,
        "bar_boxes": [[24.0, 30.0, 34.0, 80.0], [50.0, 45.0, 66.0, 80.0]],
        "scatter_groups": [],
        "line_groups": [],
    }
    inc_bar = evaluate_sample_prediction(out_bar, target_bar, {"1", "4", "5", "6a"})

    target_line = {
        "gt_class": "line",
        "family": "curve",
        "has_markers": False,
        "size": (96, 128),
        "plot_xyxy": [16.0, 12.0, 112.0, 80.0],
        "tick_anchors": {"x": [], "y": []},
        "has_task5": False,
        "legend_boxes": [],
        "has_task6": True,
        "bar_boxes": [],
        "scatter_groups": [],
        "line_groups": [np.array([[22.0, 21.0], [60.0, 21.0], [98.0, 21.0]], dtype=np.float32)],
    }
    inc_line = evaluate_sample_prediction(out, target_line, {"6a"})

    summary = aggregate_open_stats(
        [inc_bar, inc_line],
        meta={"dataset_name": "synthetic"},
        ckpt_info={"step": 1},
        duration_seconds=0.5,
    )
    assert summary["task1_classification"]["fine_5way_acc_pct"] == 100.0
    assert summary["task4_plot_and_axis"]["plot_mean_iou_pct"] == 100.0
    assert summary["task4_plot_and_axis"]["tick_anchor_4px_recall_pct"] == 100.0
    assert summary["task5_legend"]["legend_box_iou50"]["f1"] == 100.0
    assert summary["task6a_visual_elements"]["bar"]["box_iou50"]["tp"] == 2
    assert summary["task6a_visual_elements"]["bar"]["narrow_le16_recall_pct"] == 100.0
    assert summary["task6a_visual_elements"]["bar"]["matched_span_within_2pct"] == 100.0
    assert summary["task6a_visual_elements"]["curve"]["vertex_exact_recall_pct"] == 100.0
    assert summary["task6a_visual_elements"]["curve"]["stroke_2px_f1_pct"] > 95.0

    # 2. Verify loading both real open test manifests (read-only metadata check).
    ub_root = ROOT / "database" / "database-open" / "UB-PMC 2022-v1"
    ci_root = ROOT / "database" / "database-open" / "CHART-lnfo 2024-v1"
    if ub_root.is_dir() and ci_root.is_dir():
        ub_meta, ub_rows = load_open_manifest(ub_root, scope="all")
        ci_meta, ci_rows = load_open_manifest(ci_root, scope="all")
        assert ub_meta["manifest_total_samples"] == 10653 and len(ub_rows) == 10653
        assert ci_meta["manifest_total_samples"] == 12465 and len(ci_rows) == 12465
        _, ub_6a = load_open_manifest(ub_root, scope="task6a")
        assert len(ub_6a) >= 400


def test_iseg_v5_learned_legend_matcher_export_and_error_bar_cap_guard():
    from ISeg.ISeg_f2d.route_c_export import _refine_bar_box_rgb

    # 1. Neural LegendPrototypeMatcher binds 3 monochrome curves cleanly without RGB heuristics.
    out = _synthetic_route_c_output()
    k = out["parent"]["existence"].shape[0]
    # Add 3 legend boxes mapped by prototype_logits to slots 0, 1, 2.
    out["legend"]["boxes_xyxy"] = torch.tensor(
        [[85.0, 10.0, 98.0, 18.0], [85.0, 22.0, 98.0, 30.0], [85.0, 34.0, 98.0, 42.0]],
        dtype=torch.float32,
    )
    out["legend"]["centers_xy"] = torch.tensor([[91.5, 14.0], [91.5, 26.0], [91.5, 38.0]], dtype=torch.float32)
    out["legend"]["scores"] = torch.tensor([3.0, 2.8, 2.6], dtype=torch.float32)
    proto_logits = torch.full((3, k + 1), -5.0)
    proto_logits[0, 2] = 5.0  # legend 0 -> bar (slot 2)
    proto_logits[1, 0] = 5.0  # legend 1 -> curve (slot 0)
    proto_logits[2, 1] = 5.0  # legend 2 -> scatter (slot 1)
    out["legend"]["prototype_logits"] = proto_logits

    native = route_c_native_predictions(out, "synth_v5_leg")
    assert native["model_version"] == "ISeg"
    by_id = {p["id"]: p for p in native["parents"]}
    assert by_id["series-2"]["legend_match"]["method"] == "iseg_v5_legend_prototype_matcher.v1"
    assert by_id["series-2"]["legend_match"]["box_xyxy"] == [85.0, 10.0, 98.0, 18.0]
    assert by_id["series-0"]["legend_match"]["box_xyxy"] == [85.0, 22.0, 98.0, 30.0]
    assert by_id["series-1"]["legend_match"]["box_xyxy"] == [85.0, 34.0, 98.0, 42.0]

    # 2. Error-bar T-cap guard: a vertical bar with a dark error-bar stem + T-cap above it
    #    must snap to the true bar top (y=40), NEVER jumping up to the T-cap (y=28).
    rgb = np.ones((96, 128, 3), dtype=np.float32)
    rgb[40:80, 30:50] = np.array([0.15, 0.45, 0.80], dtype=np.float32)  # solid blue bar y=40..80
    rgb[28:40, 39:41] = 0.05  # 2-px dark error-bar stem above bar
    rgb[27:29, 34:46] = 0.05  # wide dark T-cap at y=28
    refined = _refine_bar_box_rgb([30.0, 38.0, 50.0, 80.0], rgb, "vertical", [10.0, 10.0, 118.0, 80.0])
    assert abs(refined[1] - 40.0) <= 1.5, f"Bar cap hijacked by error-bar T-cap: {refined}"
