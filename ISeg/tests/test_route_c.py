"""CPU unit tests for Route-C Stage 1: PMCRealDataset 1k internal val split, ISegRouteC, and route_c_objective."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ISeg.scr.iseg.data.pmc_real_train import (
    PMC_CLASSES,
    PMCRealDataset,
    build_stratified_pmc_split,
    paper_group_id,
    verify_no_test_overlap,
)
from ISeg.scr.iseg.model.iseg_route_c import ISegRouteC, ROUTE_C_ARCHITECTURE, RouteCConfig
from ISeg.scr.iseg.model.route_c_objective import (
    ROUTE_C_LOSS_WEIGHT_KEYS,
    resolve_route_c_weights,
    route_c_objective,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PMC_ROOT = REPO_ROOT / "database/database-open/CHART-UB-PMC-merged-train-v1"
UB_TEST_MANIFEST = REPO_ROOT / "database/database-open/UB-PMC 2022-v1/subset_manifest.json"
CI24_TEST_MANIFEST = REPO_ROOT / "database/database-open/CHART-lnfo 2024-v1/subset_manifest.json"


class _TinyVisualBackbone(nn.Module):
    channels = (16, 32, 48, 64)

    def __init__(self):
        super().__init__()
        self.s1 = nn.Conv2d(3, 16, 3, stride=4, padding=1)
        self.s2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.s3 = nn.Conv2d(32, 48, 3, stride=2, padding=1)
        self.s4 = nn.Conv2d(48, 64, 3, stride=2, padding=1)

    def forward(self, x):
        c1 = self.s1(x)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        return [c1, c2, c3, c4]


class _TinySemanticBackbone(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.proj = nn.Linear(64, dim)

    def forward(self, image, features, size):
        c4 = features[-1][0]
        tokens = self.proj(c4.flatten(1).T)
        h4, w4 = c4.shape[-2:]
        h, w = size
        ys, xs = torch.meshgrid(
            torch.linspace(0.5, h - 0.5, h4, device=c4.device),
            torch.linspace(0.5, w - 0.5, w4, device=c4.device),
            indexing="ij",
        )
        xy = torch.stack((xs, ys), dim=-1).reshape(-1, 2)
        return tokens, xy


@pytest.mark.skipif(not (PMC_ROOT / "train_manifest.json").exists(), reason="Real PMC dataset not present")
def test_pmc_real_stratified_1000_val_split_and_zero_leakage():
    info = build_stratified_pmc_split(PMC_ROOT / "train_manifest.json", val_size=1000)
    assert info["total"] == 19963
    assert info["val_size"] == 1000
    assert info["train_size"] == 18963

    # Deterministic repeatability
    info2 = build_stratified_pmc_split(PMC_ROOT / "train_manifest.json", val_size=1000)
    assert [r["id"] for r in info["val_internal"]] == [r["id"] for r in info2["val_internal"]]

    # Zero paper-group overlap between train and val_internal
    train_groups = {paper_group_id(r["id"]) for r in info["train"]}
    val_groups = {paper_group_id(r["id"]) for r in info["val_internal"]}
    assert train_groups.isdisjoint(val_groups)

    # All 5 chart classes represented in val_internal close to proportional quotas
    assert set(info["val_class_counts"]) == set(PMC_CLASSES)
    for cls in PMC_CLASSES:
        assert abs(info["val_class_counts"][cls] - info["val_quotas"][cls]) <= 5

    # Zero overlap with either public test set
    test_manifests = [p for p in (UB_TEST_MANIFEST, CI24_TEST_MANIFEST) if p.exists()]
    if test_manifests:
        overlaps = verify_no_test_overlap(PMC_ROOT / "train_manifest.json", test_manifests)
        assert all(count == 0 for count in overlaps.values())


@pytest.mark.skipif(not (PMC_ROOT / "train_manifest.json").exists(), reason="Real PMC dataset not present")
def test_pmc_real_dataset_loads_canvas_and_task5_legend_boxes():
    ds = PMCRealDataset(PMC_ROOT, split="val_internal", val_size=1000)
    assert len(ds) == 1000
    rgb, target = ds[0]
    assert rgb.ndim == 3 and rgb.shape[0] == 3
    assert 0.0 <= float(rgb.min()) <= float(rgb.max()) <= 1.0
    assert target["weak_paper"] is True
    assert target["size"] == (rgb.shape[1], rgb.shape[2])
    assert target["family"] in ("curve", "scatter", "bar")
    assert isinstance(target["legend_boxes"], list)
    assert isinstance(target["text_boxes"], list)


@pytest.mark.parametrize("vlm_variant", ["none", "2b"])
def test_iseg_route_c_forward_backward_and_anti_cheat_detach(vlm_variant):
    cfg = RouteCConfig(
        vlm_variant=vlm_variant,
        entries=48,
        hidden=64,
        heads=4,
        ffn=128,
        fpn_channels=32,
        detail_channels=16,
        curve_channels=16,
        bar_slots_per_cell=2,
        bar_topk=24,
        scatter_topk=24,
        legend_topk=8,
        backbone_channels=(16, 32, 48, 64),
    )
    sem = _TinySemanticBackbone(dim=32) if vlm_variant != "none" else None
    model = ISegRouteC(
        cfg,
        visual_backbone=_TinyVisualBackbone(),
        semantic_backbone=sem,
        semantic_dim=32 if sem is not None else 64,
    )
    rgb = torch.rand(3, 64, 64)
    out = model(rgb)

    assert out["architecture"] == ROUTE_C_ARCHITECTURE
    assert out["parent"]["existence"].shape == (48,)
    assert out["parent"]["type_logits"].shape == (48, 3)
    assert out["parent"]["has_markers_logits"].shape == (48,)
    assert out["bars"]["scores_map"].shape[0] == 2  # multi-slot bar proposals
    assert out["bars"]["membership_logits"].shape == (24, 49)
    assert out["scatters"]["membership_logits"].shape == (24, 49)
    assert out["curves"]["series_logits_s2"].shape[0] == 48

    # Anti-cheating check: ownership logits must NOT backpropagate into primitive coordinates.
    out["bars"]["centers_xy"].retain_grad()
    out["scatters"]["centers_xy"].retain_grad()
    own_probe = out["bars"]["membership_logits"].sum() + out["scatters"]["membership_logits"].sum()
    own_probe.backward(retain_graph=True)
    assert out["bars"]["centers_xy"].grad is None
    assert out["scatters"]["centers_xy"].grad is None

    # Full objective forward + backward check (scatter-line + legend + bars + text negative).
    model.zero_grad(set_to_none=True)
    out = model(rgb)
    target = {
        "weak_paper": True,
        "family": "curve",
        "has_markers": True,
        "size": (64, 64),
        "plot_xyxy": [8.0, 8.0, 56.0, 56.0],
        "tick_anchors": {"x": [[16.0, 56.0], [40.0, 56.0]], "y": [[8.0, 20.0], [8.0, 44.0]]},
        "legend_boxes": [[42.0, 10.0, 54.0, 16.0], [42.0, 18.0, 54.0, 24.0]],
        "text_boxes": [[2.0, 2.0, 12.0, 8.0]],
        "bar_boxes": [[14.0, 24.0, 20.0, 56.0], [22.0, 30.0, 28.0, 56.0]],
        "line_groups": [np.array([[10.0, 50.0], [30.0, 30.0], [50.0, 15.0]], dtype=np.float32)],
        "scatter_groups": [np.array([[10.0, 50.0], [30.0, 30.0], [50.0, 15.0]], dtype=np.float32)],
    }
    loss, metrics = route_c_objective(out, target, rgb, loss_weights={"bar_geometry": 0.25, "legend_anchor": 0.5})
    assert torch.isfinite(loss)
    assert set(ROUTE_C_LOSS_WEIGHT_KEYS).issubset(metrics)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 20
    assert all(torch.isfinite(g).all() for g in grads)


def test_route_c_strong_target_supervision_and_mixed_schedule():
    from ISeg.scr.iseg.training.route_c import _build_mixed_schedule

    sched = _build_mixed_schedule(40000, 18963, 0.35, 1)
    n_pmc = sum(1 for is_pmc, _ in sched if is_pmc)
    n_strong = len(sched) - n_pmc
    assert n_strong == 40000
    assert abs(n_pmc / len(sched) - 0.35) < 0.001

    cfg = RouteCConfig(
        vlm_variant="none", entries=16, hidden=64, heads=4, ffn=128,
        fpn_channels=32, detail_channels=16, curve_channels=16,
        bar_slots_per_cell=2, bar_topk=16, scatter_topk=16, legend_topk=8,
        backbone_channels=(16, 32, 48, 64),
    )
    model = ISegRouteC(cfg, visual_backbone=_TinyVisualBackbone(), semantic_dim=64)
    rgb = torch.rand(3, 64, 64)
    out = model(rgb)
    strong_target = {
        "size": (64, 64),
        "plot_xyxy": [8.0, 8.0, 56.0, 56.0],
        "parents": [
            {"id": "p0", "kind": "bar", "legend_xyxy": [42.0, 10.0, 52.0, 16.0]},
            {"id": "p1", "kind": "scatter", "legend_xyxy": [42.0, 18.0, 52.0, 24.0]},
        ],
        "children": [
            {
                "kind": "bar", "parent_id": "p0", "orientation": "vertical",
                "ends_xyxy": [[14, 56, 20, 56], [14, 24, 20, 24]],
                "endpoints": [
                    {"status": "visible", "point_xy": [17, 56]},
                    {"status": "visible", "point_xy": [17, 24]},
                ],
            },
            {"kind": "scatter", "parent_id": "p1", "center_xy": [32, 32]},
        ],
        "axes": [],
    }
    loss, metrics = route_c_objective(out, strong_target, rgb, loss_weights={"bar_geometry": 0.25})
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_route_c_bar_stride2_resolution_and_exp_c2_bar_config():
    cfg = RouteCConfig(
        vlm_variant="none", entries=16, hidden=64, heads=4, ffn=128,
        fpn_channels=32, detail_channels=16, curve_channels=16,
        bar_slots_per_cell=2, bar_stride=2, bar_topk=24, scatter_topk=16, legend_topk=8,
        backbone_channels=(16, 32, 48, 64),
    )
    model = ISegRouteC(cfg, visual_backbone=_TinyVisualBackbone(), semantic_dim=64)
    rgb = torch.rand(3, 64, 64)
    out = model(rgb)
    # Stride-2 bar head operates on 32x32 feature grid for 64x64 input (2x higher resolution than stride-4 16x16).
    assert out["bars"]["scores_map"].shape == (2, 32, 32)
    target = {
        "weak_paper": True, "has_task5": False, "has_task6": True, "family": "bar", "has_markers": False,
        "size": (64, 64), "plot_xyxy": [8.0, 8.0, 56.0, 56.0], "tick_anchors": {},
        "legend_boxes": [], "text_boxes": [], "line_groups": [], "scatter_groups": [],
        "bar_boxes": [[10.0, 20.0, 14.0, 56.0], [15.0, 28.0, 19.0, 56.0]],
    }
    loss, _ = route_c_objective(out, target, rgb, loss_weights={"bar_geometry": 1.0})
    assert torch.isfinite(loss)
    loss.backward()

    prod_cfg = json.loads((REPO_ROOT / "ISeg/configs/iseg.json").read_text())
    assert prod_cfg["bar_stride"] == 2
    assert prod_cfg["loss_weights"]["bar_geometry"] >= 1.0


def test_route_c_configs_and_loss_weight_validation():
    cfg = json.loads((REPO_ROOT / "ISeg/configs/iseg.json").read_text())
    assert cfg["model_version"] == "ISeg"
    assert cfg["architecture"] == ROUTE_C_ARCHITECTURE
    assert cfg["entries"] == 48
    assert cfg["real_pmc_val_size"] == 1000
    weights = resolve_route_c_weights(cfg["loss_weights"])
    assert weights["bar_geometry"] >= 1.0

    with pytest.raises(ValueError, match="Unknown Route-C loss weight keys"):
        resolve_route_c_weights({"bogus": 1.0})
    with pytest.raises(ValueError, match="Invalid Route-C loss weight"):
        resolve_route_c_weights({"bar_geometry": -1.0})


def test_weak_curve_background_suppression_and_legend_free_scatter_line():
    from ISeg.scr.iseg.model.route_c_objective import _weak_parent_and_ownership, bottom_up_curve_loss

    h, w, k = 64, 64, 6
    line_groups = [np.array([[8.0, 32.0], [56.0, 32.0]], dtype=np.float32)]
    series_s2 = torch.full((k, h // 2, w // 2), 2.0)

    # Over-activated all-positive foreground map must incur much higher loss than crisp stroke.
    fg_over = torch.full((h, w), 4.0)
    fg_crisp = torch.full((h, w), -4.0)
    fg_crisp[31:34, 8:57] = 4.0
    zero = fg_over.sum() * 0.0
    loss_over = bottom_up_curve_loss({"foreground_logits": fg_over, "series_logits_s2": series_s2}, line_groups, (h, w), zero)
    loss_crisp = bottom_up_curve_loss({"foreground_logits": fg_crisp, "series_logits_s2": series_s2}, line_groups, (h, w), zero)
    assert float(loss_over) > float(loss_crisp) + 0.8 and float(loss_over) > 4.0 * float(loss_crisp)

    # Legend-free scatter-line chart must still supervise family=curve and has_markers=True on top-1 slot.
    class_logits = torch.zeros((k, 4), requires_grad=True)
    markers_logits = torch.full((k,), -3.0, requires_grad=True)
    dummy_out = {
        "parent": {"class_logits": class_logits, "has_markers_logits": markers_logits},
        "bars": {"existence": torch.zeros(2), "membership_logits": torch.zeros((2, k + 1))},
        "scatters": {"existence": torch.zeros(2), "membership_logits": torch.zeros((2, k + 1))},
    }
    target = {"family": "curve", "has_markers": True, "legend_boxes": [], "line_groups": [], "scatter_groups": [], "bar_boxes": []}
    p_loss, _own, _active = _weak_parent_and_ownership(dummy_out, target, class_logits.sum() * 0.0)
    p_loss.backward()
    assert markers_logits.grad is not None and float(markers_logits.grad.abs().sum()) > 0.1
    assert class_logits.grad is not None and float(class_logits.grad[0, 1]) < 0.0  # pushes slot 0 toward curve

    # Verify production ISeg fine-tune class multipliers and loss weights.
    prod_cfg = json.loads((REPO_ROOT / "ISeg/configs/iseg.json").read_text())
    assert prod_cfg["pmc_class_multipliers"]["horizontal bar"] >= 2
    assert prod_cfg["pmc_class_multipliers"]["scatter-line"] >= 2
    resolve_route_c_weights(prod_cfg["loss_weights"])


def test_stage_b_multiline_repulsion_scatter_ownership_and_bar_cardinality():
    from ISeg.scr.iseg.model.route_c_objective import (
        _infer_bar_series_count,
        _weak_parent_and_ownership,
        bottom_up_curve_loss,
    )

    h, w, k = 64, 64, 6
    l0 = np.array([[8.0, 16.0], [56.0, 16.0]], dtype=np.float32)
    l1 = np.array([[8.0, 48.0], [56.0, 48.0]], dtype=np.float32)
    fg = torch.full((h, w), -4.0)
    fg[15:18, 8:57] = 4.0
    fg[47:50, 8:57] = 4.0
    zero = fg.sum() * 0.0

    # Collapsed slots (slot 0 & slot 1 identical on both lines) must suffer higher loss than separated slots.
    s_collapsed = torch.full((k, h // 2, w // 2), -2.0)
    s_collapsed[0] = 3.0
    s_collapsed[1] = 3.0
    s_sep = torch.full((k, h // 2, w // 2), -3.0)
    s_sep[0, 7:10, 3:29] = 4.0
    s_sep[1, 23:26, 3:29] = 4.0
    loss_col = bottom_up_curve_loss(
        {"foreground_logits": fg, "series_logits_s2": s_collapsed}, [l0, l1], (h, w), zero, candidate_slots=[0, 1]
    )
    loss_sep = bottom_up_curve_loss(
        {"foreground_logits": fg, "series_logits_s2": s_sep}, [l0, l1], (h, w), zero, candidate_slots=[0, 1]
    )
    assert float(loss_col) > float(loss_sep) + 0.3 and float(loss_col) > 10.0 * float(loss_sep)

    # Per-group Hungarian scatter ownership must push group 0 and group 1 to distinct active slots.
    class_logits = torch.full((k, 4), -3.0)
    class_logits[0, 2] = 4.0
    class_logits[1, 2] = 3.5
    mem = torch.zeros((4, k + 1), requires_grad=True)
    dummy_out = {
        "parent": {"class_logits": class_logits, "has_markers_logits": torch.zeros(k)},
        "bars": {"existence": torch.zeros(1), "membership_logits": torch.zeros((1, k + 1))},
        "scatters": {"existence": torch.ones(4), "membership_logits": mem},
    }
    target = {
        "family": "scatter",
        "has_markers": False,
        "scatter_groups": [np.array([[10.0, 10.0], [15.0, 15.0]]), np.array([[40.0, 40.0], [45.0, 45.0]])],
    }
    _p, own_loss, active = _weak_parent_and_ownership(
        dummy_out, target, mem.sum() * 0.0, scat_pairs=[(0, 0), (1, 1), (2, 2), (3, 3)]
    )
    assert active == [0, 1]
    own_loss.backward()
    assert mem.grad is not None and float(mem.grad[0, 0]) < 0.0 and float(mem.grad[2, 1]) < 0.0

    # Single-bar-per-tick inference returns 1 cleanly.
    bars = [[10.0, 20.0, 20.0, 50.0], [35.0, 15.0, 45.0, 50.0]]
    ticks = {"x": [[15.0, 52.0], [40.0, 52.0]], "y": []}
    assert _infer_bar_series_count(bars, ticks) == 1


def test_stage_b2_bar_ownership_ce_clean_tick_stroke_and_config():
    from ISeg.scr.iseg.model.route_c_objective import (
        _assign_bar_groups,
        _weak_parent_and_ownership,
        coordinate_loss,
    )

    # Grouped vertical bars: 2 ticks x 2 bars/tick -> 2 spatial groups.
    bars = [
        [8.0, 20.0, 14.0, 50.0],
        [16.0, 30.0, 22.0, 50.0],
        [38.0, 15.0, 44.0, 50.0],
        [46.0, 25.0, 52.0, 50.0],
    ]
    ticks = {"x": [[15.0, 52.0], [45.0, 52.0]], "y": []}
    groups = _assign_bar_groups(bars, ticks)
    assert groups == {0: [0, 2], 1: [1, 3]}

    k = 6
    class_logits = torch.full((k, 4), -3.0)
    class_logits[0, 3] = 4.0
    class_logits[1, 3] = 3.5
    bar_mem = torch.zeros((4, k + 1), requires_grad=True)
    dummy_out = {
        "parent": {"class_logits": class_logits, "has_markers_logits": torch.zeros(k)},
        "bars": {"existence": torch.ones(4), "membership_logits": bar_mem},
        "scatters": {"existence": torch.zeros(1), "membership_logits": torch.zeros((1, k + 1))},
    }
    target = {"family": "bar", "has_markers": False, "bar_boxes": bars, "tick_anchors": ticks}
    _p, own_loss, active = _weak_parent_and_ownership(
        dummy_out, target, bar_mem.sum() * 0.0, bar_pairs=[(0, 0), (1, 1), (2, 2), (3, 3)]
    )
    assert active == [0, 1]
    own_loss.backward()
    assert bar_mem.grad is not None
    # Group 0 (bars 0 & 2) pushed to slot 0, Group 1 (bars 1 & 3) pushed to slot 1.
    assert float(bar_mem.grad[0, 0]) < 0.0 and float(bar_mem.grad[2, 0]) < 0.0
    assert float(bar_mem.grad[1, 1]) < 0.0 and float(bar_mem.grad[3, 1]) < 0.0

    # Weak coordinate_loss without tick_mask must NOT apply unguarded positive gradient to tick_fields[2].
    tick_fields = torch.zeros((3, 32, 32), requires_grad=True)
    c_out = {
        "plot": {"box": torch.tensor([4.0, 4.0, 28.0, 28.0])},
        "axis": {"spine": torch.zeros((32, 32)), "tick_fields": tick_fields, "union": torch.zeros((32, 32))},
    }
    c_loss = coordinate_loss(c_out, None, {"x": [[10.0, 28.0]], "y": [[4.0, 16.0]]}, (32, 32), tick_fields.sum() * 0.0)
    c_loss.backward()
    assert tick_fields.grad is not None
    assert float(tick_fields.grad[2].abs().max()) == 0.0

    # Verify production ISeg scatter multiplier & loss weights.
    prod_cfg = json.loads((REPO_ROOT / "ISeg/configs/iseg.json").read_text())
    assert prod_cfg["epochs"] >= 1
    assert prod_cfg["pmc_class_multipliers"]["scatter"] == 2
    resolve_route_c_weights(prod_cfg["loss_weights"])


def test_stage_b3_padding_alignment_pmc_bar_meta_and_objectives():
    from ISeg.scr.iseg.model.route_c_objective import _pmc_bar_meta, coordinate_loss

    # 1. Non-multiple-of-32 image (45x70, padded=64x96) passes forward/backward cleanly with zero padding squash.
    cfg = RouteCConfig(
        vlm_variant="none",
        entries=12,
        hidden=32,
        heads=4,
        ffn=64,
        fpn_channels=16,
        detail_channels=8,
        curve_channels=8,
        bar_slots_per_cell=2,
        bar_stride=2,
        bar_topk=16,
        scatter_topk=16,
        legend_topk=4,
        backbone_channels=(16, 32, 48, 64),
    )
    model = ISegRouteC(cfg, visual_backbone=_TinyVisualBackbone(), semantic_dim=64)
    rgb = torch.rand(3, 45, 70)
    out = model(rgb)
    assert out["axis"]["spine"].shape == (45, 70)
    assert out["axis"]["tick_fields"].shape == (3, 45, 70)
    assert out["curves"]["foreground_logits"].shape == (45, 70)

    # 2. Real PMC horizontal bar produces exact orientation + cap supervision and geometric tick channel mapping.
    target = {
        "weak_paper": True,
        "has_task4": True,
        "has_task5": False,
        "has_task6": True,
        "gt_class": "horizontal bar",
        "family": "bar",
        "has_markers": False,
        "size": (45, 70),
        "plot_xyxy": [10.0, 5.0, 65.0, 40.0],
        # PMC horizontal bar convention: 'x' runs vertically (category), 'y' runs horizontally (values).
        "tick_anchors": {"x": [[10.0, 12.0], [10.0, 28.0]], "y": [[10.0, 40.0], [50.0, 40.0]]},
        "legend_boxes": [],
        "text_boxes": [],
        "bar_boxes": [[10.0, 9.0, 42.0, 15.0], [10.0, 25.0, 55.0, 31.0]],
        "line_groups": [],
        "scatter_groups": [],
    }
    meta = _pmc_bar_meta(target["bar_boxes"], target["gt_class"])
    assert meta is not None and len(meta) == 2
    assert meta[0]["orientation"] == "horizontal"
    assert meta[0]["endpoints"][0]["point_xy"] == [10.0, 12.0]
    assert meta[0]["endpoints"][1]["point_xy"] == [42.0, 12.0]

    loss, metrics = route_c_objective(out, target, rgb)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.bar_head.pred.weight.grad is not None and float(model.bar_head.pred.weight.grad.abs().sum()) > 0.0

    # 3. Horizontal bar geometric tick mapping: vertical 'x' ticks supervise tick_fields[1], horizontal 'y' -> tick_fields[0],
    #    while tick_fields[2] receives zero weak gradient.
    tf = torch.zeros((3, 45, 70), requires_grad=True)
    c_out = {
        "plot": {"box": torch.tensor([10.0, 5.0, 65.0, 40.0])},
        "axis": {"spine": torch.zeros((45, 70)), "tick_fields": tf, "union": torch.zeros((45, 70))},
    }
    c_loss = coordinate_loss(c_out, None, target["tick_anchors"], (45, 70), tf.sum() * 0.0)
    c_loss.backward()
    assert float(tf.grad[1, 12, 10]) < 0.0  # vertical anchor supervises v-tick channel 1
    assert float(tf.grad[0, 40, 50]) < 0.0  # horizontal anchor supervises h-tick channel 0
    assert float(tf.grad[2].abs().max()) == 0.0

    # 4. Strong data spine_only hard-negative mining pushes down tick_fields[2] on bare spines.
    tf2 = torch.full((3, 32, 32), 2.0, requires_grad=True)
    axis_m = torch.zeros((32, 32), dtype=torch.bool)
    axis_m[28, 4:28] = True
    tick_m = torch.zeros((32, 32), dtype=torch.bool)
    tick_m[29, 10] = True
    c_out2 = {
        "plot": {"box": torch.tensor([4.0, 4.0, 28.0, 28.0])},
        "axis": {"spine": torch.zeros((32, 32)), "tick_fields": tf2, "union": torch.zeros((32, 32))},
    }
    c_loss2 = coordinate_loss(c_out2, None, {}, (32, 32), tf2.sum() * 0.0, axis_mask=axis_m, tick_mask=tick_m)
    c_loss2.backward()
    assert float(tf2.grad[2, 28, 16]) > 0.0  # bare spine pushed negative
    assert float(tf2.grad[2, 29, 10]) < 0.0  # true tick pushed positive

    # 5. Verify production ISeg config schema and zero-leakage split pin.
    prod_cfg = json.loads((REPO_ROOT / "ISeg/configs/iseg.json").read_text())
    assert prod_cfg["model_version"] == "ISeg"
    assert prod_cfg["pmc_class_multipliers"]["horizontal bar"] >= 3
    assert prod_cfg["real_pmc_val_size"] == 1000
    resolve_route_c_weights(prod_cfg["loss_weights"])


def test_iseg_v5_augmentations_hbar_stacked_gen_and_warm_start(tmp_path):
    from ISeg.scr.iseg.data.bar_endpoint_targets import attach_bar_endpoints
    from ISeg.scr.iseg.data.iseg_v1 import mask_array
    from ISeg.scr.iseg.data.route_c_augment import (
        add_error_bar_distractors,
        apply_monochrome_augmentation,
        rot90_cw_sample,
    )
    from ISeg.scr.iseg.data.strong_hbar_stacked_gen import ExtraStrongDataset, generate_dataset
    from ISeg.scr.iseg.training.route_c import load_route_c_init_weights

    # 1. Offline synthetic generator produces schema-valid upright hbar/stacked charts.
    meta = generate_dataset(tmp_path / "syn", n_hbar_grouped=2, n_vbar_stacked=2, n_hbar_stacked=2, workers=1, seed=7)
    assert meta["total"] == 6
    ds = ExtraStrongDataset(tmp_path / "syn")
    assert len(ds) == 6
    vbar_rgb, vbar_tgt = ds[2]  # vbar_stacked
    assert any(c["orientation"] == "vertical" for c in vbar_tgt["children"])
    hbar_rgb, hbar_tgt = ds[0]  # hbar_grouped
    assert any(c["orientation"] == "horizontal" for c in hbar_tgt["children"])

    # 2. Exact rot90_cw transform preserves pixel-to-mask alignment and flips vertical -> horizontal.
    old_h, old_w = int(vbar_rgb.shape[1]), int(vbar_rgb.shape[2])
    orig_axis = mask_array(vbar_tgt["axis_mask"], (old_h, old_w))
    rot_rgb, rot_tgt = rot90_cw_sample(vbar_rgb, vbar_tgt)
    assert tuple(rot_rgb.shape) == (3, old_w, old_h)
    assert rot_tgt["size"] == (old_w, old_h)
    assert all(c["orientation"] == "horizontal" for c in rot_tgt["children"])
    rot_axis = mask_array(rot_tgt["axis_mask"], (old_w, old_h))
    assert np.array_equal(rot_axis, np.rot90(orig_axis, k=-1))
    # Verify attach_bar_endpoints validates the rotated bar target without error.
    rot_pixels = (rot_rgb.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    attach_bar_endpoints(rot_tgt, rot_pixels)

    # 3. Error-bar distractors and monochrome augmentation modify RGB only and keep GT intact.
    rng = np.random.default_rng(123)
    before_json = json.dumps(vbar_tgt, sort_keys=True)
    err_rgb = add_error_bar_distractors(vbar_rgb, vbar_tgt, rng)
    assert err_rgb.shape == vbar_rgb.shape and bool((err_rgb != vbar_rgb).any())
    assert json.dumps(vbar_tgt, sort_keys=True) == before_json
    mono_rgb = apply_monochrome_augmentation(vbar_rgb, rng)
    assert mono_rgb.shape == vbar_rgb.shape

    # 4. ISeg-V5 model: scatter patch appearance + LegendPrototypeMatcher + anti-cheat detach + V4 warm-start.
    cfg_v4 = RouteCConfig(
        vlm_variant="none", entries=12, hidden=64, heads=4, ffn=128,
        fpn_channels=32, detail_channels=16, curve_channels=16,
        bar_slots_per_cell=2, bar_stride=2, bar_topk=24, scatter_topk=24, legend_topk=8,
        backbone_channels=(16, 32, 48, 64),
        scatter_patch_appear=False, enable_legend_matcher=False,
    )
    cfg_v5 = RouteCConfig(
        vlm_variant="none", entries=12, hidden=64, heads=4, ffn=128,
        fpn_channels=32, detail_channels=16, curve_channels=16,
        bar_slots_per_cell=2, bar_stride=2, bar_topk=24, scatter_topk=24, legend_topk=8,
        backbone_channels=(16, 32, 48, 64),
        scatter_patch_appear=True, enable_legend_matcher=True,
    )
    m_v4 = ISegRouteC(cfg_v4, visual_backbone=_TinyVisualBackbone(), semantic_dim=64)
    m_v5 = ISegRouteC(cfg_v5, visual_backbone=_TinyVisualBackbone(), semantic_dim=64)
    info = load_route_c_init_weights(m_v5, m_v4.state_dict(), allow_new_head_init=True)
    assert info["strict"] is False and info["new_head_tensors"] > 0

    rgb = torch.rand(3, 64, 64)
    out = m_v5(rgb)
    assert out["legend"]["prototype_logits"].shape == (8, 13)
    assert out["scatters"]["match_embed"].shape == (24, 128)
    assert out["bars"]["match_embed"].shape == (24, 128)

    # Anti-cheat check: legend matching & primitive matching must NOT backprop into boxes/centers/radii.
    out["legend"]["boxes_xyxy"].retain_grad()
    out["scatters"]["centers_xy"].retain_grad()
    out["scatters"]["radii"].retain_grad()
    probe = out["legend"]["prototype_logits"].sum() + out["scatters"]["membership_logits"].sum()
    probe.backward(retain_graph=True)
    assert out["legend"]["boxes_xyxy"].grad is None
    assert out["scatters"]["centers_xy"].grad is None
    assert out["scatters"]["radii"].grad is None

    # Full V5 strong objective (with legend_match + contrastive ownership) backprops cleanly.
    m_v5.zero_grad(set_to_none=True)
    out = m_v5(rgb)
    strong_target = {
        "size": (64, 64),
        "plot_xyxy": [8.0, 8.0, 56.0, 56.0],
        "parents": [
            {"id": "p0", "kind": "scatter", "legend_xyxy": [42.0, 10.0, 54.0, 16.0]},
            {"id": "p1", "kind": "scatter", "legend_xyxy": [42.0, 20.0, 54.0, 26.0]},
        ],
        "children": [
            {"kind": "scatter", "parent_id": "p0", "center_xy": [16, 20]},
            {"kind": "scatter", "parent_id": "p0", "center_xy": [24, 28]},
            {"kind": "scatter", "parent_id": "p1", "center_xy": [36, 40]},
            {"kind": "scatter", "parent_id": "p1", "center_xy": [44, 48]},
        ],
        "axes": [],
    }
    loss, metrics = route_c_objective(out, strong_target, rgb)
    assert torch.isfinite(loss) and "legend_match" in metrics
    loss.backward()
    assert m_v5.legend_matcher.leg_proj.weight.grad is not None
    assert m_v5.scatter_head.patch_fuse[-1].weight.grad is not None

    # 5. Verify production pure-vision ISeg config stays synchronized with paper provenance.
    v5_cfg = json.loads((REPO_ROOT / "ISeg/configs/iseg.json").read_text())
    prov = json.loads((REPO_ROOT / "manifests/paper_weight_provenance.json").read_text())["models"]["iseg"]
    assert v5_cfg["model_version"] == "ISeg"
    assert v5_cfg["vlm_variant"] == "none" and v5_cfg["attach_vlm_lora"] is False
    assert v5_cfg["scatter_patch_appear"] is True and v5_cfg["enable_legend_matcher"] is True
    assert isinstance(v5_cfg["allow_new_head_init"], bool)
    assert prov["vlm_variant"] == "none" and len(prov["sha256"]) == 64
    resolve_route_c_weights(v5_cfg["loss_weights"])
