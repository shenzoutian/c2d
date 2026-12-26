"""CPU unit tests for 2026-12-14 P0/P1/P2 architectural convergence and generalization upgrades."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import qwen
from ISeg.ISeg_f2d.route_c_export import _bar_endpoints_from_box, route_c_native_predictions
from ISeg.ISeg_f2d.route_c_refine import align_clusters_to_slots, kmeans_pp_rgb
from ISeg.scr.iseg.model.iseg_route_c import ROUTE_C_ARCHITECTURE
from scr.cv_measure.calibration.numeric import calibrate_axis, number
from scr.cv_measure.geometry.curve import extract_curve_trace
from scr.cv_measure.geometry.curve_tabular import build_curve_tabular_rows
from scr.metric.starry_reference import _axis_transform
from scr.route import assembly
from scr.route.config import PROJECT, load_config
from scr.route.contracts.masks import NO_LEGEND_SYMBOL
from scr.route.semantic_graph import build_semantic_record
from scr.route.tick_recheck import select_numeric_anchors


def _verified_curve_binding(mask_key="c0.geometry", group_id="series-0"):
    return dict(status="mask_instance_verified", image_source="ISeg", mask_key=mask_key, group_id=group_id)


def test_p0_crop_confidence_wired_and_skipped_vlm_inverted_axis_held(tmp_path, monkeypatch):
    # 1. Pipeline assembly wires config.crop.confidence into crop_options.
    import ISeg.ISeg_f2d
    import scr.vlm.client
    import scr.vlm.runtime

    monkeypatch.setattr(ISeg.ISeg_f2d, "ISegPredictor", lambda *a, **kw: object())
    monkeypatch.setattr(scr.vlm.runtime, "VLMRuntime", lambda *a, **kw: object())
    monkeypatch.setattr(scr.vlm.client, "VLMHTTPClient", lambda *a, **kw: object())
    cfg = load_config()
    cfg.crop.confidence = 0.37
    pipe = assembly.build_pipeline(cfg, tmp_path)
    assert pipe.crop_options["min_confidence"] == pytest.approx(0.37)

    # 2. Any synthetic/skipped-VLM audit cannot bypass allow_declared_inverted=False on an inverted axis.
    inv_axis = dict(
        axis_id="y",
        dimension="y",
        side="left",
        scale_type="linear",
        increasing_towards="down",
        tick_labels_order="top_to_bottom",
        tick_labels=["0", "50", "100"],
        sequence_complete=True,
        annotations=[],
        tick_audit=dict(
            status="reviewed",
            skipped_vlm_tick_audit=True,
            original_labels=["0", "50", "100"],
            missing_source_indices=[],
            slots=[
                dict(position=20.0, status="anchor", text="0", source_index=0),
                dict(position=70.0, status="anchor", text="50", source_index=1),
                dict(position=120.0, status="anchor", text="100", source_index=2),
            ],
        ),
    )
    ev = dict(status="bound", positions=[20.0, 70.0, 120.0])
    held = calibrate_axis(inv_axis, ev, allow_declared_inverted=False)
    assert held["status"] == "held" and held["reason"] == "declared_inverted_axis_requires_opt_in"
    opted = calibrate_axis(inv_axis, ev, allow_declared_inverted=True)
    assert opted["status"] == "valid"


def test_p0_dual_axis_deterministic_disambiguation_and_bar_subpixel_endpoints():
    # 1. Labeled scientific dual-Y figure binds Temperature -> left Y and Pressure -> right Y cleanly.
    dual_coord = dict(
        axes=[
            dict(
                axis_id="y_l",
                dimension="y",
                side="left",
                title="Temperature",
                unit_raw="°C",
                scale_type="linear",
                increasing_towards="up",
                tick_labels_order="top_to_bottom",
                tick_labels=["100", "0"],
                sequence_complete=True,
                annotations=[],
            ),
            dict(
                axis_id="y_r",
                dimension="y",
                side="right",
                title="Pressure",
                unit_raw="MPa",
                scale_type="linear",
                increasing_towards="up",
                tick_labels_order="top_to_bottom",
                tick_labels=["5", "0"],
                sequence_complete=True,
                annotations=[],
            ),
            dict(
                axis_id="x_b",
                dimension="x",
                side="bottom",
                title="Time",
                unit_raw="min",
                scale_type="linear",
                increasing_towards="right",
                tick_labels_order="left_to_right",
                tick_labels=["0", "10"],
                sequence_complete=True,
                annotations=[],
            ),
        ],
        systems=[
            dict(coordinate_id="sys_left", x_axis_id="x_b", y_axis_id="y_l"),
            dict(coordinate_id="sys_right", x_axis_id="x_b", y_axis_id="y_r"),
        ],
        complete=True,
        issues=[],
    )
    index = dict(
        sample_id="p000",
        entries=[dict(entry_id="e_temp"), dict(entry_id="e_pres")],
        parents=[
            dict(parent_id="g0", entry_id="e_temp", kind="curve", children=[dict(child_id="c_temp")]),
            dict(parent_id="g1", entry_id="e_pres", kind="curve", children=[dict(child_id="c_pres")]),
        ],
    )
    legend_items = [
        dict(
            predicted_entry_id="e_temp",
            symbol_observation=dict(
                observation=dict(
                    status="readable",
                    uniqueness="unique",
                    observed_text="Temperature (°C)",
                    candidate_texts=[],
                    color=dict(description="red", rgb_hint="#d00000"),
                    reason=None,
                )
            ),
        ),
        dict(
            predicted_entry_id="e_pres",
            symbol_observation=dict(
                observation=dict(
                    status="readable",
                    uniqueness="unique",
                    observed_text="Reactor Pressure (MPa)",
                    candidate_texts=[],
                    color=dict(description="blue", rgb_hint="#0044cc"),
                    reason=None,
                )
            ),
        ),
    ]
    sem = build_semantic_record(
        index,
        legend_items,
        dict(types=["curve"], other_types=[], complete=True, issues=[]),
        dual_coord,
        images_id="dual_labeled.png",
        image_son_id="p000",
        geometry=dict(instances=[dict(children=[dict(child_id="c_temp"), dict(child_id="c_pres")])]),
    )
    by_comp = {b["component_id"]: b["binding"]["coordinate_id"] for b in sem["coordinate"]["bindings"]}
    assert by_comp == {"c_temp": "sys_left", "c_pres": "sys_right"}
    assert not any(it.get("note") == "dual_axis_secondary_unassigned" for it in sem["coordinate"]["issues"])

    # 2. Subpixel transverse bar endpoints & occlusion telemetry preserved without integer rounding loss.
    ends, span = _bar_endpoints_from_box(
        "vertical",
        [10.2, 20.5, 18.8, 70.25],
        [0.92, 0.12],
        (100, 100),
        pred_endpoints_xy=[[13.4, 21.0], [15.7, 70.0]],
    )
    assert span == pytest.approx(49.75)
    assert ends[0]["point_xy"] == pytest.approx([13.4, 20.5])
    assert ends[0]["prediction_xy"] == pytest.approx([13.4, 21.0])
    assert ends[0]["occluded_cap_candidate"] is False
    assert ends[1]["point_xy"] == pytest.approx([15.7, 70.25])
    assert ends[1]["occluded_cap_candidate"] is True


def test_p1_layering_boundaries_and_shared_kmeans_hungarian():
    # 1. ISeg.scr.iseg (model/data/training) must have zero imports from ISeg.ISeg_f2d.
    iseg_core_root = PROJECT.parent / "ISeg" / "scr" / "iseg"
    for sub in ("model", "data", "training"):
        for py_path in (iseg_core_root / sub).glob("*.py"):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("ISeg.ISeg_f2d"), f"Upward import in {py_path}: {node.module}"

    # 2. scr/metric/chartinfo.py must have zero imports from scr.route.reporting.
    chartinfo_path = PROJECT / "scr" / "metric" / "chartinfo.py"
    tree = ast.parse(chartinfo_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "reporting" not in node.module

    # 3. Unified kmeans_pp_rgb + align_clusters_to_slots separates 2 color groups and maps slots 1-to-1.
    feats = np.array([[0.9, 0.1, 0.1], [0.88, 0.12, 0.1], [0.1, 0.2, 0.9], [0.12, 0.18, 0.88]], dtype=np.float32)
    mem = np.zeros((4, 5), dtype=np.float32)
    mem[:2, 3] = 0.85
    mem[2:, 1] = 0.85
    _cents, labels = kmeans_pp_rgb(feats, 2)
    slot_map = align_clusters_to_slots(labels, 2, [1, 3], mem)
    mapped = [slot_map[int(l)] for l in labels]
    assert mapped == [3, 3, 1, 1]


def test_p2_portability_combo_legend_matching_and_curve_generalizations(monkeypatch):
    # 1. Portable relative paths in configs/default.json and F2D_PYTHON env override.
    raw_cfg_text = (PROJECT / "configs" / "default.json").read_text(encoding="utf-8")
    assert "/home/hoo" not in raw_cfg_text
    roles = load_config().datasets.roles()
    assert Path(roles["benchmark"]).is_absolute()
    monkeypatch.setenv("F2D_PYTHON", "/custom/venv/bin/python")
    assert str(qwen.resolve_python()) == "/custom/venv/bin/python"

    # 2. Combo chart (1 curve + 2 scatter series = 3 total parents) still refines the 2 scatter series via legend prototypes!
    h, w, k = 80, 100, 6
    rgb = np.ones((h, w, 3), dtype=np.float32)
    # Legend 0 (red scatter), Legend 1 (blue scatter), Legend 2 (black curve)
    rgb[10:16, 75:85] = [0.85, 0.10, 0.10]
    rgb[22:28, 75:85] = [0.10, 0.20, 0.85]
    rgb[34:40, 75:85] = [0.10, 0.10, 0.10]
    # Scatter markers on canvas: 2 red, 2 blue, but membership_logits collapsed to slot 1!
    pts = [(25, 35), (35, 40), (55, 50), (65, 55)]
    for (cx, cy), col in zip(pts, ([0.85, 0.10, 0.10], [0.85, 0.10, 0.10], [0.10, 0.20, 0.85], [0.10, 0.20, 0.85])):
        rgb[cy - 2 : cy + 3, cx - 2 : cx + 3] = col

    class_logits = torch.full((k, 4), -4.0)
    class_logits[:, 0] = 4.0
    class_logits[0] = torch.tensor([-4.0, 4.0, -4.0, -4.0])  # curve
    class_logits[1] = torch.tensor([-4.0, -4.0, 4.0, -4.0])  # scatter A
    class_logits[2] = torch.tensor([-4.0, -4.0, 4.0, -4.0])  # scatter B
    scat_mem = torch.full((4, k + 1), -3.0)
    scat_mem[:2, 1] = 2.0
    scat_mem[:2, 2] = 1.9
    scat_mem[2:, 1] = 2.0  # collapsed argmax onto slot 1, slightly favoring slot 2 over first two points
    scat_mem[2:, 2] = 1.95
    proto_logits = torch.full((3, k + 1), -4.0)
    proto_logits[0, 1] = 3.0  # red legend -> slot 1
    proto_logits[1, 2] = 3.0  # blue legend -> slot 2
    proto_logits[2, 0] = 3.0  # black legend -> slot 0 (curve)
    fg = torch.full((h, w), -4.0)
    fg[60, 20:70] = 4.0
    rgb[60, 20:70] = [0.10, 0.10, 0.10]

    out = {
        "architecture": ROUTE_C_ARCHITECTURE,
        "size": (h, w),
        "parent": {
            "class_logits": class_logits,
            "existence": torch.logsumexp(class_logits[:, 1:], dim=-1) - class_logits[:, 0],
            "type_logits": class_logits[:, 1:],
            "has_markers_logits": torch.full((k,), -4.0),
        },
        "axis": {"spine": torch.full((h, w), -4.0), "tick_fields": torch.full((3, h, w), -4.0), "union": torch.full((h, w), -4.0)},
        "plot": {"box": torch.tensor([12.0, 10.0, 90.0, 70.0]), "confidence": torch.tensor(0.95)},
        "legend": {
            "boxes_xyxy": torch.tensor([[75.0, 10.0, 85.0, 16.0], [75.0, 22.0, 85.0, 28.0], [75.0, 34.0, 85.0, 40.0]]),
            "centers_xy": torch.tensor([[80.0, 13.0], [80.0, 25.0], [80.0, 37.0]]),
            "scores": torch.tensor([3.0, 3.0, 3.0]),
            "prototype_logits": proto_logits,
        },
        "bars": {
            "existence": torch.tensor([-4.0]),
            "boxes_xyxy": torch.zeros((1, 4)),
            "orientation_logits": torch.zeros(1),
            "endpoints_xy": torch.zeros((1, 2, 2)),
            "endpoint_visibility": torch.zeros((1, 2)),
            "membership_logits": torch.zeros((1, k + 1)),
        },
        "scatters": {
            "existence": torch.full((4,), 4.0),
            "centers_xy": torch.tensor(pts, dtype=torch.float32),
            "radii": torch.full((4,), 2.5),
            "membership_logits": scat_mem,
        },
        "curves": {"foreground_logits": fg, "series_logits_s2": torch.zeros((k, h // 2, w // 2))},
    }
    native = route_c_native_predictions(out, "combo_01", rgb_np=(rgb * 255.0).astype(np.uint8))
    scat_parents = [c["parent_id"] for c in native["children"] if c["kind"] == "scatter"]
    assert scat_parents == ["series-1", "series-1", "series-2", "series-2"]

    # 3a. Dotted curve rescue (each dot is 2x2 = 4 px < 8 px).
    dotted = np.zeros((60, 120), dtype=np.uint8)
    for x in range(15, 105, 10):
        y = int(round(20 + 0.2 * x))
        dotted[y : y + 2, x : x + 2] = 255
    res_dot = extract_curve_trace(
        dotted > 0, (dotted > 0).astype(np.float32),
        target_id="c0.geometry", series_id="series-0", binding=_verified_curve_binding()
    )
    assert res_dot.geometry_kind == "trace" and res_dot.quality.get("dotted_component_rescue") is True
    assert len(res_dot.source_points_px) >= 9

    # 3b. Predominantly vertical profile x = g(y).
    vert = np.zeros((120, 60), dtype=np.uint8)
    for y in range(15, 105):
        x = int(round(30 + 3.0 * math.sin(y / 15.0)))
        vert[y, x : x + 2] = 255
    res_vert = extract_curve_trace(
        vert > 0, (vert > 0).astype(np.float32),
        target_id="c0.geometry", series_id="series-0", binding=_verified_curve_binding()
    )
    assert res_vert.quality["trace_axis"] == "y" and len(res_vert.source_points_px) >= 85
    vert_rows = [dict(x=px, y=py, measurement_valid=True) for px, py in res_vert.source_points_px]
    tab_vert = build_curve_tabular_rows(vert_rows)
    assert tab_vert["method"] == "dual_view_parametric_rdp.v1" and tab_vert["tabular_count"] >= 4

    # 3c. Closed-loop / hysteresis curve preserves both upper & lower branches without multi-path error.
    loop = np.zeros((100, 140), dtype=np.uint8)
    for deg in range(360):
        rad = math.radians(deg)
        lx = int(round(70 + 45 * math.cos(rad)))
        ly = int(round(50 + 22 * math.sin(rad)))
        loop[ly - 1 : ly + 2, lx - 1 : lx + 2] = 255
    res_loop = extract_curve_trace(
        loop > 0, (loop > 0).astype(np.float32),
        target_id="c0.geometry", series_id="series-0", binding=_verified_curve_binding()
    )
    assert res_loop.quality.get("closed_loop") is True
    assert "assigned_entity_contains_multiple_paths" not in res_loop.quality.get("review_reasons", [])
    loop_rows = [dict(x=px, y=py, measurement_valid=True) for px, py in res_loop.source_points_px]
    tab_loop = build_curve_tabular_rows(loop_rows)
    ys_tab = [r["y"] for r in tab_loop["rows"]]
    assert min(ys_tab) < 35.0 and max(ys_tab) > 65.0


def test_p2_numeric_tick_formats_scientific_units_and_exclusions_preserved():
    # 1. Natural log, powers of 2, vulgar fractions, and domain-safe rejections.
    assert number("e²") == pytest.approx(math.exp(2))
    assert number("e^-1") == pytest.approx(math.exp(-1))
    assert number("exp(1.5)") == pytest.approx(math.exp(1.5))
    assert number("2¹⁰") == pytest.approx(1024.0)
    assert number("2^-3") == pytest.approx(0.125)
    assert number("½") == pytest.approx(0.5)
    assert number("-¾") == pytest.approx(-0.75)
    # Domain-safe rejections MUST remain None.
    assert number("1,000") is None
    assert number("3,6") is None
    assert number("20K") is None
    assert number("10kV") is None

    # 2. Expanded physical units in starry_reference.py (pressure, wavelength, energy, frequency, concentration).
    t_pres = _axis_transform("pressure", "Pa", dict(raw=dict(title="Pressure (MPa)", unit_raw="MPa")))
    assert t_pres is not None and t_pres["scale"] == pytest.approx(1e6)
    t_wave = _axis_transform("wavelength", "m", dict(raw=dict(title="Wavelength (nm)", unit_raw="nm")))
    assert t_wave is not None and t_wave["scale"] == pytest.approx(1e-9)
    t_conc = _axis_transform("concentration", "mol/L", dict(raw=dict(title="Concentration", unit_raw="mmol/L")))
    assert t_conc is not None and t_conc["scale"] == pytest.approx(1e-3)

    # 3. Exclusion 1 invariant: select_numeric_anchors still retains at most 2 outer anchor points.
    axis = dict(
        axis_id="x",
        dimension="x",
        side="bottom",
        scale_type="linear",
        increasing_towards="right",
        tick_labels_order="left_to_right",
        tick_labels=["0", "10", "20", "30"],
        sequence_complete=True,
        annotations=[],
    )
    audit = dict(
        status="reviewed",
        original_labels=["0", "10", "20", "30"],
        missing_source_indices=[],
        slots=[
            dict(position=20.0, status="anchor", text="0", source_index=0, confidence="high"),
            dict(position=60.0, status="anchor", text="10", source_index=1, confidence="high"),
            dict(position=100.0, status="anchor", text="20", source_index=2, confidence="high"),
            dict(position=140.0, status="anchor", text="30", source_index=3, confidence="high"),
        ],
    )
    selected_audit, receipt = select_numeric_anchors(axis, audit)
    anchors = [s for s in selected_audit["slots"] if s["status"] == "anchor"]
    assert len(anchors) == 2 and [a["text"] for a in anchors] == ["0", "30"]
    assert receipt["selected_slot_ids"] == ["slot_0", "slot_3"]
