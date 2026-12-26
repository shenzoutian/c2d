"""Pure CPU unit tests for P0 Route-C Stage B-2 + WP1 gutter anchoring + native legend binding."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from ISeg.ISeg_f2d.export import export_prediction
from ISeg.ISeg_f2d.route_c_export import ROUTE_C_LEGEND_SYMBOL_SOURCE, route_c_native_predictions
from ISeg.ISeg_f2d.storage import Archive
from ISeg.scr.iseg.model.iseg_route_c import ROUTE_C_ARCHITECTURE
from scr.cv_measure import extract_geometry, measure
from scr.cv_measure.axis.whole import bind_axes
from scr.route.association import associate
from scr.route.contracts.masks import NO_LEGEND_SYMBOL, validate_masks
from scr.route.legend_binding import bind_legend_entries, mask_origin, observe_legend_entries
from scr.route.publication import publish
from scr.route.scope import apply_scope
from scr.route.semantic_graph import build_semantic_record
from scr.route.tick_recheck import recover_numeric_anchors_ransac


def _synthetic_route_c_output(*, size=(200, 300), monochrome=False):
    """Build a synthetic Route-C forward output with 2 colored bars, 2 curves, 2 legends, and borderless gutters."""
    h, w = size
    rgb = np.ones((h, w, 3), dtype=np.float32)  # white background

    # Plot region: x in [60, 260], y in [20, 150]
    plot_box = [60.0, 20.0, 260.0, 150.0]

    # Draw crisp y-axis tick labels in left gutter (x in [25, 45]) at y = 30, 70, 110, 150
    for cy in (30, 70, 110, 150):
        rgb[cy - 3 : cy + 4, 28:46] = 0.0
    # Draw crisp x-axis tick labels in bottom gutter (y in [160, 174]) at x = 90, 150, 210
    for cx in (90, 150, 210):
        rgb[160:172, cx - 8 : cx + 8] = 0.0

    # Two distinct colored vertical bars resting on y=150 (0 baseline):
    # Series 0 (red) bar at x=[80, 100], y=[70.35, 150.0] -> exact height = 79.65 px
    # Series 1 (blue) bar at x=[140, 160], y=[110.25, 150.0] -> exact height = 39.75 px
    c0 = np.array([0.85, 0.10, 0.10], dtype=np.float32)
    c1 = np.array([0.85, 0.10, 0.10], dtype=np.float32) if monochrome else np.array([0.10, 0.25, 0.90], dtype=np.float32)
    rgb[70:150, 80:100] = c0
    rgb[110:150, 140:160] = c1

    # Two legend swatches at top-right: (220..232, 24..34) red, (220..232, 42..52) blue
    rgb[24:34, 220:232] = c0
    rgb[42:52, 220:232] = c1

    num_slots = 4
    existence = torch.tensor([4.0, 4.0, -4.0, -4.0])
    type_logits = torch.tensor([
        [0.0, 0.0, 5.0],  # slot 0: bar
        [0.0, 0.0, 5.0],  # slot 1: bar
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    class_logits = torch.tensor([
        [-4.0, -2.0, -2.0, 4.0],
        [-4.0, -2.0, -2.0, 4.0],
        [4.0, -2.0, -2.0, -2.0],
        [4.0, -2.0, -2.0, -2.0],
    ])
    has_markers = torch.full((num_slots,), -4.0)

    # Bar proposals: 2 genuine bars (slightly off by 4 px on top cap so RGB snapping refines them!) + 1 split duplicate + 1 out-of-plot bar
    bar_boxes = torch.tensor([
        [80.0, 74.0, 100.0, 148.0],   # bar 0 (top off by +4 px, bot off by -2 px -> RGB snaps to 70.5 / 149.5)
        [81.0, 76.0, 99.0, 147.0],    # split duplicate of bar 0 (should be suppressed!)
        [140.0, 106.0, 160.0, 148.0], # bar 1 (top off by -4 px -> RGB snaps to 109.5 / 149.5)
        [5.0, 5.0, 20.0, 40.0],       # outside plot_xyxy (should be filtered!)
    ])
    bar_scores = torch.tensor([4.0, 2.0, 3.8, 3.5])
    # Deliberately give bar 0 strong slot-0 logit and bar 1 strong slot-1 logit (plus small unknown).
    bar_mem = torch.tensor([
        [5.0, -2.0, -2.0, -2.0, -3.0],
        [4.0, -2.0, -2.0, -2.0, -3.0],
        [-2.0, 5.0, -2.0, -2.0, -3.0],
        [3.0, -2.0, -2.0, -2.0, -3.0],
    ])
    bar_ori = torch.tensor([-3.0, -3.0, -3.0, -3.0])  # vertical (< 0)
    bar_ends = torch.zeros((4, 2, 2))
    bar_vis = torch.full((4, 2), -1.0)  # deliberately low visibility logit to test cap survival!

    # Borderless chart: empty axis spine & empty tick_fields -> ONLY WP1 gutter ink-bands provide ticks!
    spine_xy = torch.full((1, 2, h, w), -6.0)
    spine = torch.full((h, w), -6.0)
    tick_fields = torch.full((3, h, w), -6.0)
    union = torch.full((h, w), -6.0)

    # Legend boxes (order reversed from slots to verify Hungarian RGB matching binds each to its true color!)
    leg_boxes = torch.tensor([
        [220.0, 42.0, 232.0, 52.0],  # blue -> should bind to series-1
        [220.0, 24.0, 232.0, 34.0],  # red -> should bind to series-0
    ])
    leg_centers = torch.tensor([[226.0, 47.0], [226.0, 29.0]])
    leg_scores = torch.tensor([4.5, 4.2])

    padded_h, padded_w = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    output = dict(
        architecture=ROUTE_C_ARCHITECTURE,
        size=(h, w),
        parent=dict(
            existence=existence,
            type_logits=type_logits,
            class_logits=class_logits,
            has_markers_logits=has_markers,
        ),
        plot=dict(box=torch.tensor(plot_box), confidence=torch.tensor(0.98)),
        axis=dict(spine_xy=spine_xy, spine=spine, tick_fields=tick_fields, union=union),
        legend=dict(boxes_xyxy=leg_boxes, centers_xy=leg_centers, scores=leg_scores),
        bars=dict(
            existence=bar_scores,
            boxes_xyxy=bar_boxes,
            membership_logits=bar_mem,
            orientation_logits=bar_ori,
            endpoints_xy=bar_ends,
            endpoint_visibility=bar_vis,
        ),
        scatters=dict(
            existence=torch.zeros(0),
            centers_xy=torch.zeros((0, 2)),
            radii=torch.zeros(0),
            membership_logits=torch.zeros((0, num_slots + 1)),
        ),
        curves=dict(
            foreground_logits=torch.full((h, w), -6.0),
            series_logits_s2=torch.zeros((num_slots, padded_h // 2, padded_w // 2)),
        ),
    )
    return output, rgb


def test_route_c_wp2_bar_snapping_gutter_ticks_and_legend_matching(tmp_path):
    output, rgb = _synthetic_route_c_output(monochrome=False)
    index = export_prediction(output, tmp_path / "raw", "chart01", child_threshold=0.5, support_threshold=0.5, rgb_np=rgb)
    validate_masks(index)

    # 1. Exactly 2 bars survived (out-of-plot bar & split duplicate removed!)
    by_parent = {p["parent_id"]: p for p in index["parents"]}
    assert set(by_parent) == {"series-0", "series-1"}
    assert len(by_parent["series-0"]["children"]) == 1
    assert len(by_parent["series-1"]["children"]) == 1

    # 2. Both series matched their true colored legend swatch (even though legend_boxes were reversed!).
    by_entry = {e["entry_id"]: e for e in index["entries"]}
    assert by_entry["series-0"]["symbol_status"] == "computed"
    assert by_entry["series-0"]["symbol_source"] == ROUTE_C_LEGEND_SYMBOL_SOURCE
    assert by_entry["series-0"]["legend_match"]["box_xyxy"] == [220.0, 24.0, 232.0, 34.0]
    assert by_entry["series-1"]["symbol_status"] == "computed"
    assert by_entry["series-1"]["legend_match"]["box_xyxy"] == [220.0, 42.0, 232.0, 52.0]

    # 3. WP2 RGB snapping snapped bar 0 top cap from 74.0 -> ~69.5 and bottom from 148.0 -> ~149.5!
    c0 = by_parent["series-0"]["children"][0]
    y_top = c0["endpoints"][0]["point_xy"][1]
    y_bot = c0["endpoints"][1]["point_xy"][1]
    assert abs(y_top - 69.5) <= 1.0
    assert abs(y_bot - 149.5) <= 1.0

    # 4. WP1 gutter tick peaks discovered left (4 ticks: ~30, 70, 110, 150) & bottom (3 ticks: ~90, 150, 210) on borderless chart!
    gutter = index["axis_tick"]["gutter_tick_sides"]
    assert "left" in gutter and len(gutter["left"]["positions"]) == 4
    assert np.allclose(gutter["left"]["positions"], [30.0, 70.0, 110.0, 150.0], atol=1.5)
    assert "bottom" in gutter and len(gutter["bottom"]["positions"]) == 3
    assert np.allclose(gutter["bottom"]["positions"], [90.0, 150.0, 210.0], atol=1.5)


def test_route_c_monochrome_legends_stay_honestly_unavailable(tmp_path):
    output, rgb = _synthetic_route_c_output(monochrome=True)
    index = export_prediction(output, tmp_path / "mono", "mono01", child_threshold=0.5, support_threshold=0.5, rgb_np=rgb)
    validate_masks(index)
    # Identical colors across 2 series & 2 legend boxes -> zero color margin -> must stay unavailable!
    assert all(e["symbol_status"] == "unavailable" and e["symbol_source"] == NO_LEGEND_SYMBOL for e in index["entries"])


def test_route_c_multi_curve_softmax_partition_preserves_foreground(tmp_path):
    output, rgb = _synthetic_route_c_output()
    h, w = output["size"]
    # Replace parents with 2 curve slots.
    output["parent"]["type_logits"][0] = torch.tensor([5.0, 0.0, 0.0])
    output["parent"]["type_logits"][1] = torch.tensor([5.0, 0.0, 0.0])
    output["bars"]["existence"] = torch.full((4,), -6.0)
    fg = torch.full((h, w), -6.0)
    # Curve 0 along y=50..52, Curve 1 along y=100..102 inside plot x=[70..250], plus stray legend stroke at x=[10..30]
    fg[50:53, 70:250] = 0.85  # sigmoid(0.85) = 0.70 (would vanish under old fg*sigmoid<0.5 if sel_sigmoid=0.6!)
    fg[100:103, 70:250] = 0.85
    fg[10:12, 10:30] = 4.0  # outside plot_xyxy -> clipped away
    output["curves"]["foreground_logits"] = fg
    sel = torch.zeros_like(output["curves"]["series_logits_s2"])
    sel[0, 20:35, :] = 0.4  # sigmoid(0.4) = 0.60, softmax wins at y=50
    sel[1, 45:60, :] = 0.4  # softmax wins at y=100
    output["curves"]["series_logits_s2"] = sel

    native = route_c_native_predictions(output, "curves01", rgb_np=None)
    children = {c["parent_id"]: c for c in native["children"] if c["kind"] == "curve"}
    assert set(children) == {"series-0", "series-1"}
    from ISeg.scr.iseg.data.iseg_v1 import mask_array
    m0 = mask_array(children["series-0"]["geometry_mask"], (h, w))
    m1 = mask_array(children["series-1"]["geometry_mask"], (h, w))
    assert m0[51, 120] and not m1[51, 120]
    assert m1[101, 120] and not m0[101, 120]
    assert not m0[10, 15] and not m1[10, 15]


def test_wp1_gutter_bind_axes_invariance_and_ransac_recovery_and_full_publish(tmp_path):
    output, rgb = _synthetic_route_c_output(monochrome=False)
    img_path = tmp_path / "chart.png"
    Image.fromarray((rgb * 255).astype(np.uint8)).save(img_path)
    img_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

    index = export_prediction(output, tmp_path / "raw", "chart01", child_threshold=0.5, support_threshold=0.5, rgb_np=rgb)
    index["provenance"] = dict(
        backend="iseg",
        model_version="ISeg",
        checkpoint_sha256="a" * 64,
        model_config_sha256="b" * 64,
        image_sha256=img_sha,
    )
    assert mask_origin(index)["mode"] == "ISeg_inference"

    # Scope through apply_scope (with full valid mask; also test clipped region removes out-of-scope gutter ticks).
    valid_path = tmp_path / "valid.png"
    Image.fromarray(np.full((200, 300), 255, dtype=np.uint8), mode="L").save(valid_path)
    scoped = apply_scope(index, tmp_path / "raw", valid_path, tmp_path / "masks")
    geometry = extract_geometry(scoped, tmp_path / "masks")
    assert "left" in geometry["gutter_tick_sides"] and "bottom" in geometry["gutter_tick_sides"]

    y_axis = dict(
        axis_id="y0",
        dimension="y",
        side="left",
        title="Value",
        unit_raw=None,
        scale_type="linear",
        increasing_towards="up",
        tick_labels_order="top_to_bottom",
        tick_labels=["120", "80", "40", "0"],
        sequence_complete=True,
        annotations=[],
        category_groups=[],
    )
    x_axis = dict(
        axis_id="x0",
        dimension="x",
        side="bottom",
        title="Group",
        unit_raw=None,
        scale_type="categorical",
        increasing_towards="unknown",
        tick_labels_order="left_to_right",
        tick_labels=["A", "B", "C"],
        sequence_complete=True,
        annotations=[],
        category_groups=[],
    )

    # 1. Unreviewed non-review bind_axes must stay held (no silent bypass!).
    unreviewed = bind_axes(
        geometry["_coordinate_mask"],
        [x_axis, y_axis],
        geometry["axes"],
        for_tick_review=False,
        tick_mask=geometry.get("_tick_mask"),
        gutter_tick_sides=geometry.get("gutter_tick_sides"),
    )
    assert unreviewed["y0"]["status"] == "held"

    # 2. During tick review, borderless chart binds cleanly via WP1 gutter ticks!
    for_review = bind_axes(
        geometry["_coordinate_mask"],
        [x_axis, y_axis],
        geometry["axes"],
        for_tick_review=True,
        tick_mask=geometry.get("_tick_mask"),
        gutter_tick_sides=geometry.get("gutter_tick_sides"),
    )
    assert for_review["y0"]["status"] == "bound" and len(for_review["y0"]["positions"]) == 4
    assert for_review["x0"]["status"] == "bound" and len(for_review["x0"]["positions"]) == 3

    # 3. Simulate VLM audit failure on y0 -> WP1 zero-fake-position RANSAC recovers exact measured slots!
    failed_audit = dict(
        status="failed",
        original_labels=list(y_axis["tick_labels"]),
        missing_source_indices=[],
        slots=[dict(position=p, status="uncertain", text="nan", source_index=None) for p in for_review["y0"]["positions"]],
    )
    recovered_y, ransac_rec = recover_numeric_anchors_ransac(y_axis, failed_audit, for_review["y0"]["positions"], for_review["y0"])
    assert ransac_rec["decision"] == "recovered_on_measured_slots"
    assert recovered_y["status"] == "reviewed"
    assert [s["text"] for s in recovered_y["slots"]] == ["120", "80", "40", "0"]

    # Check inverted axis is NEVER auto-recovered by RANSAC.
    inverted_y = dict(y_axis, tick_labels=["0", "40", "80", "120"])
    inv_audit = dict(failed_audit, original_labels=["0", "40", "80", "120"])
    inv_out, inv_rec = recover_numeric_anchors_ransac(inverted_y, inv_audit, for_review["y0"]["positions"], for_review["y0"])
    assert inv_out["status"] == "failed" and inv_rec is None

    # 4. Attach audited slots and run full legend observation -> semantic graph -> bind -> measure -> publish!
    y_axis["tick_audit"] = recovered_y
    y_axis["tick_labels"] = [s["text"] for s in recovered_y["slots"]]
    x_axis["tick_audit"] = dict(
        status="reviewed",
        original_labels=list(x_axis["tick_labels"]),
        missing_source_indices=[],
        slots=[
            dict(position=p, status="anchor", text=t, source_index=i)
            for i, (p, t) in enumerate(zip(for_review["x0"]["positions"], x_axis["tick_labels"]))
        ],
    )

    # Verify exact position invariance between review and measurement bind_axes!
    for_measure = bind_axes(
        geometry["_coordinate_mask"],
        [x_axis, y_axis],
        geometry["axes"],
        for_tick_review=False,
        tick_mask=geometry.get("_tick_mask"),
        gutter_tick_sides=geometry.get("gutter_tick_sides"),
    )
    assert for_measure["y0"]["positions"] == for_review["y0"]["positions"]
    assert for_measure["x0"]["positions"] == for_review["x0"]["positions"]

    class StubVLM:
        def observe_legend_symbol(self, *, focus, highlight):
            top = focus["symbol_support_bbox"][1]
            label = "Control" if top < 38 else "Treated"
            return dict(
                source_file_sha256s=[i["file_sha256"] for i in focus["source_images"]],
                context_file_sha256s=[i["file_sha256"] for i in focus["images"]],
                highlight_file_sha256s=[i["file_sha256"] for i in highlight["images"]],
                request_sha256="c" * 64,
                cache_hit=False,
                observation=dict(
                    observed_text=label,
                    candidate_texts=[],
                    color=dict(description="red" if label == "Control" else "blue", rgb_hint=None),
                    reason=None,
                    uniqueness="unique",
                    status="readable",
                ),
            )

    obs = observe_legend_entries(scoped, tmp_path / "masks", img_path, tmp_path / "legend", StubVLM())
    chart_type = dict(types=["bar"], other_types=[], complete=True, issues=[])
    coordinate = dict(
        axes=[x_axis, y_axis],
        systems=[dict(coordinate_id="coord_0", x_axis_id="x0", y_axis_id="y0")],
        complete=True,
        issues=[],
    )
    semantic = build_semantic_record(
        scoped,
        obs["legend_items"],
        chart_type,
        coordinate,
        images_id="chart.png",
        image_son_id="chart01",
        geometry=geometry,
    )
    bindings = bind_legend_entries(scoped, tmp_path / "masks", obs, semantic, tmp_path / "legend")
    associations = associate(scoped, tmp_path / "masks", semantic, bindings, geometry=geometry)
    assert all(a["evidence"]["measurement_identity_basis"] == "legend_and_coordinate" for a in associations)

    measurement = measure(geometry, semantic, associations)
    with Archive(tmp_path / "masks", scoped) as arch:
        from scr.cv_measure.geometry.support import union_support
        from scr.route.contracts.masks import index_mask_keys

        masks = {}
        for comp in measurement["components"]:
            parent = next(p for p in scoped["parents"] if p["parent_id"] == comp["group_id"])
            cids = {c["child_id"] for c in comp["geometry"]["children"]}
            ch = [c for c in parent["children"] if c["child_id"] in cids]
            comp["mask_keys"] = [k for c in ch for k in index_mask_keys(c)]
            masks[comp["instance_id"]] = union_support((arch[c["geometry_mask"]] for c in ch), scoped["shape"])

    published = publish(
        measurement,
        semantic,
        associations,
        scope=scoped["physical_scope"],
        masks=masks,
        axis_inventory=geometry["axes"],
        coordinate_evidence=measurement["coordinate_evidence"],
    )
    assert published["status"] == "complete"
    assert published["released_count"] == 2
    by_legend = {row["legend_text"]: row for comp in published["components"] for row in comp["rows"]}
    assert set(by_legend) == {"Control", "Treated"}
    # Control bar top at ~69.5, bottom at ~149.5 on y=[30..150 -> 120..0] => value ~ 80.5!
    assert by_legend["Control"]["category"] == "A" and abs(by_legend["Control"]["value"] - 80.0) <= 2.0
    assert by_legend["Treated"]["category"] == "B" and abs(by_legend["Treated"]["value"] - 40.0) <= 2.0


def test_p1_spine_corner_tick_suppression_keeps_protruding_corner_ticks():
    from ISeg.ISeg_f2d.route_c_export import _suppress_on_spine_tick_blobs

    h, w = 200, 300
    spine = torch.full((h, w), -8.0)
    spine_xy = torch.full((1, 2, h, w), -8.0)
    # Left y-spine at x=60 (y=40..160), top x-spine at y=40 (x=60..250), bottom x-spine at y=160 (x=60..250).
    spine[40:161, 60] = 6.0
    spine[40, 60:251] = 6.0
    spine[160, 60:251] = 6.0
    spine_xy[0, 1, 40:161, 60] = 6.0
    spine_xy[0, 0, 40, 60:251] = 6.0
    spine_xy[0, 0, 160, 60:251] = 6.0
    # Simulate a 3-px gap near the top-left corner of spine_xy[0] that tick_fields[2] fires on.
    spine_xy[0, 0, 40, 61:64] = -8.0
    spine[40, 61:64] = -8.0

    tick = torch.full((h, w), -8.0)
    # 1. Spurious top-left corner blob lying flat along top spine inside plot (x=60..66, y=40) -> MUST BE DROPPED.
    tick[40, 60:67] = 6.0
    # 2. Real outward tick at y=80 (x=55..60) -> MUST BE KEPT.
    tick[80, 55:61] = 6.0
    # 3. Real outward tick right at bottom-left corner y=160 (x=55..63) -> MUST BE KEPT.
    tick[160, 55:64] = 6.0

    axis = dict(spine=spine, spine_xy=spine_xy, tick_fields=torch.stack([torch.full((h, w), -8.0), torch.full((h, w), -8.0), tick], dim=0))
    cleaned = _suppress_on_spine_tick_blobs(axis, 0.5)
    kept = cleaned.sigmoid() >= 0.5
    assert not kept[40, 60:67].any()
    assert kept[80, 56].item()
    assert kept[160, 56].item()


def test_p1_vertical_gutter_isolates_innermost_tick_column_from_rotated_title():
    from ISeg.ISeg_f2d.route_c_export import _extract_gutter_ink_peaks_by_side

    h, w = 240, 320
    rgb = np.ones((h, w, 3), dtype=np.float32)
    # Plot box [100, 20, 300, 220].
    # Innermost tick labels at x=78..88 at 4 crisp y positions: 40, 100, 160, 210.
    for y in (40, 100, 160, 210):
        rgb[y - 3 : y + 4, 78:88] = 0.05
    # Rotated vertical y-axis title separated by a gap at x=45..58 with dense continuous ink!
    rgb[50:190, 45:58] = 0.05
    # Faint sparse stray dots between title and labels (col_ink ~ 0.015).
    rgb[80:83, 66:68] = 0.05

    sides = _extract_gutter_ink_peaks_by_side(rgb, [100.0, 20.0, 300.0, 220.0], (h, w))
    left = sides["left"]
    assert len(left) == 4
    for obs, exp in zip(left, (40.0, 100.0, 160.0, 210.0)):
        assert abs(obs - exp) <= 2.0


def test_p1_legend_guided_multi_curve_refines_noisy_logits_and_preserves_gray_curves():
    h, w = 200, 320
    padded_h, padded_w = 224, 320
    rgb = np.ones((h, w, 3), dtype=np.float32)
    # 3 distinct curves with anti-aliased fringes: purple (y=50), orange (y=100), green (y=150).
    colors = (
        np.array([0.40, 0.30, 0.65], dtype=np.float32),
        np.array([0.85, 0.45, 0.10], dtype=np.float32),
        np.array([0.15, 0.60, 0.35], dtype=np.float32),
    )
    ys_true = (50, 100, 150)
    fg = torch.full((h, w), -8.0)
    for y0, col in zip(ys_true, colors):
        rgb[y0 - 1 : y0 + 2, 40:260] = col
        # Add white-blended anti-aliased fringe + thick 9-px foreground halo.
        rgb[y0 - 2, 40:260] = 0.5 * col + 0.5
        rgb[y0 + 2, 40:260] = 0.5 * col + 0.5
        fg[y0 - 4 : y0 + 5, 40:260] = 6.0

    # Legend boxes with matching crisp colors in top-right (non-full-canvas).
    leg_boxes = [[270.0, 20.0, 292.0, 24.0], [270.0, 40.0, 292.0, 44.0], [270.0, 60.0, 292.0, 64.0]]
    for bx, col in zip(leg_boxes, colors):
        rgb[int(bx[1]) : int(bx[3]), int(bx[0]) : int(bx[2])] = col

    k = 4
    p_ex = torch.full((k,), -8.0)
    p_ex[:3] = 6.0
    p_ty = torch.zeros((k, 3))
    p_ty[:3, 0] = 8.0  # curve

    # Corrupt learned curve logits so slot 2 steals almost all of slot 0's curve!
    s2 = torch.full((k, padded_h // 2, padded_w // 2), 1.0)
    s2[0, 24:27, 20:35] = 3.0   # tiny anchor hint for slot 0 on purple
    s2[2, 20:32, 35:130] = 5.0  # slot 2 wrongly steals purple!
    s2[1, 46:55, 20:130] = 5.0  # slot 1 on orange
    s2[2, 71:80, 20:130] = 5.0  # slot 2 on green

    output = dict(
        architecture=ROUTE_C_ARCHITECTURE,
        size=(h, w),
        parent=dict(
            existence=p_ex,
            type_logits=p_ty,
            class_logits=torch.cat([torch.full((k, 1), -6.0), p_ty], dim=-1),
            has_markers_logits=torch.full((k,), -5.0),
        ),
        plot=dict(box=torch.tensor([30.0, 15.0, 265.0, 185.0]), confidence=torch.tensor(0.99)),
        legend=dict(
            scores=torch.tensor([6.0, 6.0, 6.0]),
            boxes_xyxy=torch.tensor(leg_boxes),
            centers_xy=torch.tensor([[281.0, 22.0], [281.0, 42.0], [281.0, 62.0]]),
        ),
        axis=dict(
            spine=torch.full((h, w), -8.0),
            spine_xy=torch.full((1, 2, h, w), -8.0),
            tick_fields=torch.full((3, h, w), -8.0),
            union=torch.full((h, w), -8.0),
        ),
        bars=dict(
            existence=torch.zeros(0),
            boxes_xyxy=torch.zeros((0, 4)),
            orientation_logits=torch.zeros(0),
            endpoint_visibility=torch.zeros((0, 2)),
            membership_logits=torch.zeros((0, k + 1)),
        ),
        scatters=dict(
            existence=torch.zeros(0),
            centers_xy=torch.zeros((0, 2)),
            radii=torch.zeros(0),
            membership_logits=torch.zeros((0, k + 1)),
        ),
        curves=dict(foreground_logits=fg, series_logits_s2=s2),
    )

    from ISeg.scr.iseg.data.iseg_v1 import mask_array

    native = route_c_native_predictions(output, "multi_curve_p1", rgb_np=rgb)
    by_parent = {c["parent_id"]: mask_array(c["geometry_mask"], (h, w)) for c in native["children"]}
    # Slot 0 MUST rescue purple at x=200 (where learned logit gave slot 2)!
    assert by_parent["series-0"][50, 200] and not by_parent["series-2"][50, 200]
    assert by_parent["series-1"][100, 200] and not by_parent["series-0"][100, 200]
    assert by_parent["series-2"][150, 200] and not by_parent["series-1"][150, 200]
    # White halo at y=46 (4 px off curve) MUST be stripped by ink purification!
    assert not by_parent["series-0"][46, 200]
    # All 3 parents MUST be matched to their exact legend boxes!
    assert all("symbol_mask" in p for p in native["parents"])


def test_p1_categorical_x_curve_emits_one_valid_row_per_category_slot(tmp_path):
    # Minimal mock archive with 1 horizontal curve spanning 3 categorical x slots.
    from ISeg.ISeg_f2d.contract import AXIS_SEMANTICS, FORMAT

    h, w = 120, 200
    curve = np.zeros((h, w), dtype=np.uint8)
    curve[40, 40:161] = 255  # y=40 across x=40..160
    axis = np.zeros((h, w), dtype=np.uint8)
    axis[20:101, 20] = 255
    axis[100, 20:181] = 255
    ckey, akey = "curve-0-0.geometry", "axis_tick.geometry"

    index = dict(
        format=FORMAT,
        sample_id="cat_curve",
        shape=[h, w],
        coordinate_space="view_pixels",
        parent_semantics="native_series_id",
        children_status="computed",
        provenance=dict(mock=True),
        entries=[dict(entry_id="series-0", entry_index=0, entry_score=0.99, symbol_status="unavailable", symbol_source=NO_LEGEND_SYMBOL, appearance={}, class_probabilities={})],
        parents=[dict(parent_id="series-0", entry_id="series-0", entry_index=0, kind="curve", entry_score=0.99, type_score=0.99,
                      children=[dict(child_id="curve-0-0", presence_score=0.99, parent_confidence=0.99, geometry_mask=ckey, visible_mask=ckey)])],
        axis_tick=dict(
            status="computed", semantics=AXIS_SEMANTICS, threshold=0.5, shape=[h, w], mask=akey,
            gutter_tick_sides=dict(
                left=dict(reference_normal=20.0, positions=[20.0, 100.0], slot_sources=["wp1_gutter_ink_centroid"] * 2,
                          plot_edge=20.0, opposite_edge=180.0, plot_along_span=[20.0, 100.0], method="test"),
                bottom=dict(reference_normal=100.0, positions=[50.0, 100.0, 150.0], slot_sources=["wp1_gutter_ink_centroid"] * 3,
                            plot_edge=100.0, opposite_edge=20.0, plot_along_span=[20.0, 180.0], method="test"),
            ),
        ),
    )
    geom = extract_geometry(index, tmp_path / "masks", masks={ckey: curve, akey: axis})
    x_axis = dict(
        axis_id="x0", dimension="x", side="bottom", title="Day", unit_raw=None, scale_type="categorical",
        increasing_towards="unknown", tick_labels_order="left_to_right", tick_labels=["Mon", "Tue", "Wed"],
        sequence_complete=True, annotations=[], category_groups=[],
        tick_audit=dict(status="reviewed", original_labels=["Mon", "Tue", "Wed"], missing_source_indices=[],
                        slots=[dict(position=p, status="anchor", text=t, source_index=i) for i, (p, t) in enumerate(zip([50.0, 100.0, 150.0], ["Mon", "Tue", "Wed"]))]),
    )
    y_axis = dict(
        axis_id="y0", dimension="y", side="left", title="Val", unit_raw=None, scale_type="linear",
        increasing_towards="up", tick_labels_order="top_to_bottom", tick_labels=["100", "0"],
        sequence_complete=True, annotations=[], category_groups=[],
        tick_audit=dict(status="reviewed", original_labels=["100", "0"], missing_source_indices=[],
                        slots=[dict(position=20.0, status="anchor", text="100", source_index=0, confidence="high"),
                               dict(position=100.0, status="anchor", text="0", source_index=1, confidence="high")]),
    )
    chart_type = dict(types=["curve"], other_types=[], complete=True, issues=[])
    coordinate = dict(axes=[x_axis, y_axis], systems=[dict(coordinate_id="c0", x_axis_id="x0", y_axis_id="y0")], complete=True, issues=[])
    legend_items = [dict(predicted_entry_id="series-0", symbol_observation=dict(error=NO_LEGEND_SYMBOL), error=NO_LEGEND_SYMBOL)]
    semantic = build_semantic_record(index, legend_items, chart_type, coordinate, images_id="cat.png", image_son_id="cat_curve", geometry=geom)
    assocs = [dict(
        target_id="curve-0-0", group_id="series-0", child_id="curve-0-0", kind="curve",
        entry_id="series-0", series_id="series-0", component_id="curve-0-0", subseries_id="curve-0-0",
        coordinate_id="c0", status="resolved", evidence=dict(source="test"),
    )]
    meas = measure(geom, semantic, assocs)
    assert meas["status"] == "measured"
    rows = meas["components"][0]["rows"]
    assert len(rows) == 3
    assert [r["x"]["text"] for r in rows] == ["Mon", "Tue", "Wed"]
    assert all(r["measurement_valid"] and abs(r["y"] - 75.0) <= 2.0 for r in rows)

