from copy import deepcopy

import pytest

from scr.metric.starry_reference import _axis_transform, _label_evidence, evaluate_starry, starry_summary


def evidence(label="Material A", x=(1.0, 2.0, 3.0), y=(0.1, 0.2, 0.3)):
    sid = "fig_S1"
    raw = dict(
        series_id=sid,
        prop_x="Temperature",
        prop_y="Electrical resistivity",
        unit_x="K",
        unit_y="ohm m",
        x=x,
        y=y,
    )
    visible = dict(
        series_id=sid,
        matched_label=label + "; filled circles",
        x=x,
        y=[v * 100 for v in y],
        unit_x="K",
        unit_y="ohm cm",
    )
    target = dict(
        source=dict(doi="10.1/test"),
        target_id="fig",
        quality=dict(pair_status="paired_visual_review"),
        series=[raw],
        display_reference=dict(series=[visible]),
        display_conversion_notes=dict(x=dict(scale=1, offset=0), y=dict(scale=100, offset=0)),
    )
    return dict(
        starry_targets=[target],
        starry_reviews={
            "fig": dict(
                series_checks=[
                    dict(series_id=sid, unit="confirmed", quantity="confirmed", identity="confirmed")
                ]
            )
        },
    )


def view(text="Material A", xs=(1, 2, 3), ys=(0.1, 0.2, 0.3), vid="p000"):
    child = "c1"
    pid = "entry:curve"
    semantic = dict(
        legend=dict(entries=[dict(entry_id="entry", text=text)]),
        coordinate=dict(systems=[dict(coordinate_id="s1", x_axis_id="ax", y_axis_id="ay")]),
    )
    meas = dict(
        calibrations=dict(
            ax=dict(raw=dict(title="Temperature (K)", unit_raw="K")),
            ay=dict(raw=dict(title="Resistivity", unit_raw="ohm m")),
        ),
        components=[
            dict(
                component_id="comp",
                calibrations={d: {"status": "valid", "kind": "linear"} for d in ("ax", "ay")},
                kind="curve",
                coordinate_id="s1",
                group_id=pid,
                child_ids=[child],
                entry_ids=["entry"],
                rows=[dict(group_id=pid, child_id=child, x=a, y=b) for a, b in zip(xs, ys)],
            )
        ],
        parents=[
            dict(parent_id=pid, entry_id="entry", input_child_ids=[child], kind="curve"),
            dict(parent_id="empty", entry_id="missing", input_child_ids=[], kind="scatter"),
        ],
    )
    return dict(view_id=vid, branches=[dict(semantic=semantic, measurement=meas)])


def test_declared_unit_conversions_preserve_point_identities_and_raw_units():
    ev = evaluate_starry(dict(views=[view()]), evidence())
    s = ev["series"][0]
    counts = ev["counts"]
    pairs = s["point_matches"]
    assert counts["parents"] == 2 and counts["numeric_parents"] == 1
    assert len(ev["parents"][0]["children"]) == 1
    assert counts["covered_at_5"] == counts["reference_points"] == 3
    assert [r["reference_index"] for r in pairs] == [0, 1, 2]
    assert [r["pred_y"] for r in pairs] == [10, 20, 30]
    assert [r["raw_y"] for r in pairs] == [0.1, 0.2, 0.3]
    assert all(r["parent_id"] == "entry:curve" and r["child_id"] == "c1" for r in pairs)


def test_coincident_wrong_labels_are_not_verified_but_geometry_is_visible():
    ev = evaluate_starry(dict(views=[view("Other")]), evidence())
    assert ev["counts"]["envelope_covered_at_5"] == 3 and ev["counts"]["covered_at_5"] == 0
    assert ev["counts"]["reference_points"] == 3
    assert ev["series"][0]["reason"] == "no_unique_reviewed_legend_match"


def test_same_named_quantity_on_two_panels_or_two_targets_stays_ambiguous():
    first = view()
    pred = dict(views=[first, view(vid="p001")])
    ev = evaluate_starry(pred, evidence())
    assert ev["counts"]["axis_eligible_series"] == ev["counts"]["covered_at_5"] == 0
    assert ev["series"][0]["reason"] == "indistinguishable_panel_or_axes"
    data = evidence()
    second = deepcopy(data["starry_targets"][0])
    second["target_id"] = "fig2"
    second["series"][0]["series_id"] = second["display_reference"]["series"][0]["series_id"] = "fig2_S1"
    data["starry_targets"].append(second)
    data["starry_reviews"]["fig2"] = deepcopy(data["starry_reviews"]["fig"])
    data["starry_reviews"]["fig2"]["series_checks"][0]["series_id"] = "fig2_S1"
    ev = evaluate_starry(dict(views=[first]), data)
    assert ev["counts"]["reference_points"] == 6 and ev["counts"]["axis_eligible_series"] == 0


def test_sparse_dense_and_uncounted_failures_keep_separate_denominators():
    ev = evaluate_starry(dict(views=[view(xs=[1, 1, 1], ys=[0.1, 0.1, 0.1])]), evidence())
    assert ev["counts"]["supported_rows_at_5"] == 3
    assert ev["counts"]["covered_at_5"] == 1
    empty = evaluate_starry(dict(views=[]), evidence())
    summary = starry_summary([{"evaluation": ev}, {"evaluation": empty}])["summary"]
    assert summary["reference_points"] == 6 and summary["covered_at_5"] == 1
    assert empty["series"][0]["reason"] == "axis_quantity_or_display_unit_not_identified"


def test_scientific_axis_factor_is_not_applied_twice_and_milli_differs_from_mega():
    cal = dict(raw=dict(title="Electrical resistivity", unit_raw="10⁻⁸ Ω m"), multiplier=1e-8)
    assert _axis_transform("electrical resistivity", "microohm cm", cal)["scale"] == 1e8
    cal["multiplier"] = 1
    assert _axis_transform("electrical resistivity", "microohm cm", cal)["scale"] == 1
    cal = dict(raw=dict(title="Magnetic field", unit_raw="mA/m"))
    assert _axis_transform("magnetic field", "MA/m", cal) is None


def test_flat_reference_and_bad_raw_mapping_never_produce_matches():
    ev = evaluate_starry(dict(views=[view()]), evidence(y=[0.1, 0.1, 0.1]))
    assert ev["series"][0]["reason"] == "zero_reference_span"
    assert ev["counts"]["reference_points"] == 3
    data = evidence()
    data["starry_targets"][0]["display_conversion_notes"]["y"]["scale"] = 10
    with pytest.raises(ValueError, match="display_transform"):
        evaluate_starry(dict(views=[]), data)


@pytest.mark.parametrize(
    "small,large", [("mV", "MV"), ("mW/(cm K)", "MW/(cm K)"), ("mAh/g", "MAh/g"), ("pX/g", "PX/g")]
)
def test_unrecognized_or_differently_scaled_units_cannot_silently_match(small, large):
    cal = {"raw": {"title": "Voltage", "unit_raw": small}}
    assert _axis_transform("voltage", large, cal) is None


def test_reviewed_legend_condition_excludes_plot_style_and_uncorroborated_name():
    assert _label_evidence("Fe; as-grown; in-plane; Fig3a", "in-plane", "Fe foil")
    assert _label_evidence("Fe; as-grown; in-plane; Fig3a", "Fe foil", "Fe foil") is None
    assert _label_evidence("A; black squares", "black squares", None) is None
    assert _label_evidence("A; 1 MHz", "1 MHz", None) is None
    assert _label_evidence("open triangles SnSe bulk reference", "SnSe bulk", "SnSe bulk")


def test_category_unit_index_cannot_score_against_a_physical_quantity():
    v = view()
    v["branches"][0]["measurement"]["components"][0]["calibrations"]["ax"]["kind"] = "category_unit"
    counts = evaluate_starry({"views": [v]}, evidence())["counts"]
    assert counts["numeric_rows"] == 3 and counts["covered_at_5"] == counts["envelope_covered_at_5"] == 0
