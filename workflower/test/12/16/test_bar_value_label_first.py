"""Targeted CPU tests for bar value-label-first observation and measurement priority."""
from pathlib import Path
from PIL import Image
import pytest

from scr.cv_measure.api import _attach_bar_endpoint_evidence
from scr.route.bar_tip_values import (
    _collect_bar_targets,
    observe_bar_tip_values,
    parse_bar_number,
    verify_bar_tip_readings,
)


def test_parse_bar_number_formats():
    assert parse_bar_number("42.5") == pytest.approx(42.5)
    assert parse_bar_number("-12.3") == pytest.approx(-12.3)
    assert parse_bar_number("1,250") == pytest.approx(1250.0)
    assert parse_bar_number("597,659") == pytest.approx(597659.0)
    assert parse_bar_number("0,178") == pytest.approx(0.178)
    assert parse_bar_number("12,5") == pytest.approx(12.5)
    assert parse_bar_number("45.2%") == pytest.approx(0.452)
    assert parse_bar_number("2.5k") == pytest.approx(2500.0)
    assert parse_bar_number("p<0.05") is None
    assert parse_bar_number("n=12") is None
    assert parse_bar_number("***") is None
    assert parse_bar_number(None) is None


def test_bar_value_label_overrides_calibrated_geometry_and_falls_back_cleanly():
    component = {"orientation": "vertical", "arrangement": "grouped"}
    system = {"x_axis_id": "ax_x", "y_axis_id": "ax_y"}
    # Calibrated y-axis: y_val = (200 - py) * 0.5 -> py=200 => 0.0, py=100 => 50.0, py=120 => 40.0
    calibrations = {
        "ax_y": {
            "status": "valid",
            "kind": "linear",
            "slope": -0.5,
            "intercept": 100.0,
            "required": True,
        }
    }
    children = [
        {
            "child_id": "c0",
            "bbox": [10.0, 100.0, 30.0, 200.0],
            "end_a": [20.0, 100.0],
            "end_b": [20.0, 200.0],
            "mask_key": "m0",
            "visible_mask_key": "v0",
            "end_a_mask_key": "ea0",
            "end_b_mask_key": "eb0",
            "coverage_status": "measured",
        },
        {
            "child_id": "c1",
            "bbox": [50.0, 120.0, 70.0, 200.0],
            "end_a": [60.0, 120.0],
            "end_b": [60.0, 200.0],
            "mask_key": "m1",
            "visible_mask_key": "v1",
            "end_a_mask_key": "ea1",
            "end_b_mask_key": "eb1",
            "coverage_status": "measured",
        },
    ]
    rows = [
        {"rect_px": [10.0, 100.0, 30.0, 200.0], "category": "A", "orientation": "vertical"},
        {"rect_px": [50.0, 120.0, 70.0, 200.0], "category": "B", "orientation": "vertical"},
    ]
    # c0 has a printed bar label (51.3) that supersedes calibrated geometry (50.0);
    # c1 has no printed label and falls back to calibrated geometry (40.0).
    overrides = {"c0": {"value": 51.3, "text": "51.3", "confidence": "high", "span_px": 100.0}}
    _attach_bar_endpoint_evidence(rows, children, component, system, calibrations, bar_tip_overrides=overrides)

    assert rows[0]["measurement_valid"] is True
    assert rows[0]["value"] == pytest.approx(51.3)
    assert rows[0]["measurement_basis"] == "bar_value_label_vlm"
    assert rows[0]["endpoint_status"] == "measured_from_bar_value_label"
    assert rows[0]["end_a_value"] == pytest.approx(50.0)  # geometric audit preserved

    assert rows[1]["measurement_valid"] is True
    assert rows[1]["value"] == pytest.approx(40.0)
    assert rows[1]["endpoint_status"] == "measured_from_raster"


def test_observe_bar_tip_values_triggers_with_valid_axis_and_chunks_over_16_bars(tmp_path: Path):
    img_path = tmp_path / "chart.png"
    Image.new("RGB", (600, 400), "white").save(img_path)

    children = []
    for i in range(20):
        x = 20 + i * 25
        children.append({
            "child_id": f"bar_c{i}",
            "orientation_evidence": {"orientation": "vertical"},
            "end_a": [float(x), 300.0],
            "end_b": [float(x), float(280 - i * 8)],
            "bbox": [float(x - 6), float(280 - i * 8), float(x + 6), 300.0],
        })
    geometry = {"instances": [{"kind": "bar", "children": children}]}
    # Even when coordinate has a valid reviewed numeric axis, value-label-first must still observe bars.
    coordinate = {
        "axes": [
            {
                "scale_type": "linear",
                "tick_audit": {
                    "status": "reviewed",
                    "slots": [{"status": "anchor"}, {"status": "anchor"}],
                },
            }
        ]
    }

    calls = []

    class _FakeVLM:
        def read_bar_tip_values(self, sheet_path, keys):
            calls.append((Path(sheet_path).name, list(keys)))
            return {k: {"text": str(10 + int(k.split("_")[1])), "confidence": "high"} for k in keys}

    overrides, receipt = observe_bar_tip_values(_FakeVLM(), img_path, geometry, coordinate, tmp_path)
    assert len(calls) == 2  # 16 + 4 chunked sheets
    assert len(calls[0][1]) == 16 and len(calls[1][1]) == 4
    assert receipt["accepted"] is True
    assert receipt["readable_bars"] == 20
    assert overrides["bar_c0"]["value"] == 10.0
    assert overrides["bar_c19"]["value"] == 29.0


def test_collect_bar_targets_handles_diverging_negative_bars():
    # 3 upward bars grounded at y=200 + 1 downward negative bar grounded at y=200 extending to y=260
    children = [
        {"child_id": "p0", "orientation_evidence": {"orientation": "vertical"}, "end_a": [50, 200], "end_b": [50, 120]},
        {"child_id": "p1", "orientation_evidence": {"orientation": "vertical"}, "end_a": [90, 200], "end_b": [90, 150]},
        {"child_id": "p2", "orientation_evidence": {"orientation": "vertical"}, "end_a": [130, 200], "end_b": [130, 100]},
        {"child_id": "neg", "orientation_evidence": {"orientation": "vertical"}, "end_a": [170, 200], "end_b": [170, 260]},
    ]
    targets = _collect_bar_targets({"instances": [{"kind": "bar", "children": children}]})
    by_id = {t["child_id"]: t for t in targets}
    assert by_id["p0"]["tip_xy"] == [50.0, 120.0]
    assert by_id["neg"]["tip_xy"] == [170.0, 260.0]
    assert by_id["neg"]["base_xy"] == [170.0, 200.0]


def test_presence_gate_skips_contact_sheet_on_unlabeled_bar_chart(tmp_path: Path):
    img_path = tmp_path / "unlabeled.png"
    Image.new("RGB", (400, 300), "white").save(img_path)
    geometry = {
        "instances": [{
            "kind": "bar",
            "children": [
                {"child_id": "b0", "orientation_evidence": {"orientation": "vertical"}, "end_a": [50, 250], "end_b": [50, 120]},
                {"child_id": "b1", "orientation_evidence": {"orientation": "vertical"}, "end_a": [120, 250], "end_b": [120, 160]},
            ],
        }]
    }
    sheet_called = []

    class _UnlabeledVLM:
        def detect_bar_value_labels(self, image_path):
            return {"has_bar_value_labels": False, "sample_values": []}

        def read_bar_tip_values(self, sheet_path, keys):
            sheet_called.append(sheet_path)
            return {k: {"has_label": True, "text": "1", "confidence": "high"} for k in keys}

    overrides, receipt = observe_bar_tip_values(_UnlabeledVLM(), img_path, geometry, None, tmp_path)
    assert sheet_called == []
    assert overrides == {}
    assert receipt["accepted"] is False
    assert receipt["reason"] == "no_bar_value_labels_on_chart"


def test_verify_bar_tip_readings_respects_has_label_false():
    targets = [
        {"key": "bar_0", "child_id": "c0", "span_px": 100.0},
        {"key": "bar_1", "child_id": "c1", "span_px": 80.0},
    ]
    readings = {
        "bar_0": {"has_label": True, "text": "24.6", "confidence": "high"},
        "bar_1": {"has_label": False, "text": "1", "confidence": "high"},
    }
    overrides, receipt = verify_bar_tip_readings(targets, readings)
    assert set(overrides.keys()) == {"c0"}
    assert overrides["c0"]["value"] == pytest.approx(24.6)
    assert receipt["readable_bars"] == 1


def test_auxiliary_axis_mismatch_skips_contact_sheet(tmp_path: Path):
    img_path = tmp_path / "aux.png"
    Image.new("RGB", (400, 300), "white").save(img_path)
    geometry = {
        "instances": [{
            "kind": "bar",
            "children": [
                {"child_id": "b0", "orientation_evidence": {"orientation": "horizontal"}, "end_a": [50, 80], "end_b": [300, 80]},
            ],
        }]
    }
    sheet_called = []

    class _AuxVLM:
        def detect_bar_value_labels(self, image_path):
            return {"has_bar_value_labels": True, "labels_match_value_axis": False, "sample_values": ["37.4%", "10.6%"]}

        def read_bar_tip_values(self, sheet_path, keys):
            sheet_called.append(sheet_path)
            return {}

    overrides, receipt = observe_bar_tip_values(_AuxVLM(), img_path, geometry, None, tmp_path)
    assert sheet_called == []
    assert overrides == {}
    assert receipt["accepted"] is False
    assert receipt["reason"] == "bar_labels_auxiliary_or_axis_mismatch"


def test_percent_bar_label_preserves_decimal_fraction_convention():
    component = {"orientation": "vertical", "arrangement": "grouped"}
    system = {"x_axis_id": "ax_x", "y_axis_id": "ax_y"}
    calibrations = {"ax_y": {"status": "valid", "kind": "linear", "slope": -0.5, "intercept": 100.0, "required": True}}
    children = [{
        "child_id": "c0", "bbox": [10.0, 125.0, 30.0, 200.0], "end_a": [20.0, 125.0], "end_b": [20.0, 200.0],
        "mask_key": "m0", "visible_mask_key": "v0", "end_a_mask_key": "ea0", "end_b_mask_key": "eb0", "coverage_status": "measured",
    }]
    rows = [{"rect_px": [10.0, 125.0, 30.0, 200.0], "category": "A", "orientation": "vertical"}]
    overrides = {"c0": {"value": 0.374, "text": "37.4%", "confidence": "high", "span_px": 75.0}}
    _attach_bar_endpoint_evidence(rows, children, component, system, calibrations, bar_tip_overrides=overrides)
    assert rows[0]["value"] == pytest.approx(0.374)
