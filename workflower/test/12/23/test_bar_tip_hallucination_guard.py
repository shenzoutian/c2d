"""Unit tests for bar_tip_values tile-index hallucination guard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scr.route.bar_tip_values import verify_bar_tip_readings


def test_rejects_zero_based_tile_index_hallucination():
    targets = [
        {"key": "bar_0", "child_id": "b0", "span_px": 96.0},
        {"key": "bar_1", "child_id": "b1", "span_px": 199.0},
        {"key": "bar_2", "child_id": "b2", "span_px": 142.0},
    ]
    readings = {
        "bar_0": {"has_label": True, "text": "0", "confidence": "high"},
        "bar_1": {"has_label": True, "text": "1", "confidence": "high"},
        "bar_2": {"has_label": True, "text": "2", "confidence": "high"},
    }
    overrides, receipt = verify_bar_tip_readings(targets, readings)
    assert overrides == {}
    assert receipt["accepted"] is False
    assert receipt["reason"] == "rejected_tile_index_sequence_hallucination"


def test_rejects_one_based_tile_index_hallucination():
    targets = [
        {"key": "bar_0", "child_id": "b0", "span_px": 180.0},
        {"key": "bar_1", "child_id": "b1", "span_px": 74.0},
        {"key": "bar_2", "child_id": "b2", "span_px": 76.0},
        {"key": "bar_3", "child_id": "b3", "span_px": 157.0},
        {"key": "bar_4", "child_id": "b4", "span_px": 33.0},
    ]
    readings = {f"bar_{i}": {"has_label": True, "text": str(i + 1), "confidence": "high"} for i in range(5)}
    overrides, receipt = verify_bar_tip_readings(targets, readings)
    assert overrides == {}
    assert receipt["accepted"] is False


def test_accepts_genuine_monotonic_1_2_3_4_bars():
    targets = [
        {"key": "bar_0", "child_id": "b0", "span_px": 40.0},
        {"key": "bar_1", "child_id": "b1", "span_px": 81.0},
        {"key": "bar_2", "child_id": "b2", "span_px": 120.0},
        {"key": "bar_3", "child_id": "b3", "span_px": 161.0},
    ]
    readings = {f"bar_{i}": {"has_label": True, "text": str(i + 1), "confidence": "high"} for i in range(4)}
    overrides, receipt = verify_bar_tip_readings(targets, readings)
    assert len(overrides) == 4
    assert receipt["accepted"] is True
    assert overrides["b2"]["value"] == 3.0
