"""Targeted regression tests for 2026-12-14 P0 (.gif), P1b (bottom-axis gutter), and P2 (inset layout) fixes."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

from scr.route.batch import _process_sample
from scr.route.io import sha256
from scr.cv_crop.normalization import normalize_image


class _StubPipeline:
    def __init__(self):
        self.received_paths = []

    def run(self, image_path, trace_dir):
        self.received_paths.append(Path(image_path))
        norm = normalize_image(image_path, Path(trace_dir) / 'normalized.png')
        assert Path(norm['image_path']).is_file()
        return dict(format='f2d-result.v1', status='complete', views=[], candidate_count=2, released_count=2)


def test_p0_static_gif_accepted_in_batch_and_normalized(tmp_path):
    src = tmp_path / 'sample.gif'
    img = Image.new('RGB', (120, 90), 'white')
    ImageDraw.Draw(img).line([(10, 80), (110, 10)], fill='black', width=2)
    img.convert('P').save(src, format='GIF')
    digest = sha256(src)

    out = tmp_path / 'run'
    (out / 'inputs').mkdir(parents=True)
    (out / 'predictions').mkdir(parents=True)
    (out / 'diagnostics' / 'processing_trace').mkdir(parents=True)
    (out / '_job' / 'completed').mkdir(parents=True)

    item = dict(sample_id='gif_static_001', image_path=str(src), image_sha256=digest, role='historical')
    pipe = _StubPipeline()
    rec = _process_sample((0, item, str(tmp_path), out), pipe)

    assert rec['status'] == 'complete'
    assert rec['source_unchanged'] is True
    assert Path(rec['image_path']).suffix == '.gif'
    assert sha256(rec['image_path']) == digest
    assert len(pipe.received_paths) == 1


def test_p0_animated_gif_rejected_explicitly(tmp_path):
    src = tmp_path / 'anim.gif'
    f0 = Image.new('RGB', (64, 64), 'red')
    f1 = Image.new('RGB', (64, 64), 'blue')
    f0.save(src, format='GIF', save_all=True, append_images=[f1], duration=100, loop=0)
    with Image.open(src) as check:
        assert getattr(check, 'n_frames', 1) == 2
    digest = sha256(src)

    out = tmp_path / 'run'
    (out / 'inputs').mkdir(parents=True)
    (out / 'predictions').mkdir(parents=True)
    (out / 'diagnostics' / 'processing_trace').mkdir(parents=True)
    (out / '_job' / 'completed').mkdir(parents=True)

    item = dict(sample_id='gif_anim_001', image_path=str(src), image_sha256=digest, role='historical')
    pipe = _StubPipeline()
    rec = _process_sample((0, item, str(tmp_path), out), pipe)

    assert rec['status'] == 'failed'
    assert len(pipe.received_paths) == 0
    pred = (out / 'predictions' / 'gif_anim_001.json').read_text()
    assert 'unsupported_animated_batch_image' in pred


def test_p1b_horizontal_gutter_ignores_corner_y_label_and_offset_spine():
    from ISeg.ISeg_f2d.route_c_refine import _extract_gutter_ink_peaks_by_side

    h, w = 420, 560
    rgb = np.ones((h, w, 3), dtype=np.float32)
    px0, py0, px1, py1 = 90.0, 20.0, 520.0, 340.0

    # 1. Slightly offset continuous bottom spine at y = py1 + 2 (simulating slight plot_xyxy offset).
    rgb[342:344, 90:520, :] = 0.0
    # 2. Bottom-most Y-axis tick label sitting left of px0 (x in [62, 82]) hanging below py1 (y in [343, 350]).
    rgb[343:350, 62:82, :] = 0.0
    # 3. Actual bottom X-axis tick labels at y in [356, 368] across 5 ticks (x = 120, 210, 300, 390, 480).
    for cx in (120, 210, 300, 390, 480):
        rgb[356:368, cx - 10:cx + 10, :] = 0.0
    # 4. Left Y-axis tick labels at x in [58, 78] across 4 ticks.
    for cy in (40, 140, 240, 340):
        rgb[cy - 5:cy + 5, 58:78, :] = 0.0

    sides = _extract_gutter_ink_peaks_by_side(rgb, [px0, py0, px1, py1], (h, w))
    assert len(sides['bottom']) == 5
    assert np.allclose(sides['bottom'], [120.0, 210.0, 300.0, 390.0, 480.0], atol=2.0)
    assert len(sides['left']) == 4
    assert np.allclose(sides['left'], [40.0, 140.0, 240.0, 340.0], atol=2.0)


def test_p2_inset_layout_recovers_enclosing_main_and_border_touching_inset():
    from scr.cv_crop.layout import multi_panel_candidates
    from scr.cv_crop.panels import select_detections
    from scr.cv_crop.types import PanelDetection

    # Case 1: Only the inset frame has solid dark spines; main plot is proposed by YOLO (0.90).
    # Main plot must be prepended at index 0 rather than evicted.
    img = Image.new('RGB', (500, 400), 'white')
    draw = ImageDraw.Draw(img)
    draw.rectangle((260, 40, 460, 190), outline='black', width=1)
    raw = [PanelDetection((0.02, 0.0, 0.96, 0.99), 0.90, None)]
    boxes, ev, _ = multi_panel_candidates(raw, img, 'inset')
    assert len(boxes) == 2
    assert boxes[0].kind == 'main' and ev[0]['method'] == 'yolo_enclosing_main'
    assert boxes[1].kind == 'inset' and boxes[1].parent_index == 0
    selected, _ = select_detections(boxes, min_confidence=0.0)
    assert selected == [0, 1]

    # Case 2: Main frame detected with a 1px JPEG break; YOLO inset box overhangs main right edge slightly.
    img2 = Image.new('RGB', (500, 400), 'white')
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle((60, 30, 460, 340), outline=(120, 120, 120), width=1)
    # Punch 1px anti-aliasing breaks in left and bottom spines.
    draw2.point((60, 180), fill='white')
    draw2.point((260, 340), fill='white')
    raw2 = [
        PanelDetection((0.02, 0.0, 0.95, 0.99), 0.80, None),
        PanelDetection((0.55, 0.02, 1.00, 0.50), 0.12, None),
    ]
    boxes2, _, frames2 = multi_panel_candidates(raw2, img2, 'inset')
    assert len(frames2) >= 1
    assert len(boxes2) == 2
    assert boxes2[0].kind == 'main' and boxes2[1].kind == 'inset' and boxes2[1].parent_index == 0
    selected2, _ = select_detections(boxes2, min_confidence=0.0)
    assert selected2 == [0, 1]


