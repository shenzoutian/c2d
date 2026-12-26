"""MatMM class table and detector-declared panel hierarchy (CPU, fake inference)."""
from types import SimpleNamespace
import hashlib

import numpy as np
import pytest
from PIL import Image

from scr.cv_crop import MatMMYOLODetector, PanelDetection, crop_panels
from scr.cv_crop.detectors import MATMM_CLASSES, PanelDetectorError, resolve_hierarchy


EXPECTED_CLASSES = {*'ABCDEFGHIJKLMNOPQRST', 'single', 'common'}


def detector_result(boxes, classes, names=None, shape=(200, 200)):
    return SimpleNamespace(orig_shape=shape, names=names or {0: 'A', 1: 'B'},
        boxes=SimpleNamespace(xyxy=np.array(boxes, dtype=float), conf=np.array([.9]*len(boxes)),
                              cls=np.array(classes, dtype=float)))


def detector(tmp_path, result):
    weights = tmp_path/'model.pt'; weights.write_bytes(b'fixture')
    class Fake:
        def predict(self, **kwargs): return [result]
    return MatMMYOLODetector(weights, weights_sha256=hashlib.sha256(b'fixture').hexdigest(),
                             model_factory=lambda path: Fake())


def test_matmm_class_table_is_the_pinned_checkpoint_class_list():
    assert MATMM_CLASSES == EXPECTED_CLASSES and len(MATMM_CLASSES) == 22


def test_unknown_class_is_rejected_instead_of_mapped_onto_a_layout(tmp_path):
    instance = detector(tmp_path, detector_result([[10, 10, 190, 190]], [0], names={0: 'Z'}))
    assert instance.detect(tmp_path/'input.png') == []
    assert instance.receipt['rejected'][0]['reason'] == 'unknown_matmm_class'
    assert instance.receipt['candidates'][0]['class_name'] == 'Z'


def test_nested_detection_is_declared_as_an_inset_of_its_container(tmp_path):
    instance = detector(tmp_path, detector_result([[10, 10, 190, 190], [50, 50, 150, 150]], [0, 1]))
    detections = instance.detect(tmp_path/'input.png')
    assert [d.kind for d in detections] == ['main', 'inset']
    assert detections[1].parent_index == 0 and detections[0].parent_index is None
    assert instance.receipt['nested_insets'] == 1
    assert instance.receipt['hierarchy_method'] == 'detector_declared_nesting_v1'


def test_multilevel_nesting_uses_the_smallest_container():
    outer = PanelDetection((0., 0., 1., 1.), .9, 'A')
    middle = PanelDetection((.1, .1, .9, .9), .8, 'B')
    inner = PanelDetection((.2, .2, .8, .8), .7, 'C')
    resolved = resolve_hierarchy([outer, middle, inner])
    assert [(d.kind, d.parent_index) for d in resolved] == [('main', None), ('inset', 0), ('inset', 1)]


def test_equal_area_containers_fail_loudly_instead_of_choosing_one():
    with pytest.raises(PanelDetectorError, match='ambiguous_inset_parent'):
        resolve_hierarchy([PanelDetection((0., 0., 1., .6), .9), PanelDetection((0., .4, 1., 1.), .9),
                           PanelDetection((.2, .45, .8, .55), .8)])


def test_touching_edges_and_partial_overlap_are_not_nesting():
    resolved = resolve_hierarchy([PanelDetection((0., 0., .5, 1.), .9), PanelDetection((.5, 0., 1., 1.), .8),
                                  PanelDetection((.3, .2, .7, .8), .7)])
    assert [d.kind for d in resolved] == ['main', 'main', 'main']


def test_declared_inset_is_relayed_by_cropping_and_whitened_in_its_parent(tmp_path):
    source = tmp_path/'source.png'
    image = Image.new('RGB', (200, 200), 'white')
    for x in range(50, 150):
        for y in range(50, 150):
            image.putpixel((x, y), (255, 0, 0))
    image.save(source)
    instance = detector(tmp_path, detector_result([[10, 10, 190, 190], [50, 50, 150, 150]], [0, 1]))
    result = crop_panels(source, tmp_path/'out', instance)
    assert result['status'] == 'complete'
    assert result['hierarchy']['method'] == 'detector_declared_nesting_v1'
    parent, child = result['views']
    assert child['parent_view_id'] == parent['view_id'] and child['kind'] == 'inset'
    assert parent['children'] == [child['view_id']]
    assert Image.open(parent['raw_image_path']).getpixel((100, 100)) == (255, 0, 0)
    assert Image.open(parent['image_path']).getpixel((100, 100)) == (255, 255, 255)
    assert parent['valid_area_px'] < parent['crop_bbox'][2]-parent['crop_bbox'][0] or parent['valid_area_px'] > 0
    assert child['valid_area_px'] > 0


def test_ambiguous_nesting_surfaces_as_an_explicit_crop_failure(tmp_path):
    source = tmp_path/'source.png'; Image.new('RGB', (200, 200), 'white').save(source)
    instance = detector(tmp_path, detector_result(
        [[0, 0, 200, 120], [0, 80, 200, 200], [40, 90, 160, 110]], [0, 1, 0]))
    result = crop_panels(source, tmp_path/'out', instance)
    assert result['status'] == 'failed'
    error = result['errors'][-1]
    assert error['code'] == 'panel_processing_failed' and 'ambiguous_inset_parent' in error['message']


@pytest.mark.parametrize('outer_confidence,expected_parent', [(.49, None), (.5, 0)])
def test_filtered_middle_parent_preserves_surviving_ancestry(tmp_path, outer_confidence, expected_parent):
    image = tmp_path/'input.png'
    Image.new('RGB', (200, 200), 'white').save(image)
    result = detector_result([[1,1,190,190], [20,20,160,160], [40,40,120,120],
                              [50,50,70,70]], [0,0,1,1])
    result.boxes.conf = np.array([outer_confidence, .2, .8, .9])
    manifest = crop_panels(image, tmp_path/'run', detector(tmp_path,result), refine=False)
    assert manifest['status'] == 'complete'
    views = {v['detection_index']: v for v in manifest['views']}
    assert 1 not in views
    assert views[2]['parent_view_id'] == (None if expected_parent is None else views[0]['view_id'])
    assert views[3]['parent_view_id'] == views[2]['view_id']
    assert manifest['detections'][2]['parent_index'] == 1
    change, = manifest['parent_reconciliation']['changes']
    assert (change['index'], change['old_parent'], change['new_parent']) == (2, 1, expected_parent)
