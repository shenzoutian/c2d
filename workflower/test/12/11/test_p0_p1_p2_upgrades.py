"""Engineering accuracy unit tests for P0, P1-1, P1-2, and P2-2 F2D upgrades."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import requests

from scr.cv_measure.api import _resolve_shared_bar_baseline, _resolve_stacked_bar_chains
from scr.cv_measure.axis.whole import bind_axes
from scr.cv_measure.calibration.bar_categories import grouped_bar_categories
from scr.cv_measure.calibration.numeric import annotation_transform, number
from scr.route.axis_view import _try_fast_collinear_audit, prepare_vlm_read_image, read_coordinates
from scr.route.contracts.masks import NO_LEGEND_SYMBOL
from scr.route.publication import publish
from scr.vlm.client import VLMHTTPClient
from scr.vlm.messages import system_prompt
from scr.vlm.runtime import TASK_MAX_TOKENS, TASK_REQUEST_TIMEOUTS, VLMRuntime


def test_p0_1_vlm_client_bounded_retry_on_truncation_and_timeout(tmp_path, monkeypatch):
    img = tmp_path / 'chart.png'
    Image.new('RGB', (120, 90), (255, 255, 255)).save(img)
    calls = []

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def json(self):
            return self._body

        def raise_for_status(self):
            return None

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(dict(payload=json, timeout=timeout))
        if len(calls) == 1:
            return FakeResp(200, dict(choices=[dict(finish_reason='length', message=dict(content='{"a":1'))]))
        return FakeResp(200, dict(choices=[dict(finish_reason='stop', message=dict(content='{"a": 1}'))]))

    monkeypatch.setattr('scr.vlm.client.requests.post', fake_post)
    client = VLMHTTPClient(base_url='http://127.0.0.1:8000/v1', repetition_penalty=1.05, retry_on_loop_or_timeout=True)
    schema = dict(type='object', properties=dict(a=dict(type='integer')), required=['a'], additionalProperties=False)
    res = client.complete_json(
        img,
        system_prompt=system_prompt(),
        user_prompt='test',
        model='mock',
        response_schema=schema,
        response_schema_name='test_retry',
        response_validator=lambda p: None,
        training_message_format=True,
        max_tokens=256,
        request_timeout=30,
    )
    assert res['status'] == 'ok' and res['a'] == 1
    assert len(calls) == 2
    assert calls[0]['payload']['repetition_penalty'] == pytest.approx(1.05)
    assert calls[1]['payload']['repetition_penalty'] >= 1.12
    assert calls[0]['timeout'] == 30
    assert [t['attempt'] for t in client.response_traces] == [1, 2]

    # Timeout retry path
    calls.clear()

    def fake_post_timeout(url, headers=None, json=None, timeout=None):
        calls.append(dict(payload=json, timeout=timeout))
        if len(calls) == 1:
            raise requests.Timeout('read timed out')
        return FakeResp(200, dict(choices=[dict(finish_reason='stop', message=dict(content='{"a": 2}'))]))

    monkeypatch.setattr('scr.vlm.client.requests.post', fake_post_timeout)
    res2 = client.complete_json(
        img,
        system_prompt=system_prompt(),
        user_prompt='test',
        model='mock',
        response_schema=schema,
        response_schema_name='test_retry',
        response_validator=lambda p: None,
        training_message_format=True,
    )
    assert res2['status'] == 'ok' and res2['a'] == 2
    assert len(calls) == 2
    assert TASK_MAX_TOKENS['layout'] == 256 and TASK_MAX_TOKENS['chart_type'] == 256 and TASK_MAX_TOKENS['coordinate'] == 1024
    assert TASK_REQUEST_TIMEOUTS['layout'] == 30 and TASK_REQUEST_TIMEOUTS['coordinate'] == 45


def test_p0_2_fast_collinear_edge_stub_accepts_asymmetric_rejects_ambiguous():
    axis = dict(
        axis_id='x', dimension='x', side='bottom', scale_type='linear',
        increasing_towards='right', tick_labels_order='left_to_right',
        tick_labels=['0', '10', '20', '30', '40'], sequence_complete=True, annotations=[],
    )
    # Asymmetric corner stub at x=28 before uniform ticks at 50, 100, 150, 200, 250 -> drop index 0 unambiguously.
    res = _try_fast_collinear_audit(axis, [28.0, 50.0, 100.0, 150.0, 200.0, 250.0])
    assert res is not None
    audit, unit, receipt = res
    assert unit is False and receipt['method'] == 'fast_collinear_edge_stub_match.v2'
    assert receipt['dropped_edge_slot'] == 0
    assert audit['slots'][0]['status'] == 'extra' and audit['slots'][0]['text'] == 'nan'
    assert [s['text'] for s in audit['slots'][1:]] == ['0', '10', '20', '30', '40']

    # Uniform 6 positions for 5 labels: dropping first OR last gives 0 residual -> ambiguous -> must return None!
    assert _try_fast_collinear_audit(axis, [50.0, 100.0, 150.0, 200.0, 250.0, 300.0]) is None


def test_p1_1_virtual_plot_edge_spine_and_scientific_numeric_parser():
    # Frameless chart: NO vertical left spine in axis_mask, only tick stubs along plot left edge x=40.
    axis_mask = np.zeros((200, 300), dtype=np.uint8)
    tick_mask = np.zeros((200, 300), dtype=np.uint8)
    for y in (40, 80, 120, 160):
        tick_mask[y - 1:y + 2, 34:41] = 255
    axis = dict(axis_id='y', dimension='y', side='left')

    # Without plot_xyxy: strictly held as axis_mask_spine_missing
    held = bind_axes(axis_mask, [axis], for_tick_review=True, tick_mask=tick_mask)['y']
    assert held['status'] == 'held' and held['reason'] == 'axis_mask_spine_missing'

    # With plot_xyxy: recovers virtual spine at x=40 and locates all 4 tick positions!
    bound = bind_axes(axis_mask, [axis], for_tick_review=True, tick_mask=tick_mask, plot_xyxy=[40, 20, 260, 180])['y']
    assert bound['status'] == 'bound'
    assert bound['spine_recovery']['method'] == 'derived_plot_area_virtual_spine.v1'
    assert len(bound['positions']) == 4
    assert all(abs(a - b) <= 1.5 for a, b in zip(bound['positions'], [40, 80, 120, 160]))

    # Scientific numeric parsing & domain safety
    assert number('–2.5') == pytest.approx(-2.5)
    assert number('- 10.5') == pytest.approx(-10.5)
    assert number('1/4') == pytest.approx(0.25)
    assert number('10-3') == pytest.approx(1e-3)
    assert number('2.5M') == pytest.approx(2.5e6)
    assert number('1.2B') == pytest.approx(1.2e9)
    # Domain-safe rejections (Kelvin and comma ambiguity)
    assert number('20K') is None
    assert number('300K') is None
    assert number('1,000') is None
    assert number('3,6') is None
    # Annotation transforms
    assert annotation_transform(dict(annotations=['(×10³)'], title=None, unit_raw=None)) == ((1000.0, 0.0), None)
    assert annotation_transform(dict(annotations=['10^-2'], title=None, unit_raw=None)) == ((0.01, 0.0), None)


def _bar_items(centres, orientation='vertical'):
    items, registry = [], {}
    for i, (parent, pos) in enumerate(centres):
        cid = f'{parent}-{i}'
        bbox = [pos - 5, 30, pos + 5, 100] if orientation == 'vertical' else [30, pos - 5, 100, pos + 5]
        items.append(dict(
            kind='bar', group_id=parent, component_id=cid, coordinate_id='xy',
            geometry=dict(children=[dict(child_id=cid, bbox=bbox, orientation_evidence={'orientation': orientation})]),
        ))
        registry[cid] = (parent, dict(orientation=orientation))
    return items, registry


def test_p1_2_gutter_partial_match_and_regular_pitch_missing_grid():
    # Case 1: 5 categories, 1 missing bar (slot C has zero height -> only 4 observed bars) with 5 gutter centroids.
    items, reg = _bar_items([('s0', 40), ('s0', 80), ('s0', 160), ('s0', 200)])
    axis = dict(side='bottom', scale_type='categorical', sequence_complete=True, tick_labels=['A', 'B', 'C', 'D', 'E'])
    cals = {'x': dict(raw=axis, slots=[])}
    systems = {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}}

    out_g = grouped_bar_categories(items, reg, systems, cals, gutter_tick_sides={'bottom': [40., 80., 120., 160., 200.]})
    assert out_g['x']['method'] == 'gutter_label_positions_partial_match.v1'
    assert [s['text'] for s in out_g['x']['slots']] == ['A', 'B', 'C', 'D', 'E']
    assert out_g['x']['matched_slot_indices'] == [0, 1, 3, 4]

    # Case 2: No gutter, same interior missing bar at x=120 -> uniquely recovered by regular_pitch_missing_bar_grid.v1!
    out_r = grouped_bar_categories(items, reg, systems, cals)
    assert out_r['x']['method'] == 'regular_pitch_missing_bar_grid.v1'
    assert out_r['x']['inferred_missing_slot_indices'] == [2]
    assert [s['pixel'] for s in out_r['x']['slots']] == pytest.approx([40., 80., 120., 160., 200.])

    # Case 3: Missing boundary bar (4 evenly spaced bars for 5 labels) -> ambiguous left vs right -> MUST stay rejected!
    items_amb, reg_amb = _bar_items([('s0', 40), ('s0', 80), ('s0', 120), ('s0', 160)])
    assert 'x' not in grouped_bar_categories(items_amb, reg_amb, systems, cals)


def test_p1_2_shared_axis_floor_baseline_nonzero_linear_and_log():
    systems = {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}}
    evidence = dict(plot_xyxy=[40.0, 20.0, 260.0, 200.0], axes=[])
    slots = {}

    def _mk_bar(cid, x, y_top, y_bot, v_top, v_bot):
        return dict(
            child_id=cid, orientation='vertical', category_index=0, rect_px=[x - 8, y_top, x + 8, y_bot],
            end_a_mask_center=[x, y_top], end_b_mask_center=[x, y_bot],
            end_a_value=v_top, end_b_value=v_bot, start=None, end=None, baseline=None, segment_delta=None, value=None,
            stacked=False, measurement_valid=False, baseline_evidence='unresolved',
            endpoint_status='bar_endpoint_roles_unresolved',
        )

    # 1. Log y-axis (floor at y=200 corresponds to 1.0, y=100 -> 10.0, y=40 -> 100.0)
    log_cal = {'y': dict(status='valid', kind='log', slope=-0.0125, intercept=2.5, values=[1.0, 10.0, 100.0],
                         axis_direction=dict(derived_from_printed_labels='up'))}
    b0 = _mk_bar('b0', 80.0, 100.0, 198.0, 10.0, 1.05)
    b1 = _mk_bar('b1', 140.0, 40.0, 199.0, 100.0, 1.03)
    comps = [dict(kind='bar', coordinate_id='xy', rows=[b0], measurement_valid_count=0, status='held'),
             dict(kind='bar', coordinate_id='xy', rows=[b1], measurement_valid_count=0, status='held')]
    _resolve_shared_bar_baseline(comps, systems, log_cal, evidence, slots)
    assert b0['measurement_valid'] is True and b0['value'] == pytest.approx(10.0)
    assert b1['measurement_valid'] is True and b1['value'] == pytest.approx(100.0)
    assert b0['baseline_evidence'] == 'shared_axis_floor_baseline'

    # 2. Signed linear axis crossing zero ([-20, 40]): MUST NOT ground bars on bottom plot floor!
    signed_cal = {'y': dict(status='valid', kind='linear', slope=-0.5, intercept=80.0, values=[-20.0, 0.0, 20.0, 40.0],
                            axis_direction=dict(derived_from_printed_labels='up'))}
    s0 = _mk_bar('s0', 80.0, 120.0, 199.0, 20.0, -19.5)
    s1 = _mk_bar('s1', 140.0, 100.0, 199.0, 30.0, -19.5)
    s_comps = [dict(kind='bar', coordinate_id='xy', rows=[s0], measurement_valid_count=0, status='held'),
               dict(kind='bar', coordinate_id='xy', rows=[s1], measurement_valid_count=0, status='held')]
    _resolve_shared_bar_baseline(s_comps, systems, signed_cal, evidence, slots)
    assert s0['measurement_valid'] is False and s1['measurement_valid'] is False


def test_p2_2_small_panel_upscale_preserves_native_coordinates(tmp_path):
    # Large panel untouched
    big = tmp_path / 'big.png'
    Image.new('RGB', (640, 480), (255, 255, 255)).save(big)
    out_p, rc = prepare_vlm_read_image(big, tmp_path / 'big_up.png')
    assert rc['applied'] is False and out_p == big

    # Small inset panel upscaled 2x for VLM read only
    small = tmp_path / 'inset.png'
    Image.new('RGB', (180, 150), (255, 255, 255)).save(small)
    out_p2, rc2 = prepare_vlm_read_image(small, tmp_path / 'inset_up.png')
    assert rc2['applied'] is True and out_p2.is_file()
    with Image.open(out_p2) as im:
        assert im.size == (360, 300)

    # read_coordinates(..., upscale_small_vlm_read=True) sends upscaled image to VLM while keeping native positions
    mask = np.zeros((150, 180), dtype=np.uint8)
    mask[20:130, 30:32] = 255
    mask[[30, 80, 120], 25:30] = 255
    seen_sizes = []

    class Client:
        max_attempts = 1

        def complete_json(self, path, **kwargs):
            with Image.open(path) as im:
                seen_sizes.append((kwargs['response_schema_name'], im.size))
            if kwargs['response_schema_name'] == 'tick_audit':
                return dict(status='ok', category_unit=False, missing_source_indices=[],
                            slots=dict(slot_0=dict(status='anchor', text='10', confidence='high'),
                                       slot_1=dict(status='anchor', text='5', confidence='high'),
                                       slot_2=dict(status='anchor', text='0', confidence='high')))
            axis = dict(axis_id='a1', dimension='y', side='left', title=None, unit_raw=None,
                        scale_type='linear', increasing_towards='up', tick_labels_order='top_to_bottom',
                        tick_labels=['10', '5', '0'], sequence_complete=True, annotations=[])
            return dict(status='ok', schema_version='f2d.vlm.v7', images_id='inset.png', image_son_id='p001',
                        coordinate=dict(axes=[axis], systems=[], complete=True))

    from scr.cv_measure.axis.whole import physical_axes
    geom = dict(_coordinate_mask=mask, axes=physical_axes(mask), coordinate_mask_key='axis')
    routed = read_coordinates(
        VLMRuntime(Client(), model='mock'), small, geom,
        dict(types=['curve'], other_types=[], complete=True), tmp_path / 'coord',
        images_id='inset.png', image_son_id='p001', upscale_small_vlm_read=True,
    )
    assert routed['vlm_read_upscale']['applied'] is True
    assert all(sz == (360, 300) for _name, sz in seen_sizes)
    assert [s['position'] for s in routed['coordinate']['axes'][0]['tick_audit']['slots']] == [30.0, 80.0, 120.0]


def test_p2_2_single_series_no_legend_complete_gate():
    comp = dict(
        instance_id='g0.curve:abc', group_id='g0', kind='curve',
        series_id='e0', component_id='c0', subseries_id='c0', coordinate_id='s1',
        child_ids=['c0'], target_ids=['c0'], mask_keys=['m0'], entry_ids=['e0'],
        geometry=dict(children=[dict(child_id='c0', mask_key='m0', foreground_pixels=10)]),
        association_evidence=[],
        rows=[dict(child_id='c0', target_id='c0', group_id='g0', entry_id='e0',
                   series_id='e0', component_id='c0', subseries_id='c0', coordinate_id='s1',
                   mask_keys=['m0'], x=1.0, y=2.0, measurement_valid=True, released=False)],
        calibrations=dict(x=dict(required=True, status='valid'), y=dict(required=True, status='valid')),
        diagnostics=[], release_reasons=[], status='measured',
    )
    measurement = dict(
        components=[comp],
        parent_inventory=[dict(parent_id='g0', entry_id='e0', kind='curve', input_child_ids=['c0'])],
        candidate_count=1, released_count=0, status='measured',
    )
    associations = [dict(
        target_id='c0', group_id='g0', child_id='c0', kind='curve', status='resolved',
        entry_id='e0', series_id='e0', component_id='c0', subseries_id='c0', coordinate_id='s1',
        evidence={},
    )]
    sem = dict(
        schema_version='f2d.vlm.v7', images_id='a.png', image_son_id='p000',
        chart_type=dict(types=['curve'], other_types=[], complete=True, issues=[]),
        legend=dict(
            entries=[dict(entry_id='e0', text=None, label_role='series', binding=dict(status='unknown'))],
            series=[dict(series_id='e0', predicted_entry_id='e0', components=[dict(component_id='c0', subseries_id='c0', type='curve')])],
            complete=False,
            issues=[dict(path='/entries/0/text', reason='unreadable', candidates=[], note=NO_LEGEND_SYMBOL)],
        ),
        coordinate=dict(
            axes=[],
            systems=[dict(coordinate_id='s1', x_axis_id='x', y_axis_id='y')],
            bindings=[dict(component_id='c0', binding=dict(status='resolved', coordinate_id='s1'))],
            complete=True,
            issues=[],
        ),
    )

    # Single series with NO_LEGEND_SYMBOL -> complete!
    out = publish(measurement, sem, associations, scope={}, masks={}, axis_inventory=[], coordinate_evidence={})
    assert out['status'] == 'complete'
    assert out['legend_completeness_policy'] == 'single_series_no_legend_exempt.v1'

    # Single series with actual OCR failure (not NO_LEGEND_SYMBOL) -> stays partial!
    sem_ocr_fail = deepcopy(sem)
    sem_ocr_fail['legend']['issues'][0]['note'] = 'ocr_blurry'
    out_fail = publish(measurement, sem_ocr_fail, associations, scope={}, masks={}, axis_inventory=[], coordinate_evidence={})
    assert out_fail['status'] == 'partial'

    # Multi-series missing legend -> stays partial!
    sem_multi = deepcopy(sem)
    sem_multi['legend']['entries'].append(dict(entry_id='e1', text=None, label_role='series', binding=dict(status='unknown')))
    out_multi = publish(measurement, sem_multi, associations, scope={}, masks={}, axis_inventory=[], coordinate_evidence={})
    assert out_multi['status'] == 'partial'
    # M1: reliability_summary is normalized in [0, 1] and complete > held.
    assert 0.0 <= out['reliability_summary']['uncertainty'] <= 1.0
    assert out['reliability_summary']['confidence'] == pytest.approx(1.0 - out['reliability_summary']['uncertainty'], abs=1e-5)


def test_route_a_r1_r2_r3_r4_r6_m1_upgrades():
    from scr.cv_measure.calibration.numeric import reconstruct
    from scr.cv_measure.geometry.types import BarRectangle, MaskGeometryResult
    from scr.route.axis_view import _reconcile_equivalent_mirror_systems, _try_pre_audit_fast_match
    from scr.route.semantic_graph import build_semantic_record

    # R1: Linear numeric bar category snaps cleanly to printed tick text (never 15-digit float string).
    lin_x = dict(
        status='valid', kind='linear', slope=0.02, intercept=0.0, values=[1.0, 2.0, 3.0],
        slot_evidence=dict(status='bound', positions=[50.0, 100.0, 150.0]),
        raw=dict(axis_id='x', tick_labels=['1', '2', '3'], tick_audit=dict(
            status='reviewed',
            slots=[dict(position=50.0, status='anchor', text='1', source_index=0),
                   dict(position=100.0, status='anchor', text='2', source_index=1),
                   dict(position=150.0, status='anchor', text='3', source_index=2)],
        )),
    )
    geo = MaskGeometryResult('b0', 's0', 'bar', 0.9, 'rectangles')
    rows, _ = reconstruct(
        dict(component_id='b0', type='bar', orientation='vertical', arrangement='simple'),
        geo, [BarRectangle(95.0, 112.4, 40.0, 120.0, 1392)], dict(x_axis_id='x', y_axis_id='y'), dict(x=lin_x),
    )
    assert rows[0]['category'] == '2'
    assert rows[0]['category_index'] == 1
    assert rows[0]['numeric_category_position'] == pytest.approx(2.074)

    # R2: Unknown-scale bar category axis with repeated category labels succeeds via grouped_bar_categories.
    items, reg = _bar_items([('s0', 40), ('s0', 80), ('s0', 120), ('s0', 160)])
    unk_axis = dict(side='bottom', scale_type='unknown', sequence_complete=True, tick_labels=['Ctrl', 'Treat', 'Ctrl', 'Treat'])
    out_r2 = grouped_bar_categories(items, reg, {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}}, {'x': dict(raw=unk_axis, slots=[])})
    assert 'x' in out_r2 and [s['text'] for s in out_r2['x']['slots']] == ['Ctrl', 'Treat', 'Ctrl', 'Treat']

    # R3: Zero-floor rescue resolves short unresolved bar sitting on median floor of zero-grounded bars.
    systems = {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}}
    cals = {'y': dict(status='valid', kind='linear', slope=-0.5, intercept=100.0, values=[0.0, 25.0, 50.0],
                      axis_direction=dict(derived_from_printed_labels='up'))}
    tall = dict(
        child_id='b0', orientation='vertical', category_index=0, rect_px=[30., 120., 50., 200.],
        end_a_mask_center=[40., 120.], end_b_mask_center=[40., 200.],
        end_a_value=40.0, end_b_value=0.0, start=0.0, end=40.0, baseline=0.0, segment_delta=40.0, value=40.0,
        stacked=False, measurement_valid=True, baseline_evidence='unique_calibrated_zero_cap',
        baseline_cap='end_b', endpoint_status='measured_from_raster',
    )
    short = dict(
        child_id='b1', orientation='vertical', category_index=1, rect_px=[90., 190., 110., 196.],
        end_a_mask_center=[100., 190.], end_b_mask_center=[100., 196.],
        end_a_value=5.0, end_b_value=2.0, start=None, end=None, baseline=None, segment_delta=None, value=None,
        stacked=False, measurement_valid=False, baseline_evidence='unresolved',
        endpoint_status='bar_endpoint_roles_unresolved',
    )
    comps = [dict(kind='bar', coordinate_id='xy', rows=[tall], measurement_valid_count=1, status='measured'),
             dict(kind='bar', coordinate_id='xy', rows=[short], measurement_valid_count=0, status='held')]
    _resolve_shared_bar_baseline(comps, systems, cals, {}, {})
    assert short['measurement_valid'] is True and short['baseline_evidence'] == 'shared_zero_floor_rescue'
    assert short['value'] == pytest.approx(5.0)

    # R4-a: Generalized 4-system boxed-frame mirror deduplication collapses to 1 primary left+bottom system!
    def _mk_ax(aid, dim, side, labels, pos):
        order = 'top_to_bottom' if dim == 'y' else 'left_to_right'
        inc = 'up' if dim == 'y' else 'right'
        return dict(
            axis_id=aid, dimension=dim, side=side, scale_type='linear', increasing_towards=inc,
            tick_labels_order=order, tick_labels=list(labels), sequence_complete=True, annotations=[],
            tick_audit=dict(status='reviewed', original_labels=list(labels), missing_source_indices=[],
                            slots=[dict(position=p, status='anchor', text=t, source_index=i, confidence='high')
                                   for i, (p, t) in enumerate(zip(pos, labels))]),
        )
    measured = {
        'yl': dict(status='bound', positions=[50., 100., 150.]),
        'yr': dict(status='bound', positions=[50., 100., 150.]),
        'xb': dict(status='bound', positions=[40., 120., 200.]),
        'xt': dict(status='bound', positions=[40., 120., 200.]),
    }
    coord4 = dict(coordinate=dict(
        axes=[
            _mk_ax('yl', 'y', 'left', ['100', '50', '0'], [50., 100., 150.]),
            _mk_ax('yr', 'y', 'right', ['100', '50', '0'], [50., 100., 150.]),
            _mk_ax('xb', 'x', 'bottom', ['0', '5', '10'], [40., 120., 200.]),
            _mk_ax('xt', 'x', 'top', ['0', '5', '10'], [40., 120., 200.]),
        ],
        systems=[
            dict(coordinate_id='s1', x_axis_id='xb', y_axis_id='yl'),
            dict(coordinate_id='s2', x_axis_id='xb', y_axis_id='yr'),
            dict(coordinate_id='s3', x_axis_id='xt', y_axis_id='yl'),
            dict(coordinate_id='s4', x_axis_id='xt', y_axis_id='yr'),
        ],
        issues=[],
    ))
    rec4 = _reconcile_equivalent_mirror_systems(coord4, measured)
    assert rec4 is not None and len(coord4['coordinate']['systems']) == 1
    assert coord4['coordinate']['systems'][0]['coordinate_id'] == 's1'

    # R4-b: True dual-Y binds components to primary left+bottom system and records non-blocking ambiguity issue.
    dual_coord = dict(
        axes=[
            dict(axis_id='y_r', dimension='y', side='right', title=None, unit_raw=None, scale_type='linear',
                 increasing_towards='up', tick_labels_order='top_to_bottom', tick_labels=['5', '0'], sequence_complete=True, annotations=[]),
            dict(axis_id='y_l', dimension='y', side='left', title=None, unit_raw=None, scale_type='linear',
                 increasing_towards='up', tick_labels_order='top_to_bottom', tick_labels=['100', '0'], sequence_complete=True, annotations=[]),
            dict(axis_id='x_b', dimension='x', side='bottom', title=None, unit_raw=None, scale_type='linear',
                 increasing_towards='right', tick_labels_order='left_to_right', tick_labels=['0', '10'], sequence_complete=True, annotations=[]),
        ],
        systems=[
            dict(coordinate_id='s_right', x_axis_id='x_b', y_axis_id='y_r'),
            dict(coordinate_id='s_left', x_axis_id='x_b', y_axis_id='y_l'),
        ],
        complete=True,
        issues=[],
    )
    sem_dual = build_semantic_record(
        dict(sample_id='p000', entries=[dict(entry_id='e0')],
             parents=[dict(parent_id='g0', entry_id='e0', kind='curve', children=[dict(child_id='c0')])]),
        [dict(predicted_entry_id='e0', symbol_observation=dict(error=NO_LEGEND_SYMBOL))],
        dict(types=['curve'], other_types=[], complete=True, issues=[]),
        dual_coord,
        images_id='dual.png', image_son_id='p000',
        geometry=dict(instances=[dict(children=[dict(child_id='c0')])]),
    )
    assert sem_dual['coordinate']['bindings'][0]['binding'] == dict(status='resolved', coordinate_id='s_left')
    assert any(it.get('note') == 'dual_axis_secondary_unassigned' for it in sem_dual['coordinate']['issues'])

    # R6: Pre-audit RANSAC fast-path handles 2 extra spurious frame ticks and skips VLM tick_audit!
    axis_r6 = dict(
        axis_id='x', dimension='x', side='bottom', scale_type='linear', increasing_towards='right',
        tick_labels_order='left_to_right', tick_labels=['0', '10', '20', '30'], sequence_complete=True, annotations=[],
    )
    # 2 extra spurious ticks at x=22 and x=175 around real grid [50, 100, 150, 200]
    res_r6 = _try_pre_audit_fast_match(axis_r6, [22.0, 50.0, 100.0, 150.0, 175.0, 200.0], dict(status='bound'))
    assert res_r6 is not None
    audit_r6, unit_r6, rc_r6 = res_r6
    assert unit_r6 is False and rc_r6['method'] == 'pre_audit_ransac_fast_match.v1' and rc_r6['skipped_vlm_tick_audit'] is True
    assert [s['text'] for s in audit_r6['slots'] if s['status'] == 'anchor'] == ['0', '10', '20', '30']

    # R6-empty: Empty physical positions short-circuit immediately without VLM call.
    res_emp = _try_pre_audit_fast_match(dict(axis_r6, scale_type='categorical', tick_labels=['A', 'B']), [], dict(status='held'))
    assert res_emp is not None and res_emp[2]['method'] == 'empty_slot_short_circuit.v1'
