"""CPU unit tests for F2D V5 host upgrades: Qwen4 server, fast-path, mirror dual-axis, stacked bars, dual-view curve, and bar-tip gate."""
import json
from pathlib import Path
import numpy as np
import pytest

from scr.cv_measure.api import _resolve_stacked_bar_chains
from scr.cv_measure.calibration.bar_categories import grouped_bar_categories
from scr.cv_measure.geometry.curve_tabular import build_curve_tabular_rows
from scr.route.axis_view import _reconcile_equivalent_mirror_systems, _try_fast_collinear_audit
from scr.route.bar_tip_values import verify_bar_tip_readings
from scr.vlm import server


def test_qwen4_moe_fp8_server_command_and_prefix_caching(tmp_path):
    root = tmp_path / 'qwen4_fp8'
    root.mkdir()
    config = dict(
        model_type='qwen4_moe',
        architectures=['Qwen4MoeForConditionalGeneration'],
        language_model_only=False,
        quantization_config=dict(quant_method='fp8', activation_scheme='dynamic'),
        text_config=dict(dtype='bfloat16', max_position_embeddings=262144),
    )
    (root / 'config.json').write_text(json.dumps(config))
    for name in ('preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        (root / name).write_text('{}')
    (root / 'model.safetensors.index.json').write_text(
        json.dumps(dict(metadata={'total_size': 4}, weight_map={'layer': 'weights.safetensors'}))
    )
    (root / 'weights.safetensors').write_bytes(b'fake')

    cmd = server.build_command(server.ServerOptions(root, port=8000, max_num_seqs=4))
    assert cmd[cmd.index('--dtype') + 1] == 'auto'
    assert cmd[cmd.index('--max-num-seqs') + 1] == '4'
    assert cmd[cmd.index('--max-num-batched-tokens') + 1] == '4096'
    assert '--enable-prefix-caching' in cmd
    receipt = server.model_receipt(root)
    assert receipt['model_type'] == 'qwen4_moe' and receipt['quantization_method'] == 'fp8'


def test_fast_collinear_audit_accepts_clean_and_rejects_noisy_or_inverted():
    clean_axis = dict(
        axis_id='y', dimension='y', side='left', scale_type='linear',
        increasing_towards='up', tick_labels_order='top_to_bottom',
        tick_labels=['100', '75', '50', '25', '0'], sequence_complete=True, annotations=[],
    )
    positions = [100.0, 150.0, 200.0, 250.0, 300.0]
    res = _try_fast_collinear_audit(clean_axis, positions)
    assert res is not None
    audit, unit, receipt = res
    assert audit['status'] == 'reviewed' and unit is False
    assert receipt['method'] == 'fast_collinear_slot_match.v1'
    assert len(audit['slots']) == 5

    # Noisy tick (> 0.5% residual) must fall back to full VLM audit.
    noisy_pos = [100.0, 150.0, 206.0, 250.0, 300.0]
    assert _try_fast_collinear_audit(clean_axis, noisy_pos) is None

    # Inverted axis must NOT use fast-path.
    inv_axis = {**clean_axis, 'tick_labels': ['0', '25', '50', '75', '100']}
    assert _try_fast_collinear_audit(inv_axis, positions) is None


def test_mirror_equivalent_dual_axis_reconciliation_and_true_dual_scale_preserved():
    def _mk_y_axis(aid, side, labels):
        pos = [100.0, 200.0, 300.0]
        return dict(
            axis_id=aid, dimension='y', side=side, scale_type='linear',
            increasing_towards='up', tick_labels_order='top_to_bottom',
            tick_labels=list(labels), sequence_complete=True, annotations=[],
            tick_audit=dict(
                status='reviewed', original_labels=list(labels), missing_source_indices=[],
                slots=[dict(position=p, status='anchor', text=t, source_index=i, confidence='high')
                       for i, (p, t) in enumerate(zip(pos, labels))],
            ),
        )

    measured = {
        'x': dict(status='bound', positions=[50.0, 150.0, 250.0]),
        'y_left': dict(status='bound', positions=[100.0, 200.0, 300.0]),
        'y_right': dict(status='bound', positions=[100.0, 200.0, 300.0]),
    }

    # Case 1: Equivalent mirror Y-axes (both 100 -> 50 -> 0) collapse to primary left system.
    coord_mirror = dict(coordinate=dict(
        axes=[_mk_y_axis('y_left', 'left', ['100', '50', '0']), _mk_y_axis('y_right', 'right', ['100', '50', '0'])],
        systems=[dict(coordinate_id='sys_l', x_axis_id='x', y_axis_id='y_left'),
                 dict(coordinate_id='sys_r', x_axis_id='x', y_axis_id='y_right')],
        issues=[],
    ))
    rec = _reconcile_equivalent_mirror_systems(coord_mirror, measured)
    assert rec is not None and rec['kept_coordinate_id'] == 'sys_l'
    assert len(coord_mirror['coordinate']['systems']) == 1

    # Case 2: Genuinely different dual Y-scales (0..100 vs 0..5) MUST stay dual/ambiguous!
    coord_dual = dict(coordinate=dict(
        axes=[_mk_y_axis('y_left', 'left', ['100', '50', '0']), _mk_y_axis('y_right', 'right', ['5', '2.5', '0'])],
        systems=[dict(coordinate_id='sys_l', x_axis_id='x', y_axis_id='y_left'),
                 dict(coordinate_id='sys_r', x_axis_id='x', y_axis_id='y_right')],
        issues=[],
    ))
    assert _reconcile_equivalent_mirror_systems(coord_dual, measured) is None
    assert len(coord_dual['coordinate']['systems']) == 2


def test_gutter_aligned_tickless_bar_clustering_v2():
    # Irregular spacing (step ratio 1.6x > 1.3x) confirmed by exact gutter text centroids.
    centres = [('s0', 20), ('s1', 26), ('s0', 60), ('s1', 66), ('s0', 122), ('s1', 128)]
    children, registry = [], {}
    for i, (parent, pos) in enumerate(centres):
        cid = f'{parent}-{i}'
        children.append(dict(
            kind='bar', group_id=parent, component_id=cid, coordinate_id='xy',
            geometry=dict(children=[dict(child_id=cid, bbox=[pos - 3, 20, pos + 3, 90],
                                         orientation_evidence={'orientation': 'vertical'})]),
        ))
        registry[cid] = (parent, dict(orientation='vertical'))
    axis = dict(side='bottom', scale_type='categorical', sequence_complete=True, tick_labels=['A', 'B', 'C'])
    # Without gutter centroids: rejected due to 1.6x step ratio.
    assert 'x' not in grouped_bar_categories(children, registry, {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}},
                                             {'x': dict(raw=axis, slots=[])})
    # With matching gutter text centroids (both list and Route-C dict schema): accepted.
    for payload in ([23.0, 63.0, 125.0], {'reference_normal': 95.0, 'positions': [23.0, 63.0, 125.0]}):
        out = grouped_bar_categories(children, registry, {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}},
                                     {'x': dict(raw=axis, slots=[])},
                                     gutter_tick_sides={'bottom': payload})
        assert out['x']['method'] == 'ordered_bar_cluster_gutter_aligned.v2'
        assert [s['text'] for s in out['x']['slots']] == ['A', 'B', 'C']


def test_stacked_bar_pixel_adjacency_chaining_and_ambiguity_hold():
    # Linear y-axis: y_val = -0.5 * py + 100 -> py=200 is 0, py=150 is 25, py=100 is 50, py=60 is 70.
    cals = {'y': dict(status='valid', kind='linear', slope=-0.5, intercept=100.0)}
    systems = {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}}

    base_row = dict(
        child_id='b0', orientation='vertical', category_index=0, rect_px=[20.0, 150.0, 40.0, 200.0],
        end_a_mask_center=[30.0, 150.0], end_b_mask_center=[30.0, 200.0],
        end_a_value=25.0, end_b_value=0.0, start=0.0, end=25.0, baseline=0.0, segment_delta=25.0, value=25.0,
        stacked=False, measurement_valid=True, baseline_evidence='unique_calibrated_zero_cap',
        baseline_cap='end_b', endpoint_status='measured_from_raster',
    )
    mid_row = dict(
        child_id='b1', orientation='vertical', category_index=0, rect_px=[20.0, 100.0, 40.0, 149.0],
        end_a_mask_center=[30.0, 100.0], end_b_mask_center=[30.0, 149.0],
        end_a_value=50.0, end_b_value=25.5, start=None, end=None, baseline=None, segment_delta=None, value=None,
        stacked=False, measurement_valid=False, baseline_evidence='unresolved',
        endpoint_status='bar_endpoint_roles_unresolved',
    )
    top_row = dict(
        child_id='b2', orientation='vertical', category_index=0, rect_px=[20.0, 60.0, 40.0, 100.0],
        end_a_mask_center=[30.0, 60.0], end_b_mask_center=[30.0, 100.0],
        end_a_value=70.0, end_b_value=50.0, start=None, end=None, baseline=None, segment_delta=None, value=None,
        stacked=False, measurement_valid=False, baseline_evidence='unresolved',
        endpoint_status='bar_endpoint_roles_unresolved',
    )
    comps = [
        dict(kind='bar', coordinate_id='xy', rows=[base_row], measurement_valid_count=1, status='measured'),
        dict(kind='bar', coordinate_id='xy', rows=[mid_row], measurement_valid_count=0, status='held'),
        dict(kind='bar', coordinate_id='xy', rows=[top_row], measurement_valid_count=0, status='held'),
    ]
    _resolve_stacked_bar_chains(comps, systems, cals)
    assert base_row['stacked'] is True and base_row['value'] == pytest.approx(25.0)
    assert mid_row['measurement_valid'] is True and mid_row['value'] == pytest.approx(24.5)
    assert mid_row['baseline_evidence'] == 'stacked_pixel_adjacent_cap'
    assert top_row['measurement_valid'] is True and top_row['value'] == pytest.approx(20.0)
    assert comps[1]['status'] == 'measured' and comps[2]['status'] == 'measured'


def test_dual_view_curve_tabular_export_and_bar_tip_length_gate():
    # 1. Dual-view curve export compacts 201 dense linear+corner pixels to <= 12 keypoints.
    xs = np.linspace(0.0, 10.0, 201)
    ys = np.where(xs <= 5.0, 2.0 * xs, 10.0 - 1.5 * (xs - 5.0))
    dense_rows = [dict(x=float(x), y=float(y), measurement_valid=True) for x, y in zip(xs, ys)]
    x_cal = dict(status='valid', kind='linear', values=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    tab = build_curve_tabular_rows(dense_rows, x_cal)
    assert tab['dense_count'] == 201
    assert 5 <= tab['tabular_count'] <= 12
    # Must preserve the sharp corner at x=5.0!
    assert any(abs(r['x'] - 5.0) < 0.1 and abs(r['y'] - 10.0) < 0.2 for r in tab['rows'])

    # 2. Value-label-first VLM bar reading: accepts valid finite readings, ignores null/low-confidence/non-numeric ones.
    targets = [
        dict(key='bar_0', child_id='c0', span_px=40.0),
        dict(key='bar_1', child_id='c1', span_px=80.0),
        dict(key='bar_2', child_id='c2', span_px=120.0),
        dict(key='bar_3', child_id='c3', span_px=160.0),
    ]
    good_readings = {
        'bar_0': dict(text='20', confidence='high'),
        'bar_1': dict(text='1,240', confidence='medium'),
        'bar_2': dict(text='61.5%', confidence='high'),
        'bar_3': dict(text=None, confidence='low'),
    }
    ov, rc = verify_bar_tip_readings(targets, good_readings)
    assert rc['accepted'] is True and len(ov) == 3
    assert ov['c0']['value'] == 20.0 and ov['c1']['value'] == 1240.0 and ov['c2']['value'] == pytest.approx(0.615)

    empty_readings = {
        'bar_0': dict(text='p<0.05', confidence='high'),
        'bar_1': dict(text='n=10', confidence='medium'),
        'bar_2': dict(text='42', confidence='low'),
        'bar_3': dict(text=None, confidence='low'),
    }
    ov_bad, rc_bad = verify_bar_tip_readings(targets, empty_readings)
    assert rc_bad['accepted'] is False and ov_bad == {}
