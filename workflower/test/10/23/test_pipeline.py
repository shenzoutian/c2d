"""Integration contracts with MOCK VLM/ISeg, real crop/storage/scope/measurement.

Synthetic pixels and deterministic fake model outputs test orchestration only.
They are not model accuracy evidence or a claim about current renderer output.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ISeg.ISeg_f2d.storage import Archive, Writer
from scr.route.pipeline import Pipeline
from scr.vlm.runtime import VLMRuntime
from scr.route.contracts.semantic import TRACE_PREFIX


LEGEND_BOXES = {'Alpha': [78, 10, 115, 22], 'Beta': [78, 27, 115, 39]}


def make_source(path, panels=1):
    image = Image.new('RGB', (120 * panels, 120), 'white')
    draw = ImageDraw.Draw(image)
    for offset in range(0, 120 * panels, 120):
        for name, color in [('Alpha', 'red'), ('Beta', 'blue')]:
            x0, y0, x1, y1 = LEGEND_BOXES[name]
            draw.rectangle((x0 + offset, y0, x1 - 1 + offset, y1 - 1), fill=color)
        draw.point((60 + offset, 60), fill='red')
        draw.point((80 + offset, 40), fill='blue')
    image.save(path)
    return path


def semantic(images_id, view_id, *, with_legend=True):
    # Deliberately reverse committed entry/series order versus physical legend.
    entries = [dict(entry_id='entry-b', text='Beta', label_role='series',
                    binding=dict(status='resolved', series_ids=['series-b'])),
               dict(entry_id='entry-a', text='Alpha', label_role='series',
                    binding=dict(status='resolved', series_ids=['series-a']))]
    series = [dict(series_id='series-b', components=[dict(component_id='component-b',subseries_id='sub-b',
                    type='scatter', color=dict(description=None, rgb_hint='#0000FF'),
                    marker=dict(shape='circle', filled=True))]),
              dict(series_id='series-a', components=[dict(component_id='component-a',subseries_id='sub-a',
                    type='scatter', color=dict(description=None, rgb_hint='#FF0000'),
                    marker=dict(shape='circle', filled=True))])]
    x = dict(axis_id='x', dimension='x', side='bottom', title=None, unit_raw=None,
             scale_type='linear', increasing_towards='right', tick_labels_order='left_to_right', tick_labels=['0', '5', '10'], sequence_complete=True, annotations=[])
    y = dict(x, axis_id='y', dimension='y', side='left', increasing_towards='up', tick_labels_order='top_to_bottom', tick_labels=['10', '5', '0'])
    return dict(schema_version='f2d.vlm.v7', images_id=images_id, image_son_id=view_id,
        chart_type=dict(types=['scatter'], other_types=[], complete=True),
        legend=dict(entries=entries if with_legend else [], series=series, complete=True),
        coordinate=dict(axes=[x, y], systems=[dict(coordinate_id='xy', x_axis_id='x', y_axis_id='y')],
            bindings=[dict(component_id=cid, binding=dict(status='resolved', coordinate_id='xy'))
                      for cid in ['component-b', 'component-a']], complete=True))


class FakeClient:
    """MOCK task payloads, through real VLMRuntime validators and sequencing."""
    max_attempts = 1

    def __init__(self, *, with_legend=True, fail=None, chart_body=None):
        self.layout_type = 'single'
        self.with_legend = with_legend
        self.fail = fail
        self.chart_body = chart_body
        self.calls = []
        self.response_traces = [dict(mock=True, task='previous-run')]

    def complete_json(self, image, **kwargs):
        schema = kwargs['response_schema_name']
        task = schema.removeprefix(TRACE_PREFIX+'_')
        context = kwargs.get('request_context', {})
        call = dict(task=task, view_id=context.get('image_son_id'), image=str(image),
                    context=deepcopy(context), mock=True)
        self.calls.append(call)
        self.response_traces.append(call)
        if (task, call['view_id']) == self.fail:
            return dict(status='failed', error='mock-task-failure')
        if task == 'layout':
            payload=dict(schema_version='f2d.vlm.v7',images_id=context['images_id'],image_son_id=None,
                layout=dict(layout_type=self.layout_type,complete=self.layout_type!='unknown',issues=[]))
        elif task == 'tick_audit':
            labels=context['original_labels']
            slots = {f'slot_{i}': dict(status='anchor', text=t,
                     **({'source_index':i} if context['scale_type']=='categorical' else {'confidence':'high'}))
                     for i,t in enumerate(labels)}
            payload=dict(slots=slots,missing_source_indices=[],category_unit=False)
        elif task == 'symbol_observation':
            with Image.open(kwargs['additional_image_paths'][0]) as mask_image:
                ys,xs=np.nonzero(np.array(mask_image))
            with Image.open(image) as opened:
                red,green,blue=opened.getpixel((int(xs[0]),int(ys[0])))
            payload={'observation':dict(status='readable' if self.with_legend else 'unassigned',observed_text=('Alpha' if red>blue else 'Beta') if self.with_legend else None,reason='CPU fixture', uniqueness='unique' if self.with_legend else 'none', candidate_texts=[], color=dict(description=None,rgb_hint='#FF0000' if red>blue else '#0000FF'))}
        else:
            record = semantic(context['images_id'], context['image_son_id'], with_legend=self.with_legend)
            payload = {key: record[key] for key in ('schema_version', 'images_id', 'image_son_id', task)}
            if task == 'coordinate':payload['coordinate'].pop('bindings')
            if task == 'chart_type' and self.chart_body is not None:
                payload['chart_type'] = deepcopy(self.chart_body)
        kwargs['response_validator'](payload)
        return dict(payload, status='ok', provenance=dict(mock=True, kind='synthetic-semantic-fixture'))


class FakePredictor:
    """MOCK model Masks, persisted with the production lossless Writer."""
    def __init__(self, *, fail_view=None, duplicate_coverage=False):
        self.fail_view = fail_view
        self.duplicate_coverage = duplicate_coverage
        self.calls = []

    def predict(self, image, output, *, sample_id):
        with Image.open(image) as opened:
            width, height = opened.size
            decoded_sha = hashlib.sha256(opened.convert('RGB').tobytes()).hexdigest()
        self.calls.append(dict(image=str(image), output=str(output), sample_id=sample_id, decoded_sha=decoded_sha))
        if sample_id == self.fail_view:
            raise RuntimeError('mock-segmentation-failure')
        axes = np.zeros((height, width), np.uint8)
        left, middle_x, right = width // 8, width // 2, width * 7 // 8
        top, middle_y, bottom = height // 8, height // 2, height * 7 // 8
        axes[bottom, left:right + 1] = 255
        axes[top:bottom + 1, left] = 255
        for x in (left, middle_x, right):
            axes[bottom:min(height, bottom + 5), x] = 255
        for y in (top, middle_y, bottom):
            axes[y, max(0, left - 4):left + 1] = 255
        writer = Writer(output, sample_id)
        index = dict(format='iseg-f2d-mask.v2',sample_id=sample_id,
            shape=[height,width],visual_interface='rgb_shape_v1',children_status='computed',
            parent_semantics='predicted_legend_entry_and_type',coordinate_space='view_pixels',
            parents=[],entries=[],axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=[height,width],mask='axes'),
            provenance=dict(mock=True,kind='synthetic-segmentation-fixture'))
        try:
            writer.add('axes', axes, 'coordinate')
            # Predicted group IDs intentionally name the opposite semantic ID.
            # The group order also opposes physical legend order.
            for name, gid, x, y in [('Beta', 'series-a', middle_x + (right-left)//4, middle_y - (bottom-top)//4),
                                     ('Alpha', 'series-b', middle_x, middle_y)]:
                mask = np.zeros_like(axes)
                if self.duplicate_coverage:
                    mask[middle_y:middle_y + 2, middle_x:middle_x + 2] = 64
                else:
                    mask[y, x] = 255
                key = gid + '.point'
                writer.add(key, mask)
                index['parents'].append(dict(parent_id=gid,entry_id=gid,kind='scatter',type_score=.99,
                    children=[dict(child_id=gid+'.child',geometry_mask=key,visible_mask=key,presence_score=.99)]))
                legend=np.zeros_like(axes)
                x0,y0,x1,y1=LEGEND_BOXES[name];legend[y0:y1,x0:x1]=255
                visual=gid+'.npz';np.savez(Path(output)/visual,rgb=np.zeros((32,32,3)))
                index['entries'].append(dict(entry_id=gid,box=LEGEND_BOXES[name],symbol_mask=writer.add(gid+'.legend',legend,'legend'),visual=dict(file=visual)))
            index['storage'] = deepcopy(writer.storage)
        finally:
            writer.close()
        return index




def setup_pipeline(source, *, with_legend=True, fail_task=None,
                   fail_view=None, duplicate_coverage=False, chart_body=None):
    client = FakeClient(with_legend=with_legend, fail=fail_task, chart_body=chart_body)
    predictor = FakePredictor(fail_view=fail_view, duplicate_coverage=duplicate_coverage)
    pipeline = Pipeline(vlm=VLMRuntime(client, model='mock-no-network'), predictor=predictor)
    return pipeline, client, predictor


def test_the_measurement_policy_reaches_every_calibration(tmp_path, monkeypatch):
    import scr.cv_measure as measurement_module
    captured = {}
    real = measurement_module.measure

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(measurement_module, 'measure', spy)
    source = make_source(tmp_path / 'source.png')
    pipeline, _, _ = setup_pipeline(source)
    pipeline.run(source, tmp_path / 'run')
    assert captured['allow_declared_inverted_axes'] is False

    captured.clear()
    pipeline, _, _ = setup_pipeline(source)
    pipeline.measure_options = dict(allow_declared_inverted_axes=True)
    pipeline.run(source, tmp_path / 'run-opt-in')
    assert captured['allow_declared_inverted_axes'] is True


def test_numeric_pipeline_uses_anchored_identity_not_order_or_group_id(tmp_path):
    source = make_source(tmp_path / 'source.png')
    original = source.read_bytes()
    pipeline, client, predictor = setup_pipeline(source)
    result = pipeline.run(source, tmp_path / 'run')
    assert result['status'] == 'complete', result
    assert result['candidate_count'] == result['released_count'] == 2
    assert source.read_bytes() == original and result['source_unchanged']
    assert result['routing']['detector_status']=='skipped'
    assert [call['task'] for call in client.calls] == ['layout', 'chart_type', 'symbol_observation', 'symbol_observation', 'coordinate', 'tick_audit', 'tick_audit']
    assert client.calls[-3]['context']['chart_type']['types'] == ['scatter']
    assert 'legend' not in client.calls[-1]['context']
    assert Path(client.calls[-3]['image']).name == 'normalized.png'
    assert client.calls[-1]['context']['positions']
    folder = tmp_path/'run/views/p000/mask'
    assert (folder/'coordinate_original.json').exists() and (folder/'axis-1-slots.json').exists()
    components = {item['component_id']: item for item in result['views'][0]['measurement']['components']}
    assert components['series-b.child']['group_id'] == 'series-b'
    assert components['series-a.child']['group_id'] == 'series-a'
    assert components['series-b.child']['rows'][0]['x'] == pytest.approx(5.)
    assert components['series-b.child']['rows'][0]['y'] == pytest.approx(5.)
    # On the native 120 px fixture the three x ticks are at 15, 60 and 105.
    # The fake predictor places Beta at x=82, a whole-pixel offset of 22 from 60.
    assert components['series-a.child']['rows'][0]['x'] == pytest.approx((82-15)*10/90)
    assert all(row['released'] for item in components.values() for row in item['rows'])
    assert set(predictor.calls[0])=={'image','output','sample_id','decoded_sha'}
    traces = json.loads((tmp_path / 'run/provider_traces.json').read_text())
    assert all(trace['mock'] and trace['task'] != 'previous-run' for trace in traces)
    assert result['views'][0]['branches'][0]['measurement']['model_provenance']['mock']
    assert result['model_quality'][0]['mock']


def test_no_legend_keeps_none_and_never_binds_same_named_groups(tmp_path):
    source = make_source(tmp_path / 'source.png')
    pipeline, client, predictor = setup_pipeline(source, with_legend=False)
    result = pipeline.run(source, tmp_path / 'run')
    assert result['status'] == 'partial', result
    assert result['candidate_count'] == result['released_count'] == 2
    assert [call['task'] for call in client.calls] == ['layout', 'chart_type', 'symbol_observation', 'symbol_observation', 'coordinate', 'tick_audit', 'tick_audit']
    assert 'mode' not in predictor.calls[0]
    measured = result['views'][0]['measurement']
    assert all(item['rows'][0]['legend_text'] is None for item in measured['components'])
    assert all(item['series_id']==item['entry_ids'][0] for item in measured['components'])
    assert all('legend_entry_text_unresolved' in item['quality_warnings'] for item in measured['components'])


@pytest.mark.parametrize('kind', ['inset', 'subplot', 'non_chart', 'unknown'])
def test_unavailable_split_or_unclassified_layout_preserves_whole_image_recovery(tmp_path,kind):
    source=make_source(tmp_path/'source.png')
    pipeline,client,predictor=setup_pipeline(source)
    client.layout_type=kind
    result=pipeline.run(source,tmp_path/'run')
    assert len(predictor.calls)==1 and result['released_count']==2
    assert result['layout_observation']['layout']['layout_type']==kind
    assert result['routing']['decision']=='unsplit_full_image_recovery'
    assert result['routing']['detector_status']==('failed' if kind in ('inset','subplot') else 'skipped')
    assert result['source_unchanged']


def test_layout_failure_is_explicit_and_never_assumes_single(tmp_path):
    source=make_source(tmp_path/'source.png')
    pipeline,client,predictor=setup_pipeline(source,fail_task=('layout',None))
    result=pipeline.run(source,tmp_path/'run')
    assert result['routing']['layout_type']=='unknown' and len(predictor.calls)==1
    assert result['released_count']==2 and 'layout inference failed' in result['layout_error']


@pytest.mark.parametrize('failure',['chart_type','segmentation'])
def test_single_view_failure_is_retained(tmp_path,failure):
    source=make_source(tmp_path/'source.png')
    pipeline,client,predictor=setup_pipeline(source,
        fail_task=('chart_type','p000') if failure=='chart_type' else None,
        fail_view='p000' if failure=='segmentation' else None)
    result=pipeline.run(source,tmp_path/'run')
    if failure=='chart_type':
        assert result['released_count']==2 and 'mock-' in result['views'][0]['chart_type_error']
    else:
        assert result['status']=='failed' and result['released_count']==0
        assert 'mock-' in result['views'][0]['error']
    assert result['source_unchanged']


def test_coordinate_failure_preserves_child_geometry_and_accounts_for_every_parent(tmp_path):
    source = make_source(tmp_path / 'source.png')
    pipeline, _, predictor = setup_pipeline(source,
        fail_task=('coordinate', 'p000'))
    result = pipeline.run(source, tmp_path / 'run')
    assert result['released_count'] == 0
    view = result['views'][0]
    index = json.loads(Path(view['mask_index']).read_text())
    assert len(index['parents']) == 2 and len(predictor.calls) == 1
    assert view['branches'][0]['mask_index'] == view['mask_index']
    assert list((tmp_path / 'run').rglob('geometry.json')) == [
        tmp_path / 'run/views/p000/mask/measurement/geometry.json']
    measurement = json.loads((tmp_path / 'run/views/p000/mask/measurement/measurement.json').read_text())
    assert (tmp_path / 'run/views/p000/mask/coordinate_error.json').exists()
    assert all(len(c['geometry']['children'][0]['center']) == 2 for c in measurement['components'])
    assert len(measurement['parents']) == 2
    for parent in measurement['parents']:
        assert parent['input_child_ids'] == parent['attempted_child_ids'] and not parent['numeric_child_ids']
        assert parent['child_outcomes'][0]['status'] == 'pixel_only'


def test_overlapping_gray_masks_keep_two_distinct_child_rows_and_overlap_evidence(tmp_path):
    # Interface coverage regression only: does not assert this four-pixel 64
    # raster is emitted by the current ISeg scatter renderer.
    source = make_source(tmp_path / 'source.png')
    pipeline, _, _ = setup_pipeline(source, duplicate_coverage=True)
    result = pipeline.run(source, tmp_path / 'run')
    assert result['candidate_count'] == 2 and result['released_count'] == 2
    components = result['views'][0]['measurement']['components']
    assert len(components) == 2
    assert all(item['rows'][0]['measurement_valid'] for item in components)
    assert len({c['rows'][0]['child_id'] for c in components})==2
    assert all('component_mask_identity_overlap' in item['quality_warnings'] for item in components)


@pytest.mark.parametrize('declared', ['pie', 'donut', 'boxplot'])
def test_unsupported_chart_family_keeps_mask_evidence_and_never_measures_rgb(tmp_path, monkeypatch, declared):
    """One unsupported family is recorded as held; no RGB measurement path exists."""
    source = make_source(tmp_path / 'source.png')
    original = source.read_bytes()
    pipeline, client, predictor = setup_pipeline(source,
        chart_body=dict(types=[], other_types=[declared], complete=True))
    result = pipeline.run(source, tmp_path / 'run')
    view = result['views'][0]
    assert [branch['branch'] for branch in view['branches']] == [declared,'mask']
    branch = view['branches'][0]
    assert branch['status'] == 'held' and branch['reason'] == 'unsupported_chart_family'
    assert 'measurement' not in branch
    assert result['status'] == view['status'] == 'partial'
    assert result['candidate_count'] == result['released_count'] == 2
    assert all(c['kind']=='scatter' for c in view['measurement']['components'])
    assert len(predictor.calls) == 1
    assert Path(view['mask_index']).is_file()
    assert source.read_bytes() == original and result['source_unchanged']


def test_mixed_unsupported_family_still_measures_the_mask_branch(tmp_path):
    source = make_source(tmp_path / 'source.png')
    pipeline, client, predictor = setup_pipeline(source,
        chart_body=dict(types=['scatter'], other_types=['pie'], complete=True))
    result = pipeline.run(source, tmp_path / 'run')
    assert result['status'] == 'partial' and result['views'][0]['status'] == 'partial', result
    assert result['candidate_count'] == result['released_count'] == 2
    branches = result['views'][0]['branches']
    assert [(branch['branch'], branch['status']) for branch in branches] == [('pie', 'held'), ('mask', 'complete')]
    assert all(row['released'] for item in result['views'][0]['measurement']['components'] for row in item['rows'])
    assert [call['task'] for call in client.calls] == ['layout', 'chart_type', 'symbol_observation', 'symbol_observation', 'coordinate', 'tick_audit', 'tick_audit']
    assert len(predictor.calls) == 1 and 'mode' not in predictor.calls[0]
    assert list((tmp_path / 'run').rglob('geometry.json')) == [
        tmp_path / 'run/views/p000/mask/measurement/geometry.json']
