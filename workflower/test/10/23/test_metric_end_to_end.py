"""Post-inference evaluator tests with generated GT and prediction fixtures.

No model inference, source-project runtime, or actual-model accuracy is tested.
"""
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

from PIL import Image
import pytest

from scr.route import datasets
from scr.metric import end_to_end


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Roles are host configuration: the fixture declares which path is the benchmark.
ROLES = {}


@pytest.fixture
def native(tmp_path, monkeypatch):
    root = tmp_path / 'benchmark'
    rows = []
    for sid in ('source-a', 'source-b', 'source-c'):
        folder = root / 'samples' / sid
        folder.mkdir(parents=True)
        Image.new('RGB', (100, 100), 'white').save(folder / 'image.png')
        oracle = dict(panels=[
            dict(region_id='GT-main', tight_bbox_norm=[.05, .05, .95, .95],
                 series=[dict(family='curve', series_id='GT-C'), dict(family='bar', series_id='GT-B')]),
            dict(region_id='GT-inset', tight_bbox_norm=[.55, .15, .85, .45],
                 series=[dict(family='scatter', series_id='GT-S')])])
        consumer = dict(regions=[dict(region_id='GT-main', parent_region_id=None),
                                 dict(region_id='GT-inset', parent_region_id='GT-main')])
        for name, body in [('oracle.json', oracle), ('consumer_view.json', consumer)]:
            (folder / name).write_text(json.dumps(body))
        rows.append(dict(sample_id=sid, split='exploit', primary_group='fixture', subgroup='fixture',
            source={'kind': 'procedural_gap_fill'},
            files={name: sha(folder / name) for name in ('image.png', 'oracle.json', 'consumer_view.json')}))
    (root / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (root / 'manifests').mkdir()
    (root / 'manifests/release_manifest.json').write_text(json.dumps({'sample_count': 3}))
    ROLES.clear(); ROLES['benchmark'] = str(root)
    return root


def view(vid, bbox, types, series_ids, parent=None, crop=None):
    return dict(view_id=vid, status='complete',
        view=dict(view_id=vid, detection_bbox=bbox, crop_bbox=crop or [round(v * 100) for v in bbox],
                  source_size_hw=[100, 100], parent_view_id=parent,
                  panel_provenance={'method': 'yolo_proposal'}),
        chart_type=dict(chart_type=dict(types=types, other_types=[], complete=True)),
        semantic=dict(legend=dict(series=[{'series_id': sid} for sid in series_ids])),
        measurement=dict(components=[dict(series_id=sid, group_id='visual-' + sid,
            rows=[dict(released=True), dict(released=True)]) for sid in series_ids]))


def prediction(native, sid='source-a'):
    # Deliberately reverse panel ordering; neither panel nor series IDs match GT.
    return dict(format='f2d-result.v1', status='complete', source_unchanged=True,
        routing=dict(decision='yolo_panel_split',detector_status='complete'),
        source_sha256=sha(native / 'samples' / sid / 'image.png'), candidate_count=6, released_count=6,
        views=[view('prediction-small', [.55, .15, .85, .45], ['scatter'], ['unrelated-7'], 'prediction-large'),
               view('prediction-large', [.05, .05, .95, .95], ['bar', 'curve'], ['unrelated-3', 'unrelated-1'])])


def record(tmp_path, native, payload, sid='source-a', *, raw_boxes=None):
    path = tmp_path / (sid + '-prediction.json')
    path.write_text(json.dumps(payload))
    trace = tmp_path / sid / 'panels'
    trace.mkdir(parents=True, exist_ok=True)
    if raw_boxes is None:
        raw_boxes = [e['view']['detection_bbox'] for e in payload.get('views', [])]
    manifest = dict(normalization=dict(source_sha256=payload['source_sha256']),
                    detections=[dict(bbox=box) for box in raw_boxes])
    (trace / 'crop_manifest.json').write_text(json.dumps(manifest))
    return dict(sample_id=sid, role=datasets.dataset_role(native, ROLES), dataset_path=str(native),
        prediction_path=str(path), trace_dir=str(tmp_path / sid), image_path=str(native / 'samples' / sid / 'image.png'))


def test_geometry_matching_count_coverage_and_subset_scope(native, tmp_path):
    result = end_to_end.evaluate_run([record(tmp_path, native, prediction(native))], roles=ROLES)
    sample = result['samples'][0]['evaluation']
    assert sample['status'] == 'evaluated' and not sample['prediction_errors']
    assert sample['counts']['matched_panels'] == 2
    assert sample['metrics']['panel_recall'] == sample['metrics']['panel_precision'] == 1
    assert sample['metrics']['detection_iou_all_GT_mean'] == 1
    assert sample['metrics']['chart_family_exact_assessed'] == sample['metrics']['series_count_exact_all_GT'] == 1
    assert sample['metrics']['chart_family_assessed_panels'] == sample['counts']['matched_panels'] == 2
    assert sample['metrics']['hierarchy_exact_all_GT'] == 1
    assert sample['metrics']['released_series_count_fraction_capped'] == 1
    pairs = sample['matching']['matches']
    assert pairs[0]['predicted_view_id'] == 'prediction-small' and pairs[0]['target_region_id'] == 'GT-inset'
    assert sample['mask_quality']['status'] == sample['numeric_quality']['status'] == 'not_evaluated'
    assert result['benchmark_subset']['scope'] == 'selected_benchmark_subset_only'
    assert result['benchmark_subset']['selected_count'] == 1 and result['benchmark_subset']['full_library_count'] == 3
    assert result['datasets'][0]['subset_summary_eligible'] and not result['datasets'][0]['aggregate_eligible']


def test_an_incomplete_family_reading_leaves_the_family_denominator(native, tmp_path):
    payload = prediction(native)
    for entry in payload['views']:
        entry['chart_type'] = dict(chart_type=dict(types=[], other_types=[], complete=False))
    sample = end_to_end.evaluate_run([record(tmp_path, native, payload)], roles=ROLES)['samples'][0]['evaluation']
    assert sample['status'] == 'evaluated'
    assert sample['metrics']['chart_family_assessed_panels'] == 0
    assert sample['metrics']['chart_family_exact_assessed'] is None
    assert all(row['chart_family_observable'] is False for row in sample['matching']['matches'])


def test_recovered_frame_has_its_own_match_and_never_counts_for_detector(native, tmp_path):
    payload = prediction(native)
    payload['views'][0]['view']['panel_provenance'] = dict(method='cartesian_frame_fallback')
    raw = [payload['views'][1]['view']['detection_bbox'], [.2, .2, .3, .3]]
    report = end_to_end.evaluate_run([record(tmp_path, native, payload, raw_boxes=raw)], roles=ROLES)
    for scored in (report['samples'][0]['evaluation'], report['benchmark_subset']['summary']):
        assert scored['counts']['detector_matched_panels'] == 1 and scored['counts']['split_matched_panels'] == 2
        assert scored['metrics']['panel_precision'] == scored['metrics']['panel_recall'] == .5
        assert scored['metrics']['split_precision'] == scored['metrics']['split_recall'] == 1
        assert scored['metrics']['detection_iou_all_GT_mean'] == .5
        assert scored['panel_provenance']['cartesian_frame_fallback'] == dict(predicted=1, matched=1)
    sample = report['samples'][0]['evaluation']
    assert sample['detector_matching']['matches'] == [dict(proposal_index=0,target_region_id='GT-main',iou=1.)]
    assert sample['matching']['matches'][0]['panel_provenance'] == 'cartesian_frame_fallback'


def test_assignment_prioritizes_valid_match_count_then_valid_iou(monkeypatch):
    values = [[.51, .49], [1., .51]]
    monkeypatch.setattr(end_to_end, '_iou', lambda p, t: values[p][t])
    matches = end_to_end._matches([0, 1], [0, 1], .5)
    assert [(p, t) for p, t, _ in matches] == [(0, 0), (1, 1)]


def test_failed_sources_remain_in_gt_denominators_and_extra_detections_reduce_precision(native, tmp_path):
    first = prediction(native)
    first['views'].append(view('extra', [.01, .8, .1, .99], ['curve'], ['spurious']))
    failed = dict(prediction(native, 'source-b'), status='failed', views=[], candidate_count=0, released_count=0)
    result = end_to_end.evaluate_run([record(tmp_path, native, first), record(tmp_path, native, failed, 'source-b')], roles=ROLES)
    summary = result['benchmark_subset']['summary']
    assert summary['evaluated_samples'] == 2 and summary['counts']['target_panels'] == 4
    assert summary['counts']['missed_panels'] == 2 and summary['counts']['extra_panels'] == 1
    assert summary['metrics']['panel_precision'] == pytest.approx(2 / 3)
    assert summary['metrics']['panel_recall'] == .5
    # A panel whose family was never observed leaves the family denominator;
    # it is not scored as a wrong family.
    assert summary['metrics']['chart_family_assessed_panels'] == 2
    assert summary['metrics']['chart_family_exact_assessed'] == 1
    assert summary['source_computable_fraction'] == .5
    assert summary['source_publication_fraction'] == 0
    assert summary['inference_status_counts'] == {'complete': 1, 'failed': 1}


def test_crop_is_secondary_and_hierarchy_requires_matched_parent(native, tmp_path):
    payload = prediction(native)
    payload['views'] = payload['views'][:1]
    payload['views'][0]['view']['crop_bbox'] = [50, 10, 90, 50]
    result = end_to_end.evaluate_run([record(tmp_path, native, payload)], roles=ROLES)['samples'][0]['evaluation']
    assert result['metrics']['detection_iou_matched_mean'] == 1
    assert result['metrics']['crop_iou_matched_mean'] == pytest.approx(.5625)
    assert result['metrics']['hierarchy_exact_all_GT'] == 0
    assert result['metrics']['series_count_exact_all_GT'] == .5


@pytest.mark.parametrize('failure', ['missing', 'running'])
def test_all_predictions_finalized_before_any_gt_read(native, tmp_path, monkeypatch, failure):
    records = [record(tmp_path, native, prediction(native)),
               record(tmp_path, native, prediction(native, 'source-b'), 'source-b')]
    second = Path(records[1]['prediction_path'])
    if failure == 'missing':
        second.unlink()
    else:
        second.write_text(json.dumps({'status': 'running'}))
    gt_calls = []
    monkeypatch.setattr(end_to_end, 'read_evaluation_targets', lambda *args: gt_calls.append(args))
    with pytest.raises(ValueError, match='predictions_not_finalized'):
        end_to_end.evaluate_run(records, roles=ROLES)
    assert not gt_calls


def test_identity_or_malformed_prediction_does_not_erase_valid_gt_denominator(native, tmp_path):
    changed = prediction(native)
    changed['source_sha256'] = '0' * 64
    malformed = prediction(native, 'source-b')
    malformed['views'][1]['view_id'] = malformed['views'][0]['view_id']
    result = end_to_end.evaluate_run([record(tmp_path, native, changed), record(tmp_path, native, malformed, 'source-b')], roles=ROLES)
    assert result['samples'][0]['input_errors'] == ['prediction_source_identity_unverified']
    assert not result['samples'][0]['prediction_usable']
    assert 'duplicate_predicted_view_identity' in result['samples'][1]['evaluation']['prediction_errors'][0]
    assert result['benchmark_subset']['summary']['counts']['target_panels'] == 4
    summary = result['benchmark_subset']['summary']
    assert summary['metrics']['input_panel_scope_recall'] == 0
    # The second source has duplicate view IDs after splitting, but its raw
    # detector proposals are independently valid and match both GT panels.
    assert summary['metrics']['panel_recall'] == .5


def test_gt_hash_failures_are_explicit_evaluation_exclusions(native, tmp_path):
    (native / 'samples/source-a/oracle.json').write_text('tampered')
    result = end_to_end.evaluate_run([record(tmp_path, native, prediction(native))], roles=ROLES)
    assert result['samples'][0]['evaluation']['status'] == 'error'
    assert 'hash_mismatch' in result['samples'][0]['evaluation']['error']
    summary = result['benchmark_subset']['summary']
    assert summary['expected_samples'] == summary['evaluation_error_count'] == 1
    assert summary['evaluated_samples'] == 0 and summary['metrics']['panel_recall'] is None


def test_series_count_is_not_series_identity_and_never_exceeds_one(native, tmp_path):
    payload = prediction(native)
    large = payload['views'][1]
    large['semantic']['legend']['series'].append({'series_id': 'extra-semantic'})
    large['measurement']['components'].append(dict(series_id='extra-semantic', rows=[{'released': True}]))
    result = end_to_end.evaluate_run([record(tmp_path, native, payload)], roles=ROLES)['samples'][0]['evaluation']
    assert result['metrics']['series_count_exact_all_GT'] == .5
    assert result['metrics']['released_series_count_fraction_capped'] == 1
    assert result['matching']['matches'][1]['series_count_excess'] == 1
    assert 'no series identity correctness' in result['count_policy']


def test_role_and_duplicate_records_are_rejected(native, tmp_path):
    item = record(tmp_path, native, prediction(native))
    with pytest.raises(ValueError, match='duplicate_evaluation_record'):
        end_to_end.evaluate_run([item, item], roles=ROLES)
    with pytest.raises(ValueError, match='role_mismatch'):
        end_to_end.evaluate_run([dict(item, role='showcase')], roles=ROLES)


def test_sqlite_roles_are_per_sample_only_and_source_unchanged(native, tmp_path, monkeypatch):
    records = [record(tmp_path, native, prediction(native))]
    databases = []
    for role in ('showcase', 'historical'):
        root = tmp_path / role
        root.mkdir()
        Image.new('RGB', (100, 100), 'white').save(root / 'image.png')
        path = root / 'figure2data.sqlite3'
        with sqlite3.connect(path) as con:
            con.execute('CREATE TABLE samples(sample_id TEXT,image_path TEXT,image_sha256 TEXT,split TEXT,source_kind TEXT,recipe_id TEXT,license TEXT,human_status TEXT,parameter_group TEXT,template_group TEXT,style_group TEXT)')
            con.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (role, 'image.png', sha(root / 'image.png'), 'test', 'synthetic', 'fixture', 'CC0', 'pending', 'p', 't', 's'))
            con.execute('CREATE TABLE documents(sample_id TEXT,kind TEXT,encoding TEXT,payload BLOB,uncompressed_bytes INT,sha256 TEXT)')
            for kind, body in [('truth', dict(figure=dict(panels=[{'chart_family': 'pie'}]), series=[{'series_id': 'pie-container'}])), ('eval', {})]:
                raw = json.dumps(body).encode()
                con.execute('INSERT INTO documents VALUES(?,?,?,?,?,?)', (role, kind, 'zlib-json', zlib.compress(raw), len(raw), hashlib.sha256(raw).hexdigest()))
        payload = dict(status='held', views=[], source_sha256=sha(root / 'image.png'), source_unchanged=True, candidate_count=0, released_count=0)
        pp = root / 'prediction.json'
        pp.write_text(json.dumps(payload))
        records.append(dict(sample_id=role, role=role, dataset_path=str(path), prediction_path=str(pp), trace_dir=str(root), image_path=str(root / 'image.png')))
        databases.append((path, sha(path)))
        if role == 'showcase':
            # The showcase role exists because this run declares the path.
            roles = dict(ROLES, showcase=str(path))
    result = end_to_end.evaluate_run(records, roles=roles)
    assert result['benchmark_subset']['selected_count'] == 1
    assert result['excluded_from_aggregates'] == {'showcase': ['showcase'], 'historical': ['historical']}
    for sample in result['samples'][1:]:
        # Legacy sidecars are reported as unsupported, never silently scored.
        assert sample['evaluation'] == dict(status='unsupported_target',
            reason='native_oracle_documents_required_for_evaluation',
            available_documents=['eval', 'truth'])
    assert all(sha(path) == before and not list(path.parent.glob('*.sqlite3-*')) for path, before in databases)
