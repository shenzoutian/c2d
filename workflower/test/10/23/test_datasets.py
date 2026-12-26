"""Read-only catalog/GT boundary tests; generated fixture data, no inference."""
from pathlib import Path
import hashlib
import json
import sqlite3
import zlib

from PIL import Image
import pytest

from scr.route import datasets


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def native(tmp_path):
    root = tmp_path / 'native'
    rows = []
    for sid in ('sample-a', 'sample-b'):
        folder = root / 'samples' / sid
        folder.mkdir(parents=True)
        Image.new('RGB', (10, 10), 'white').save(folder / 'image.png')
        (folder / 'oracle.json').write_text(json.dumps({'schema_version': 'mock-oracle.v1', 'truth': [1, 2]}))
        (folder / 'consumer_view.json').write_text(json.dumps({'schema_version': 'mock-consumer.v1', 'axes': ['gt-axis']}))
        rows.append(dict(sample_id=sid, split='exploit', primary_group='basic', subgroup='curve',
            complexity_tier='simple', chart_family='GT-family', layout='GT-layout',
            source={'kind': 'public_conditioned_reference_style_synthesis', 'dataset': 'mock-fixture',
                    'unexpected_GT': {'labels': ['secret']}},
            files={name: digest(folder / name) for name in ('image.png', 'oracle.json', 'consumer_view.json')}))
    (root / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (root / 'manifests').mkdir()
    (root / 'manifests/release_manifest.json').write_text(json.dumps({'sample_count': 2, 'mock': True}))
    return root


@pytest.fixture
def database(tmp_path):
    root = tmp_path / 'sqlite-source'
    (root / 'images').mkdir(parents=True)
    image = root / 'images/sample.png'
    Image.new('RGB', (10, 10), 'white').save(image)
    path = root / 'figure2data.sqlite3'
    connection = sqlite3.connect(path)
    connection.execute('CREATE TABLE samples(sample_id TEXT,image_path TEXT,image_sha256 TEXT,split TEXT,'
        'source_kind TEXT,recipe_id TEXT,license TEXT,human_status TEXT,parameter_group TEXT,template_group TEXT,style_group TEXT)')
    connection.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?)',
        ('sample', 'images/sample.png', digest(image), 'test', 'synthetic', 'fixture', 'CC0', 'pending', 'p', 't', 's'))
    connection.execute('CREATE TABLE documents(sample_id TEXT,kind TEXT,encoding TEXT,payload BLOB,uncompressed_bytes INT,sha256 TEXT)')
    for kind in ('truth', 'eval'):
        raw = json.dumps({kind: {'mock_GT_value': 42}}).encode()
        connection.execute('INSERT INTO documents VALUES(?,?,?,?,?,?)',
            ('sample', kind, 'zlib-json', zlib.compress(raw), len(raw), hashlib.sha256(raw).hexdigest()))
    connection.commit()
    connection.close()
    return path


def test_native_inputs_whitelist_gt_boundary_subset_scope_and_hash(native, monkeypatch):
    roles = {'benchmark': str(native)}
    # Broken GT must not be touched by image-only inference input selection.
    (native / 'samples/sample-a/oracle.json').write_text('unreadable GT')
    before = {str(path): digest(path) for path in native.rglob('*') if path.is_file()}
    selected = datasets.load_inputs(native, ['sample-a'], roles=roles)
    assert selected['role'] == 'benchmark' and selected['total_samples'] == 2
    assert selected['selected_count'] == 1 and selected['metrics_scope'] == 'selected_benchmark_subset_only'
    assert selected['subset_summary_eligible'] and not selected['aggregate_eligible']
    item = selected['inputs'][0]
    assert set(item) == {'sample_id', 'image_path', 'image_sha256', 'role', 'split', 'group', 'source'}
    assert item['source']['rendered_synthetic']
    assert 'GT-' not in json.dumps(item) and 'unexpected_GT' not in item['source']
    assert set(item['group']) == {'primary_group', 'subgroup', 'complexity_tier'}
    assert before == {str(path): digest(path) for path in native.rglob('*') if path.is_file()}
    all_inputs = datasets.load_inputs(native, roles=roles)
    assert all_inputs['aggregate_eligible'] and all_inputs['full_dataset_selected']
    with pytest.raises(ValueError, match='hash_mismatch'):
        datasets.read_evaluation_targets(native, 'sample-a')


def test_native_targets_are_separate_and_retain_coordinate_scope_notes(native):
    target = datasets.read_evaluation_targets(native, 'sample-b')
    assert target['usage'] == 'post_inference_evaluation_only'
    assert set(target['documents']) == {'oracle', 'consumer_view'}
    assert target['documents']['oracle']['truth'] == [1, 2]
    assert any('bottom-left' in note for note in target['adaptation_notes'])
    assert any('amodal' in note for note in target['adaptation_notes'])


def test_sqlite_inputs_and_targets_are_read_only_and_showcase_is_never_aggregate(database, monkeypatch):
    roles = {'showcase': str(database)}
    before = digest(database)
    listing = datasets.load_inputs(database, roles=roles)
    assert listing['role'] == 'showcase' and listing['full_dataset_selected']
    assert not listing['aggregate_eligible'] and not listing['subset_summary_eligible']
    assert listing['redraw'] and 'per_sample_only' in listing['metrics_scope']
    assert 'documents' not in listing and 'truth' not in json.dumps(listing['inputs'])
    targets = datasets.read_evaluation_targets(database, 'sample')
    assert targets['documents']['truth']['truth']['mock_GT_value'] == 42
    connection = datasets._database(database.resolve())
    try:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute('DELETE FROM samples')
    finally:
        connection.close()
    assert digest(database) == before
    assert not list(database.parent.glob('*.sqlite3-*'))


def test_unknown_databases_are_historical_and_not_promoted_to_benchmark(database):
    result = datasets.load_inputs(database, roles={})
    assert result['role'] == 'historical' and not result['aggregate_eligible']


def test_selection_rejects_missing_duplicate_and_traversal_ids(native):
    roles = {'benchmark': str(native)}
    for ids, error in [(['absent'], 'unknown'), (['sample-a', 'sample-a'], 'duplicate'),
                       (['../escape'], 'invalid')]:
        with pytest.raises(ValueError, match=error):
            datasets.load_inputs(native, ids, roles=roles)


def test_image_hash_mismatch_is_not_silently_accepted(native):
    (native / 'samples/sample-a/image.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='dataset_asset_hash_mismatch'):
        datasets.load_inputs(native, ['sample-a'], roles={'benchmark': str(native)})


def test_sqlite_image_path_cannot_escape_root(database):
    connection = sqlite3.connect(database)
    connection.execute("UPDATE samples SET image_path='../outside.png'")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match='outside_root'):
        datasets.load_inputs(database, roles={'showcase': str(database)})


def test_native_digest_matches_source_algorithm(native):
    expected = hashlib.sha256()
    for name in ('manifest.jsonl', 'manifests/release_manifest.json'):
        expected.update(name.encode())
        expected.update((native / name).read_bytes())
    assert datasets.database_digest(native) == expected.hexdigest()
