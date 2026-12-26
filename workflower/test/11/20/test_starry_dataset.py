"""Starry inference is once per publication figure; scoring can span several targets."""
import hashlib
import json
from pathlib import Path
import pytest

from scr.route.datasets import load_inputs, read_evaluation_targets


@pytest.fixture
def catalog(tmp_path):
    files = {}
    def add(name, data):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        path.write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()
        return files[name]

    digest = add('images/figure.png', b'publication-pixels')
    targets = ['paper_a', 'paper_b']
    for tid in targets:
        add(f'GT/{tid}.json', dict(target_id=tid, preferred_image='images/figure.png', series=[tid]))
        add(f'metadata/reviews/{tid}.json', dict(target_id=tid))
    add('metadata/manifests/image_inventory.json', [
        dict(asset_id=digest, sha256=digest, path='images/figure.png', targets=targets)])
    add('metadata/manifests/file_manifest.json',
        dict(files=[dict(path=name, sha256=h) for name,h in files.items()]))
    return tmp_path, digest, dict(partial_reference=tmp_path)


def test_image_input_excludes_all_references_and_multiple_targets(catalog,monkeypatch):
    root,sid,roles = catalog
    reader = Path.open
    def guard(path, *args, **kwargs):
        assert path.parent.name not in ('GT', 'reviews')
        return reader(path, *args, **kwargs)
    monkeypatch.setattr(Path,'open',guard)
    listing = load_inputs(root,roles=roles)
    assert listing['role']=='partial_reference' and not listing['aggregate_eligible']
    assert listing['selected_count']==listing['total_samples']==1
    assert listing['inputs']==[dict(sample_id=sid,image_path=str(root/'images/figure.png'),image_sha256=sid,
                                   role='partial_reference',split='real_figures',group={},source={})]


def test_reference_keeps_both_targets_and_hashes_and_detects_drift(catalog):
    root,sid,roles = catalog
    target = read_evaluation_targets(root,sid,roles=roles)
    assert [t['target_id'] for t in target['documents']['starry_targets']] == ['paper_a','paper_b']
    assert set(target['documents']['starry_reviews'])=={'paper_a','paper_b'}
    assert len(target['document_sha256'])==4 and target['mask_asset'] is None
    (root/'GT/paper_b.json').write_text('{}')
    with pytest.raises(ValueError,match='dataset_asset_hash_mismatch'):
        read_evaluation_targets(root,sid,roles=roles)


def test_source_image_tamper_is_rejected(catalog):
    root,_,roles = catalog
    (root/'images/figure.png').write_bytes(b'other-pixels')
    with pytest.raises(ValueError,match='dataset_asset_hash_mismatch'):
        load_inputs(root,roles=roles)
