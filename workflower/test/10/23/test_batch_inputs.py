import json
from pathlib import Path

import pytest

from scr.route.batch import resolve_selection, summarize


def test_catalog_revalidation_rejects_changed_hash(monkeypatch,tmp_path):
    from scr.route import batch
    envelope=dict(dataset_path='/catalog',role='benchmark',database_sha256='old',
        inputs=[dict(sample_id='s1',image_sha256='image')])
    manifest=tmp_path/'selection.json'
    manifest.write_text(json.dumps(dict(datasets=[envelope])))
    monkeypatch.setattr(batch,'load_inputs',lambda *a,**k:dict(envelope,database_sha256='changed'))
    with pytest.raises(ValueError,match='provenance_mismatch'):resolve_selection(manifest)


def test_catalog_paths_replace_untrusted_manifest_paths(monkeypatch,tmp_path):
    from scr.route import batch
    envelope=dict(dataset_path='/catalog',role='benchmark',database_sha256='same',
        inputs=[dict(sample_id='s1',image_sha256='image',image_path='/wrong/GT.png')])
    manifest=tmp_path/'selection.json';manifest.write_text(json.dumps(dict(datasets=[envelope])))
    actual=dict(envelope,inputs=[dict(sample_id='s1',image_sha256='image',image_path='/catalog/image.png')])
    monkeypatch.setattr(batch,'load_inputs',lambda *a,**k:actual)
    assert resolve_selection(manifest)['datasets'][0]['inputs'][0]['image_path']=='/catalog/image.png'
    with pytest.raises(ValueError,match='unknown_requested'):resolve_selection(manifest,['missing'])
    with pytest.raises(ValueError,match='duplicate_requested'):resolve_selection(manifest,['s1','s1'])


def test_execution_summary_keeps_failures_and_separates_roles():
    def r(role,status,released):
        return dict(role=role,status=status,released_count=released,candidate_count=1,source_unchanged=True)
    result=summarize([r('benchmark','failed',0),r('benchmark','held',0),r('showcase','complete',1)])
    assert result['roles']['benchmark']['selected_count']==2
    assert result['roles']['benchmark']['released_sample_count']==0
    assert result['roles']['showcase']['released_sample_count']==1
    assert result['quality_metric'] is False
