"""Independent child measurement from parent legend links; synthetic CPU inputs."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import subprocess
import sys

from PIL import Image
import pytest

from scr.route.association import associate
from scr.route.legend_binding import bind_legend_entries
from scr.route.pipeline import measure_artifacts
from scr.route.contracts.semantic import validate
from scr.route.contracts.bindings import resolve_legend_binding,derive_instance_binding
from test_pipeline import make_source,FakePredictor,semantic
from test_mask_binding_contract import VLM,build_fixture_binding


def fixture(tmp_path,*,unique_component=False):
    source=make_source(tmp_path/'source.png');root=tmp_path/'masks'
    index=FakePredictor().predict(source,root,sample_id='p000')
    children=[p['children'][0] for p in index['parents']]
    for n,child in enumerate(children):child.update(geometry_quality=.7+n*.1,visible_quality=.6+n*.1)
    index['parents']=[dict(index['parents'][0],parent_id='shared-parent',children=children)]
    index['entries']=[index['entries'][0]]
    return source,root,index,None



def remove_rgb_and_forbid_open(tmp_path,index,root,monkeypatch):
    for image in tmp_path.rglob('*.png'):image.unlink()
    for entry in index['entries']:(root/entry['visual']['file']).unlink()
    def forbidden(*args,**kwargs):raise AssertionError('Mask measurement must not read RGB or PNG')
    monkeypatch.setattr(Image,'open',forbidden)


def test_same_series_multiple_children_have_unique_authoritative_components(tmp_path,monkeypatch):
    source,root,index,_=fixture(tmp_path);vlm=VLM('Shared')
    sem,bindings=build_fixture_binding(index,root,source,tmp_path/'legend_binding',vlm,semantic_seed=semantic(source.name,'p000'))
    assert len(vlm.calls)==1 and len(bindings['items'])==2
    assert all(b['binding']['status']=='resolved' for b in bindings['items'])
    assert len({b['binding']['component_id'] for b in bindings['items']})==2
    assert all(b['binding']['subseries_id']==b['child_id'] for b in bindings['items'])
    remove_rgb_and_forbid_open(tmp_path,index,root,monkeypatch)
    out=measure_artifacts(index,root,sem,bindings,tmp_path/'measurement')
    assert out['status']=='complete' and out['released_count']==2
    assert len(out['components'])==2
    assert {c['group_id'] for c in out['components']}=={'shared-parent'}
    assert len({c['series_id'] for c in out['components']})==1
    assert all(c['component_id']==c['child_ids'][0] for c in out['components'])
    assert out['model_provenance']==index['provenance']


@pytest.mark.parametrize('fault',['semantic_hash','mask_hash','origin','old_format','duplicate_target','target_child'])
def test_binding_receipt_drift_never_passes_to_numeric_measurement(tmp_path,fault):
    source,root,index,sem=fixture(tmp_path)
    sem,bindings=build_fixture_binding(index,root,source,tmp_path/'legend_binding',VLM('Shared'),semantic_seed=semantic(source.name,'p000'))
    if fault=='semantic_hash':sem['legend']['entries'][0]['text']='changed'
    elif fault=='mask_hash':bindings['items'][0]['mask_evidence'][0]['pixel_sha256']='0'*64
    elif fault=='origin':bindings['origin']['sample_id']='other'
    elif fault=='old_format':bindings['format']='f2d-mask-bindings.v1'
    elif fault=='duplicate_target':bindings['items'][1]=deepcopy(bindings['items'][0])
    else:bindings['items'][0]['child_id']='another-child'
    with pytest.raises(ValueError):measure_artifacts(index,root,sem,bindings,tmp_path/'measurement')
    assert not (tmp_path/'measurement/measurement.json').exists()


def test_legend_source_and_view_and_production_origin_cannot_change(tmp_path):
    source,root,index,_=fixture(tmp_path)
    index['provenance']['image_sha256']='0'*64
    with pytest.raises(ValueError,match='RGB differs'):build_fixture_binding(index,root,source,tmp_path/'wrong-rgb',VLM('Shared'))
    index['provenance']['image_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    index['provenance'].pop('mock')
    with pytest.raises(ValueError,match='production Mask provenance'):build_fixture_binding(index,root,source,tmp_path/'unverified',VLM('Shared'))


def test_zero_child_parent_still_reads_legend_once_and_retains_series(tmp_path):
    source,root,index,sem=fixture(tmp_path);index['parents'][0]['children']=[];vlm=VLM('Shared')
    sem,bindings=build_fixture_binding(index,root,source,tmp_path/'legend_binding',vlm,semantic_seed=semantic(source.name,'p000'))
    assert len(vlm.calls)==1 and len(bindings['items'])==1
    relation=associate(index,root,sem,bindings)[0]
    assert relation['child_id'] is None and relation['target_id']=='shared-parent'
    assert relation['status']=='unassigned' and relation['evidence']['reason']=='predicted_parent_has_no_children'
    assert relation['evidence']['legend_binding']['status']=='resolved'
    assert relation['evidence']['legend_binding']['series_id']==index['entries'][0]['entry_id']


def test_cli_validates_new_bare_bindings_and_rejects_old_entrypoints(tmp_path):
    project=Path(__file__).resolve().parents[3]
    source,root,index,_=fixture(tmp_path)
    sem,bindings=build_fixture_binding(index,root,source,tmp_path/'legend_binding',VLM())
    legend=bindings['legend_items'][0]['binding']
    path=tmp_path/'binding.json';path.write_text(json.dumps(legend))
    def run(*args):return subprocess.run([sys.executable,str(project/'run.py'),*map(str,args)],capture_output=True,text=True,cwd=tmp_path,timeout=30)
    assert run('validate','legend_binding',path).returncode==0
    value=bindings['items'][0]['binding']
    path.write_text(json.dumps(value))
    assert run('validate','instance_binding',path).returncode==0
    assert run('validate','mask_binding',path).returncode!=0
    assert run('validate','layout',path).returncode!=0
    result=run('measure','--index',path,'--mask-root',tmp_path,'--semantic',path,'--anchors',path)
    assert result.returncode!=0 and '--bindings' in result.stderr
