"""Public selection and post-inference evaluation of a mock sealed release."""
import json

import numpy as np
from PIL import Image
import pytest

from scr.metric import end_to_end
from scr.route import datasets
from scr.route.io import save_json, sha256


def json_lines(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def test_sealed_catalog_reads_public_pixels_then_verifies_scoring_index_once(tmp_path,monkeypatch):
    root=tmp_path/'database-test'
    image_dir=root/'inputs/images'
    image_dir.mkdir(parents=True)
    public=[]
    records=[]
    for sid in ('s1','s2'):
        image=image_dir/(sid+'.png')
        Image.new('RGB',(16,16),'white').save(image)
        public.append(dict(sample_id=sid,image=f'images/{image.name}',sha256=sha256(image),height=16,width=16))
        prediction=tmp_path/(sid+'.json')
        save_json(prediction,dict(status='held',source_sha256=sha256(image),views=[]))
        records.append(dict(sample_id=sid,role='benchmark',dataset_path=str(root),prediction_path=str(prediction),
                            image_path=str(image),trace_dir=str(tmp_path/sid)))
    manifest=root/'inputs/manifest.jsonl'
    json_lines(manifest,public)
    roles={'benchmark':str(root)}
    catalog=datasets.load_inputs(root,roles=roles)
    assert catalog['metrics_scope']=='full_benchmark' and catalog['database_sha256']==sha256(manifest)
    assert all(not row['source'] and not row['group'] for row in catalog['inputs'])
    files=[manifest]
    labels=[]
    for item in public:
        sid=item['sample_id']
        folder=root/'sealed/samples'/sid
        save_json(folder/'oracle.json',dict(panels=[dict(region_id='gt',tight_bbox_norm=[.1,.1,.9,.9],series=[])]))
        save_json(folder/'consumer_view.json',dict(regions=[dict(region_id='gt',parent_region_id=None)]))
        np.savez_compressed(folder/'masks.npz',dummy=np.zeros((16,16),dtype='uint8'))
        files.extend(folder.glob('*'))
        labels.append(dict(sample_id=sid,primary_group='test-division',subgroup='test-family'))
    scorer=root/'sealed/scoring_manifest.jsonl'
    json_lines(scorer,labels)
    files.append(scorer)
    checksums=root/'sealed/manifests/file_checksums.jsonl'
    json_lines(checksums,[dict(path=str(p.relative_to(root)),sha256=sha256(p)) for p in files])
    save_json(root/'sealed/manifests/release_manifest.json',dict(file_checksums_sha256=sha256(checksums),
        public_input_manifest_sha256=sha256(manifest),sample_count=2))
    seen=[]
    def index(path):
        seen.append(path)
        return datasets.sealed_target_index(path)
    monkeypatch.setattr(end_to_end,'sealed_target_index',index)
    with pytest.raises(ValueError,match='predictions_not_finalized'):
        end_to_end.evaluate_run([records[0],dict(records[1],prediction_path=tmp_path/'missing')],roles=roles)
    assert not seen
    result=end_to_end.evaluate_run(records,roles=roles)
    assert seen==[str(root)]
    assert result['benchmark_subset']['scope']=='full_benchmark'
    assert result['benchmark_subset']['summary']['evaluated_samples']==2
    assert all(s['evaluation_group']=={'primary_group':'test-division','subgroup':'test-family'} for s in result['samples'])
    (root/'sealed/samples/s2/oracle.json').write_text('modified')
    result=end_to_end.evaluate_run(records,roles=roles)
    assert 'hash_mismatch' in result['samples'][1]['evaluation']['error']
    checksums.write_text('modified')
    with pytest.raises(ValueError,match='hash_mismatch'):
        end_to_end.evaluate_run(records,roles=roles)
