import csv
import json

import numpy as np
from PIL import Image
import pytest

from scr.route.io import save_json
from scr.route.reporting import write_report


def fixture(root):
    folder = root/'trace/views/p0/mask'
    store = folder/'masks'
    store.mkdir(parents=True)
    shape = (2, 3)
    layers = {k: np.array(v, np.uint8) for k,v in {
        'axis': [[255, 2, 0], [0, 2, 0]], 'legend': [[0, 90, 0], [0, 0, 8]],
        'first': [[0, 0, 3], [0, 100, 55]], 'second': [[0, 2, 0], [0, 80, 65]]}.items()}
    np.savez_compressed(store/'test.npz', **layers)
    index = dict(shape=shape, axis_tick=dict(mask='axis'),
                 entries=[dict(entry_id='e', symbol_mask='legend')],
                 parents=[dict(parent_id='p', entry_id='e', kind='curve',
                               children=[dict(child_id=c,geometry_mask=c) for c in ('first','second')])],
                 storage={k: dict(file='test.npz', array=k, shape=shape, offset_xy=[0,0]) for k in layers})
    save_json(folder/'mask_index.json',index)
    Image.new('RGB',(3,2),'white').save(root/'source.png')
    save_json(root/'run_manifest.json',dict(command='batch'))
    def child(cid):
        return dict(component_id=cid,child_ids=[cid],group_id='p',entry_id='e',kind='curve',
                    rows=[dict(x=i,y=i,child_id=cid,measurement_valid=True,released=True) for i in (3,6)])
    view = dict(view_id='p0', measurement=dict(components=[child('first'),child('second')]),
                view=dict(image_path=str(root/'source.png'),panel_provenance=dict(method='yolo_proposal')))
    save_json(root/'predictions/s.json',dict(status='complete',candidate_count=4,views=[view]))
    record = dict(sample_id='s',role='benchmark',prediction_path='predictions/s.json',
                  image_path='source.png', trace_dir='trace')
    quality = dict(rows=4, matched_at_2=0, matched_at_5=1, matched_at_10=3,
                   gt_points=2, covered_gt_points=1, missing_fraction=.5,
                   parents=[dict(view_id='p0', parent_id='p', gt_series_id='target',
                                 rows=4,matched_at_2=0,matched_at_5=1,matched_at_10=3,
                                 identity_evidence=dict(method='unique_remaining_family'),legend_text_matches=False,
                                 verified_row_refs=[dict(child_id='second',row_index=1)])])
    assessment = dict(samples=[dict(sample_id='s',evaluation=dict(
        layout_quality=dict(expected='subplot',observed='subplot'), numeric_quality=quality))])
    return record, assessment, layers


def test_masks_source_layout_and_final_release_are_auditable(tmp_path):
    record,assessment,layers=fixture(tmp_path)
    html=write_report(tmp_path,[record],assessment).read_text()
    assert 'benchmark-samples' in html and 'GT 发布 1 行 / 候选 4 行' in html and 'yolo_proposal' in html
    dest=tmp_path/'report_assets/masks/s/p0'
    for name,raster in [('axis-tick',layers['axis']),('legend',layers['legend']),('legend-e',layers['legend']),
                        ('parent-p',np.maximum(layers['first'],layers['second']))]:
        with Image.open(dest/(name+'.png')) as image:
            assert image.mode=='L' and np.array_equal(np.asarray(image),raster)
    stage=json.loads((tmp_path/'evaluation/stage_metrics.json').read_text())
    assert stage['instances']==dict(parents=1,parents_complete=1,input_children=2,output_children=2,
                                    children_with_rows=2,children_with_numeric_rows=2)
    def rows(name):
        with (tmp_path/'reconstruction'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    released=rows('released')
    assert len(released)==1
    assert [released[0][k] for k in ('sample_id','view_id','parent_id','child_id','row_index','gt_series_id','y')] == ['s','p0','p','second','1','target','6']
    assert [s['released'] for s in rows('candidates')]==['False','False','False','True']
    assert rows('candidates')[0]['gt_reason']=='no_curve_match_within_GT_5pct'
    assert (released[0]['gt_identity_method'],released[0]['gt_legend_text_matches'])==('unique_remaining_family','False')


def test_audit_subsection_persists_when_rebuilding_and_is_idempotent(tmp_path):
    from bs4 import BeautifulSoup
    from scr.route.benchmark_report import refresh_audit_details
    record,assessment,_=fixture(tmp_path)
    root=tmp_path
    page=write_report(root,[record],assessment)
    def contents():
        doc=BeautifulSoup(page.read_text(),'html.parser')
        assert len(doc.select('h2'))==12
        return [str(x) for x in doc.select('#sample-diagnostics > #run-audit')]
    assert not contents()
    sample=assessment['samples'][0]['evaluation']['numeric_quality']
    g=dict(sample,samples=1,precision_at_5=.25,parent_macro_precision_at_5=.25,parents_with_numeric_rows=1)
    save_json(root/'evaluation/run_audit.json',dict(status='passed',native_to_measurement=dict(
        parents=1,input_children=2,attempted_children=2,numeric_children=2),parent_child_audit='evaluation/parent_child_audit.jsonl',
        development_comparison=dict(groups=dict(development_12=g,other_488=g),per_sample=[
            dict(sample_id='s',before=g,same_mask_replay=dict(g,replay_status='frozen_mask_and_semantics'),current=g)])))
    (root/'evaluation/parent_child_audit.jsonl').touch()
    refresh_audit_details(root)
    first=contents()
    assert len(first)==1 and '<h3>' in first[0] and '1/2 (50.00%)' in first[0]
    refresh_audit_details(root)
    assert contents()==first
    write_report(root,[record],assessment)
    assert contents()==first


def test_gt_reason_identifies_missing_coordinate_endpoint_and_ambiguous_parent():
    from scr.route.benchmark_report import _gt_hold_reason
    row=dict(kind='curve',group_id='p',parent_id='p',x=1,y=None,child_id='c',endpoint_status=None,
             numeric_category_position=None,category=None)
    matched=dict(gt_series_id='s',gt_points=4)
    assert _gt_hold_reason(row,matched,True,['c'])=='missing_numeric_y'
    row.update(kind='bar',start=0,end=1,endpoint_status='missing_endpoint_mask')
    assert _gt_hold_reason(row,matched,True,['c'])=='missing_bar_endpoint_mask'
    row['endpoint_status']='measured_from_raster'
    assert _gt_hold_reason(row,matched,True,['wrong'])=='native_parent_child_identity_mismatch'
    parent=dict(identity_evidence=dict(method='unresolved',reason='tied_or_outcompeted_mask_assignment'))
    assert _gt_hold_reason(row,parent,True,['c'])=='tied_or_outcompeted_mask_assignment'
    assert _gt_hold_reason(row,matched,True,['c'])=='bar_category_or_numeric_position_unavailable'
    row['category']='A'
    assert _gt_hold_reason(row,matched,True,['c'])=='no_one_to_one_bar_match_within_GT_5pct'


def test_formal_partition_and_export_audit_use_current_dataset(tmp_path):
    from scr.route.benchmark_report import refresh_audit_details
    record,assessment,_=fixture(tmp_path)
    save_json(tmp_path/'run_manifest.json',dict(command='batch',config=dict(datasets=dict(benchmark='/data/formal'))))
    assessment['samples'][0]['evaluation_group']=dict(primary_group='formal-partition',subgroup='mixed')
    page=write_report(tmp_path,[record],assessment)
    save_json(tmp_path/'evaluation/run_audit.json',dict(status='passed',samples=1,native_to_measurement={},
        csv=dict(candidates_rows=4,released_rows=1),parent_child_audit='evaluation/parent_child_audit.jsonl'))
    (tmp_path/'evaluation/parent_child_audit.jsonl').touch()
    refresh_audit_details(tmp_path)
    text=page.read_text()
    assert 'formal-partition / mixed' in text and '唯一基准：formal' in text
    assert '逐父子身份核对记录' in text and '上次 12 张复核' not in text
    with (tmp_path/'reconstruction/candidates.csv').open(encoding='utf-8-sig',newline='') as stream:
        assert all('formal-partition' in row['group'] for row in csv.DictReader(stream))


def test_parent_macro_and_row_weighted_precision_use_distinct_units():
    from scr.route.benchmark_report import _summary_quality
    def q(rows,hits):
        return dict(rows=rows,matched_at_2=0,matched_at_5=hits,matched_at_10=hits)
    parent1=dict(parent_id='p',**q(9,9))
    parent2=dict(parent_id='q',**q(1,0))
    stats=_summary_quality([dict(quality=dict(q(10,9),parents=[parent1,parent2],covered_gt_points=2,gt_points=7))])
    assert (stats['precision_at_5'],stats['parent_macro_precision_at_5'],stats['parents_with_numeric_rows'])==(.9,.5,2)


def test_export_requires_exact_verified_child_row(tmp_path):
    record,assessment,_=fixture(tmp_path)
    parent=assessment['samples'][0]['evaluation']['numeric_quality']['parents'][0]
    parent['verified_row_refs'][0]['child_id']='outside-parent'
    with pytest.raises(ValueError,match='identity mismatch'):
        write_report(tmp_path,[record],assessment)
    assert not (tmp_path/'reconstruction/released.csv').exists()


def test_partial_empty_and_unbound_children_are_in_the_correct_parent(tmp_path):
    record,assessment,_=fixture(tmp_path)
    path=tmp_path/'trace/views/p0/mask/mask_index.json'
    data=json.loads(path.read_text())
    data['parents'].append(dict(parent_id='empty',kind='curve',entry_id='e',children=[]))
    save_json(path,data)
    path=tmp_path/'predictions/s.json'
    result=json.loads(path.read_text())
    child=result['views'][0]['measurement']['components'][0]
    child.pop('component_id')  # Native child ID is preserved when semantic binding is unavailable.
    child['rows']=[]
    save_json(path,result)
    write_report(tmp_path,[record],assessment)
    counts=json.loads((tmp_path/'evaluation/stage_metrics.json').read_text())['instances']
    assert counts['parents_empty']==counts['parents_partial']==1
    assert counts['input_children']==counts['output_children']==2
    assert counts['children_with_numeric_rows']==1
    assert (tmp_path/'report_assets/masks/s/p0/parent-empty.png').is_file()


def test_default_batch_folder_uses_next_reference_sequence_and_shanghai_date(tmp_path,monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import run
    from scr.route import config
    monkeypatch.setattr(config,'PROJECT',tmp_path)
    today=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    root=tmp_path/'output'
    (root/f'{today}_7').mkdir(parents=True)
    (root/f'{today}_ignored').mkdir()
    (root/'19990101_95').mkdir()
    assert run.prepare_output(None,'batch')==root/f'{today}_8'
    assert run.prepare_output(None,'batch')==root/f'{today}_9'
