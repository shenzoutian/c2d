import csv
import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from PIL import Image

from scr.route.reporting import write_report
from scr.route.starry_report import _point_rows


def series():
    return dict(target_id='T1', series_id='S1', label='iron', prop_x='T', prop_y='M',
                source_unit_x='K', source_unit_y='A/m', unit_x='K', unit_y='kA/m',
                source_x=[100,200], source_y=[3000,6000], reference_x=[100,200],reference_y=[3,6],
                reference_points=2, scorable_series=1, parent_id='iron-parent', view_id='p000', reason=None,
                point_matches=[dict(reference_index=1,row_index=0,component_id='native-child',child_id='native-child',
                    view_id='p000',parent_id='iron-parent', ref_x=200,ref_y=6,pred_x=199,pred_y=6.1,
                    raw_x=199,raw_y=6100,error=.033333333333)])


def test_starry_report_exports_local_source_units_and_native_row_identity(tmp_path):
    sid='source'
    image=tmp_path/'input.png'
    Image.new('RGB',(64,64),'white').save(image)
    prediction=tmp_path/'prediction.json'
    component=dict(kind='curve', group_id='iron-parent', component_id='native-child', child_id='native-child',
                   child_ids=['native-child'], rows=[dict(x=199,y=6.1,measurement_valid=True,released=True),
                                                     dict(x=900,y=3,measurement_valid=True,released=True)])
    prediction.write_text(json.dumps(dict(status='partial',views=[dict(view_id='p000',branches=[],
                                measurement=dict(components=[component]))])))
    record=dict(sample_id=sid,role='partial_reference',dataset_path=tmp_path/'database',
                trace_dir=tmp_path/'trace',prediction_path=prediction,image_path=image,candidate_count=2)
    counts=dict(images=1,targets=1,parents=1,numeric_parents=1,numeric_rows=2,reference_series=1,
                reference_points=2,axis_eligible_series=1,identity_paired_series=1,scorable_series=1,assessed_rows=2)
    for n in (2,5,10):
        for field in ('covered_at_', 'supported_rows_at_', 'envelope_covered_at_'):
            counts[field+str(n)] = int(n>=5)
    sample=dict(counts=counts,series=[series()],parents=[dict(view_id='p000',parent_id='iron-parent',kind='curve',
                 numeric_rows=2,legend_text='iron')],targets=[dict(target_id='T1',doi='example',figure_name='1')])
    ev=dict(samples=[dict(sample_id=sid,evaluation=sample)],starry_subset=dict(summary=counts,by_property_y={'M':counts}))
    (tmp_path/'evaluation').mkdir()
    (tmp_path/'evaluation/evaluation.json').write_text(json.dumps(ev))
    path=write_report(tmp_path,[record],ev)
    assert path.is_file()
    def exported(name):
        with (tmp_path/'reconstruction'/(name+'.csv')).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))
    points=exported('reference_points')
    assert [p['verdict'] for p in points] == ['not_matched_at_5pct','matched_5pct']
    assert points[1]['source_y']=='6000' and points[1]['ref_y']=='6' and points[1]['raw_y']=='6100'
    assert exported('matched_points_5pct')==[points[1]]
    assert [p['matched_series_id'] for p in exported('candidates')]==['S1','']
    page=BeautifulSoup(path.read_text(),'html.parser')
    for tag in page.select('[href],[src]'):
        url=tag.get('href') or tag['src']
        if url.startswith('#'):
            assert page.find(id=url[1:])
        else:
            assert (tmp_path/url).is_file()


def test_starry_report_rejects_duplicate_reference_indices():
    item=series()
    item['point_matches']*=2
    with pytest.raises(ValueError,match='duplicate_or_unknown_reference_point'):
        list(_point_rows('sample',item))
