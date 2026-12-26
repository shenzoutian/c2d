"""CPU regressions only; no model calls, GPU, or GT-derived corrections."""
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from scr.metric.end_to_end import _predicted_panels
from scr.route.reporting import _reconstruct








def test_branch_ids_do_not_collide_across_measurement_branches():
    """Two branches may reuse one series_id; identities stay separate."""
    def branch(kind):
        semantic={'legend':{'series':[{'series_id':'s1'}]}} if kind=='mask' else {'series':[{'series_id':'s1'}]}
        return dict(branch=kind,semantic=semantic)
    v=dict(view_id='v',view={},branches=[branch('mask'),branch('alt')],measurement=dict(components=[
        dict(branch='mask',series_id='s1',group_id='g1',rows=[{'released':True}]),
        dict(branch='alt',series_id='s1',group_id='g1',rows=[{'released':True}]),
        dict(branch='alt',series_id='s2',group_id='g2',rows=[{'released':'false'}])]))
    panel=_predicted_panels({'views':[v]})[0]
    assert panel['semantic_series_count']==panel['released_series_count']==2
    assert panel['predicted_visual_group_count']==3


def test_horizontal_and_vertical_bars_keep_their_measured_orientation(tmp_path,monkeypatch):
    from matplotlib.axes import Axes
    calls=[];original=Axes.barh
    def capture(self,*args,**kwargs):
        calls.append('horizontal');return original(self,*args,**kwargs)
    monkeypatch.setattr(Axes,'barh',capture)
    def component(orientation):
        return dict(kind='bar',series_id='same-id',orientation=orientation,rows=[
            dict(category_index=0,start=0.,end=2.,category='A',released=True)])
    result={'views':[dict(view_id='v',measurement=dict(components=[component('horizontal')]))]}
    _,audit=_reconstruct(result,tmp_path/'bars.png')
    assert calls==['horizontal'] and audit['plotted_rows']==1


def test_unresolved_identity_retains_exact_reason_without_inventing_rows():
    from scr.cv_measure import measure
    evidence=dict(version='f2d-mask-measurement.v2',_coordinate_mask=np.zeros((16,16),np.uint8),
        coordinate_mask_key='axis',axes=[],instances=[dict(instance_id='g.bar',group_id='g',entry_id='e',kind='bar',children=[])])
    semantic=dict(schema_version='f2d.vlm.v7',images_id='fixture.png',image_son_id=None,
        chart_type=dict(types=['bar'],other_types=[],complete=True),
        legend=dict(entries=[dict(entry_id='e',text='Series',label_role='series',
            binding=dict(status='resolved',series_ids=['e']))],
            series=[dict(series_id='e',predicted_entry_id='e',components=[])],complete=True),
        coordinate=dict(axes=[],systems=[],bindings=[],complete=False))
    relation=dict(target_id='g',group_id='g',child_id=None,kind='bar',status='unassigned',entry_id=None,series_id=None,component_id=None,subseries_id=None,coordinate_id=None,
                  evidence={'reason':'predicted_parent_has_no_children'})
    result=measure(evidence,semantic,[relation])
    relation['evidence']['reason']='changed_outside'
    assert result['components'][0]['association_evidence'][0]['evidence']['reason']=='predicted_parent_has_no_children'
    assert result['candidate_count']==result['released_count']==0
