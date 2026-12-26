"""Series color is shared by independent child traces, never inferred from order."""
from copy import deepcopy

import pytest

from scr.route.reporting import _reconstruct, _series_plot_color


def result(kind, hint):
    components=[];semantic=[]
    for number in range(2):
        child='child-'+str(number)
        row=dict(released=True,measurement_valid=True,kind=kind,series_id='series-a',component_id=child,
            subseries_id=child,child_id=child,x=number,y=number+1,category='Category '+str(number),
            category_index=number,start=0.,end=number+1.)
        components.append(dict(kind=kind,series_id='series-a',component_id=child,subseries_id=child,
            coordinate_id='xy',orientation='horizontal',rows=[row]))
        semantic.append(dict(component_id=child,color={'description':None,'rgb_hint':hint}))
    return dict(views=[dict(view_id='view',semantic={'legend':{'series':[
        dict(series_id='series-a',components=semantic)]}},measurement={'components':components})])


@pytest.mark.parametrize('kind', ['scatter','curve','bar'])
def test_semantic_color_shared_without_merging_child_traces(tmp_path, monkeypatch, kind):
    from matplotlib.axes import Axes
    method='barh' if kind=='bar' else 'scatter';original=getattr(Axes,method);calls=[]
    def spy(self,*args,**kwargs):
        calls.append(kwargs.copy());return original(self,*args,**kwargs)
    monkeypatch.setattr(Axes,method,spy)
    value=result(kind,'#0011ff');before=deepcopy(value)
    _,receipt=_reconstruct(value,tmp_path/(kind+'.png'))
    assert len(calls)==2 and {c['color'] for c in calls}=={'#0011FF'}
    assert len({c['label'] for c in calls})==2  # independent child traces remain visible
    assert receipt['plotted_rows']==2 and value==before
    assert receipt['series_colors']==[dict(view_id='view',series_id='series-a',color='#0011FF',
        source='semantic_series_symbol_rgb_hint')]


def test_missing_color_fallback_is_series_stable_under_child_reordering():
    value=result('scatter',None);view=value['views'][0]
    first=_series_plot_color(view,'series-a')
    view['semantic']['legend']['series'][0]['components'].reverse()
    view['semantic']['legend']['series'][0]['components'].append(dict(component_id='another',color={'rgb_hint':None}))
    assert _series_plot_color(view,'series-a')==first
    assert first['source']=='stable_display_palette_not_semantic_color'
    assert first['reason']=='no_semantic_color_hint'


def test_conflicting_hints_are_not_arbitrarily_chosen_from_first_child():
    view=result('scatter','#0000FF')['views'][0]
    view['semantic']['legend']['series'][0]['components'][1]['color']['rgb_hint']='#FF0000'
    first=_series_plot_color(view,'series-a')
    view['semantic']['legend']['series'][0]['components'].reverse()
    assert _series_plot_color(view,'series-a')==first
    assert first['reason']=='conflicting_semantic_color_hints'
