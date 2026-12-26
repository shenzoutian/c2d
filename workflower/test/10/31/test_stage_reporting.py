"""CPU-only prediction evidence reports; no inference or GT fixtures."""
import json
from pathlib import Path

from PIL import Image
import pytest

from scr.route.reporting import _reconstruct, _rows, _symbol_observation_audit, write_report
from scr.route.contracts.semantic import TRACE_PREFIX


def test_candidate_plot_keeps_finite_held_rows_without_connecting_curve_gaps(tmp_path,monkeypatch):
    from matplotlib.axes import Axes
    scatter=Axes.scatter;seen=[]
    def capture(self,x,y,*args,**kwargs):
        seen.append((list(x),list(y)));return scatter(self,x,y,*args,**kwargs)
    monkeypatch.setattr(Axes,'scatter',capture)
    monkeypatch.setattr(Axes,'plot',lambda *a,**k:pytest.fail('Curve points must not bridge discontinuities'))
    rows=[dict(x=1.,y=2.,released=True,segment_index=0),
          dict(x=3.,y=None,released=False,segment_index=1),
          dict(x=5.,y=6.,released=False,segment_index=2)]
    result={'views':[{'view_id':'v','measurement':{'components':[{'kind':'curve','rows':rows}]}}]}
    _,candidate=_reconstruct(result,tmp_path/'candidate.png',candidates=True)
    _,released=_reconstruct(result,tmp_path/'released.png')
    assert seen==[([1.,5.],[2.,6.]),([1.],[2.])]
    assert candidate['candidate_rows_used']==3 and candidate['plotted_rows']==2
    assert released['released_rows_used']==released['plotted_rows']==1


def test_candidate_bars_use_measured_intervals_and_never_invent_zero_or_category(tmp_path,monkeypatch):
    from matplotlib.axes import Axes
    bar=Axes.bar;seen=[]
    def capture(self,x,height,*args,**kwargs):
        seen.append((list(x),list(height),kwargs['bottom']));return bar(self,x,height,*args,**kwargs)
    monkeypatch.setattr(Axes,'bar',capture)
    rows=[dict(category_index=2,start=4.,end=9.,value=None,released=False),
          dict(category_index=None,start=1.,end=2.,value=2.,released=False),
          dict(category_index=4,value=8.,released=False)]
    result={'views':[{'view_id':'v','measurement':{'components':[{'kind':'bar','rows':rows}]}}]}
    _,audit=_reconstruct(result,tmp_path/'candidate.png',candidates=True)
    assert seen==[([2.],[5.],[4.])]
    assert audit['plotted_rows']==1


def test_report_exposes_raw_rejections_slots_and_empty_blocked_reconstructions(tmp_path):
    trace=tmp_path/'trace';trace.mkdir();image=tmp_path/'image.png';Image.new('RGB',(20,20),'white').save(image)
    raw='<script>not executable</script> original model text'
    (trace/'provider_traces.json').write_text(json.dumps([dict(task='f2d_v4_legend',raw_text=raw,status='rejected',error='series collapse')]))
    result=dict(status='failed',reason='series collapse',views=[dict(view_id='v',view={'image_path':str(image)},
        status='failed',measurement={'components':[],'calibrations':{'x':dict(status='held',reason='tick_count_mismatch',
        raw={'tick_labels':['0','2']},slot_evidence={'positions':[1,3,5],'all_tick_positions':[1,2,3,4,5]})}})])
    (trace/'result.json').write_text(json.dumps(result))
    record=dict(sample_id='sample',role='benchmark',image_path=str(image),trace_dir=str(trace),prediction_path=str(trace/'result.json'))
    report=write_report(tmp_path,[record],{'gt':{'never_use':999}})
    text=report.read_text();audit=json.loads((tmp_path/'report-summary.json').read_text())['samples'][0]
    assert '<script>not executable</script>' not in text and '&lt;script&gt;' in text
    assert 'series collapse' in text and 'tick_count_mismatch' in text and 'all_tick_positions' in text
    assert 'never_use' not in text
    assert audit['candidate_reconstruction']['status']==audit['reconstruction']['status']=='empty'
    assert audit['axis_calibrations'][0]['all_tick_positions']==[1,2,3,4,5]
    assert audit['candidate_reconstruction']['reason']=='series collapse; tick_count_mismatch'


def test_row_identity_and_missing_reason_override_aggregate_without_guessing():
    row=dict(target_id='target',child_id='child',series_id='row-series',component_id='row-component',
             subseries_id='row-sub',coordinate_id=None,reason='missing_y',x=1,y=None)
    component=dict(kind='scatter',series_id='parent',component_id='parent',subseries_id='parent',
                   coordinate_id='parent',group_id='physical',rows=[row])
    rows=_rows({'sample_id':'sample','role':'benchmark'},{'views':[{'view_id':'v','measurement':{'components':[component]}}]})
    assert all(rows[0][k]==v for k,v in row.items() if k!='reason')
    assert rows[0]['group_id']=='physical' and rows[0]['reason']=='missing_y'


def test_grouped_bar_width_ignores_scatter_and_merges_same_semantic_children(tmp_path,monkeypatch):
    from matplotlib.axes import Axes
    bar=Axes.bar;seen=[]
    def capture(self,x,height,*args,**kwargs):
        seen.append((list(x),kwargs['width'],kwargs['bottom']));return bar(self,x,height,*args,**kwargs)
    monkeypatch.setattr(Axes,'bar',capture)
    def component(sid,rows):return dict(kind='bar',series_id=sid,component_id=sid,subseries_id=sid,rows=rows)
    def row(category):return dict(category_index=category,category='AB'[category],start=3,end=8,released=True,orientation='vertical')
    components=[dict(kind='scatter',series_id='s',rows=[dict(x=1,y=1,released=True)]),
                component('a',[row(0)]),component('a',[row(1)]),component('b',[row(0),row(1)])]
    _reconstruct({'views':[dict(view_id='v',measurement={'components':components})]},tmp_path/'bar.png')
    assert seen==[([-.175,.825],.35,[3,3]),([.175,1.175],.35,[3,3])]


def test_reconstruction_applies_explicit_log_scale_without_inventing_inversion(tmp_path,monkeypatch):
    from matplotlib.figure import Figure
    saved=Figure.savefig;axes=[]
    def capture(self,*args,**kwargs):
        axes.extend([(a.get_title(),a.get_xscale(),a.xaxis_inverted(),a.yaxis_inverted()) for a in self.axes])
        return saved(self,*args,**kwargs)
    monkeypatch.setattr(Figure,'savefig',capture)
    component=dict(kind='scatter',coordinate_id='parent',calibrations={
        'x':dict(status='valid',kind='log',slope=1,raw={'dimension':'x','title':'X'}),
        'y':dict(status='valid',kind='linear',slope=-1,raw={'dimension':'y','title':'Y'})},
        rows=[dict(x=1,y=2,released=True,coordinate_id='parent'),dict(x=2,y=3,released=True,coordinate_id='row-b')])
    _reconstruct({'views':[dict(view_id='v',measurement={'components':[component]})]},tmp_path/'axes.png')
    # A valid calibration already follows the contract's reading convention, so
    # the reconstruction never inverts an axis to explain the fit away.
    assert axes==[('v / cartesian / parent','log',False,False),('v / cartesian / row-b','linear',False,False)]


def test_horizontal_bar_category_zero_stays_at_top(tmp_path,monkeypatch):
    from matplotlib.figure import Figure
    saved=Figure.savefig;inverted=[]
    def capture(self,*args,**kwargs):
        inverted.extend(a.yaxis_inverted() for a in self.axes);return saved(self,*args,**kwargs)
    monkeypatch.setattr(Figure,'savefig',capture)
    rows=[dict(category_index=i,category=str(i),start=1,end=3,orientation='horizontal',released=True) for i in range(2)]
    _reconstruct({'views':[{'measurement':{'components':[dict(kind='bar',rows=rows)]}}]},tmp_path/'horizontal.png')
    assert inverted==[True]


def test_candidate_bar_panels_keep_grid_size_with_empty_views_and_unplottable_rows(tmp_path,monkeypatch):
    from matplotlib.figure import Figure
    saved=Figure.savefig;panels=[]
    def capture(self,*args,**kwargs):
        panels.extend((axis.get_title(),len(axis.patches)) for axis in self.axes)
        return saved(self,*args,**kwargs)
    monkeypatch.setattr(Figure,'savefig',capture)
    def view(name,rows):
        return dict(view_id=name,measurement={'components':[dict(kind='bar',rows=rows)]})
    result={'views':[
        view('unplottable',[dict(category_index=None,start=None,end=None,released=False)]),
        view('empty',[]),
        view('first',[dict(category_index=0,start=2,end=4,released=False)]),
        view('second',[dict(category_index=1,start=3,end=5,released=False)]),
    ]}
    _,audit=_reconstruct(result,tmp_path/'panels.png',candidates=True)
    assert panels==[('unplottable / cartesian',0),('first / cartesian',1),('second / cartesian',1)]
    assert audit['candidate_rows_used']==3 and audit['plotted_rows']==2
    assert audit['status']=='rendered'


def test_report_rejects_a_trace_directory_outside_its_own_run_dir(tmp_path):
    """One report owns its run dir; no second read-only report mode exists."""
    source=tmp_path/'source';source.mkdir();image=source/'image.png';Image.new('RGB',(20,20),'white').save(image)
    (source/'result.json').write_text(json.dumps(dict(status='failed',reason='no_panel',views=[])))
    (source/'provider_traces.json').write_text('[]')
    before={str(p):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    record=dict(sample_id='dev',role='benchmark',image_path=str(image),trace_dir=str(source),prediction_path=str(source/'result.json'))
    with pytest.raises(ValueError,match='inside run_dir'):
        write_report(tmp_path/'separate-report',[record],{})
    assert before=={str(p):p.read_bytes() for p in source.rglob('*') if p.is_file()}


def test_observation_links_raw_http_cache_origin_and_exposes_changed_frozen_text():
    focus={'source_images':[{'file_sha256':'source-rgb'},{'file_sha256':'source-symbol'}],
           'images':[{'path':'/new/context-rgb.png','file_sha256':'rgb'},{'path':'/new/context-mask.png','file_sha256':'mask'}]}
    receipt=dict(observation={'status':'readable','observed_text':'Specimen 1','reason':''},
        source_file_sha256s=['source-rgb','source-symbol'],context_file_sha256s=['rgb','mask'],request_sha256='request',cache_hit=False)
    item=dict(symbol_focus=focus,symbol_observation=receipt,binding={'status':'resolved','observed_text':'Specimen 1'})
    trace=dict(task=TRACE_PREFIX+'_symbol_observation',request_sha256='request',image_paths=['/new/context-rgb.png','/new/context-mask.png'],
        image_sha256s=['rgb','mask'],http_status=200,status='accepted',raw_text='{"observed_text":"Specimen 1"}')
    audit=_symbol_observation_audit(item,[trace])
    assert audit['origin_transport']=='http_response_verified' and audit['binding_text_matches_frozen']
    assert audit['origin_requests'][0]['raw_text']==trace['raw_text']
    trace['image_paths']=['/old/context-rgb.png','/old/context-mask.png']
    assert _symbol_observation_audit(item,[trace])['origin_transport']=='unconfirmed_in_this_sample'
    receipt['cache_hit']=True
    audit=_symbol_observation_audit(item,[trace]);assert audit['origin_transport']=='http_response_verified'
    item['binding']['observed_text']='Specimen 2'
    assert _symbol_observation_audit(item,[trace])['binding_text_matches_frozen'] is False
    receipt['source_file_sha256s'][0]='different-source'
    audit=_symbol_observation_audit(item,[trace])
    assert audit['origin_transport']=='unconfirmed_in_this_sample' and audit['source_hashes_match'] is False


def test_cached_symbol_hint_proves_origin_bytes_but_never_other_target_binding():
    focus={'source_images':[{'file_sha256':'source-rgb'},{'file_sha256':'source-symbol'}],
           'images':[{'path':'/new/context-rgb.png','file_sha256':'rgb'},{'path':'/new/context-mask.png','file_sha256':'mask'}]}
    item=dict(symbol_focus=focus,symbol_highlight={'images':[{'path':'/new/context-hint.png','file_sha256':'hint'}]},
        binding={'status':'resolved','observed_text':'Label'},
        symbol_observation=dict(cache_hit=True,observation={'status':'readable','observed_text':'Label'},
            source_file_sha256s=['source-rgb','source-symbol'],context_file_sha256s=['rgb','mask'],
            highlight_file_sha256s=['hint'],request_sha256='observation-request'))
    observation=dict(task=TRACE_PREFIX+'_symbol_observation',request_sha256='observation-request',
        image_paths=['/prior/raw.png','/prior/mask.png','/prior/hint.png'],image_sha256s=['rgb','mask','hint'],
        image_roles=['symbol_context_rgb','symbol_context_mask','symbol_context_highlight'],
        http_status=200,status='accepted',raw_text='{"observed_text":"Label"}')
    audit=_symbol_observation_audit(item,[observation])
    assert audit['origin_transport']=='http_response_verified' and audit['cache_hit']
    observation['image_roles'][-1]='target_legend_highlight'
    assert _symbol_observation_audit(item,[observation])['origin_transport']=='unconfirmed_in_this_sample'
    observation['image_roles'][-1]='symbol_context_highlight'
    item['symbol_observation']['highlight_file_sha256s']=['wrong']
    assert _symbol_observation_audit(item,[observation])['highlight_hashes_match'] is False
