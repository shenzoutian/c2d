from scr.metric.parent_quality import parent_quality


def evaluate(rows, kind, gt_series):
    series=dict(gt_series,label='A',family=kind,series_id='truth')
    panel=dict(region_id='p',series=[series],axis_limits=dict(x=[0,10],y=[-5,5]),axis_categories={'x':['one','two']})
    c=dict(group_id='parent',kind=kind,child_ids=['child'],rows=[dict(dict(endpoint_status='measured_from_raster'),**r,legend_text='A',child_id='child') for r in rows])
    view=dict(view_id='v',measurement=dict(components=[c]))
    return parent_quality(dict(views=[view]),dict(panels=[panel]),[dict(target_region_id='p',predicted_view_id='v')])


def test_discrete_point_cannot_credit_two_predictions():
    out=evaluate([dict(x=1,y=1),dict(x=1,y=1)],'scatter',dict(x=[1,8],y=[1,2]))
    assert out['matched_at_5']==1 and out['precision_at_5']==.5 and out['missing_fraction']==.5


def test_posthoc_scoring_checks_physical_identity_and_value_independently_of_provisional_flags():
    rows=[dict(x=1,y=1,released=False,measurement_valid=False),
          dict(x=8,y=2,group_id='different_parent')]
    out=evaluate(rows,'scatter',dict(x=[1,8],y=[1,2]))
    assert out['parents'][0]['verified_row_refs']==[dict(child_id='child',row_index=0)]
    assert out['rows']==2 and out['matched_at_5']==1


def test_dense_curve_scores_at_observed_x_and_retains_source_row_identity():
    out=evaluate([dict(x=2,y=None),dict(x=2,y=2),dict(x=3,y=-4)],'curve',dict(x=[0,5],y=[0,5]))
    assert out['parents'][0]['verified_row_refs']==[dict(child_id='child',row_index=1)]
    assert out['precision_at_5']==.5


def test_bar_needs_correct_category_and_both_endpoints():
    out=evaluate([dict(start=1,end=3,category='two'),dict(start=0,end=2,category='two')],'bar',
                 dict(x=[1,2],y=[1,2],bar_orientation='vertical',bar_base=[1,1]))
    assert out['matched_at_5']==1 and out['gt_points']==2


def test_horizontal_signed_bars_use_y_categories_and_ordered_endpoints():
    from scr.metric.parent_quality import _score
    series=dict(series_id='s',family='bar',bar_orientation='horizontal',x=[-2,1],y=[2,4],bar_base=[4,3])
    panel=dict(series=[series],axis_limits={'x':[0,5],'y':[1,5]},axis_categories={'y':['A','B']})
    rows=[dict(start=4,end=2,category='A'),dict(start=4,end=3,category='B')]
    hits,covered=_score(panel,series,rows)
    assert hits[5].tolist()==[0] and covered=={0}


def test_unoriented_rectangles_cannot_verify_a_bar_value():
    out=evaluate([dict(start=1,end=3,category='two',endpoint_status='missing_endpoint_mask')],
                 'bar',dict(x=[1,2],y=[1,2],bar_orientation='vertical',bar_base=[1,1]))
    assert out['rows']==1 and out['matched_at_5']==0
    assert out['parents'][0]['unoriented_bar_rows']==1


def test_unreadable_singular_legend_recovers_physical_parent_and_zero_rows_keep_gt():
    panel=dict(region_id='p',axis_limits={'x':[0,10],'y':[0,10]},series=[
        dict(series_id='s',family='scatter',label='Measurements',x=[2],y=[3]),
        dict(series_id='absent',family='curve',label='Trend',x=[1,2],y=[1,2])])
    comps=[dict(group_id='native',kind='scatter',child_ids=['dot'],rows=[dict(child_id='dot',legend_text='Measureme',x=2,y=3)]),
           dict(group_id='empty',kind='curve',child_ids=[],rows=[])]
    prediction=dict(views=[dict(view_id='v',measurement=dict(components=comps))])
    out=parent_quality(prediction,dict(panels=[panel]),[dict(target_region_id='p',predicted_view_id='v')])
    assert (out['rows'],out['matched_at_5'],out['gt_points'],out['covered_gt_points'])==(1,1,3,1)
    assert out['parents'][0]['identity_evidence']['method']=='unique_remaining_family'
    assert out['parents'][0]['legend_text_matches'] is False
    assert out['parents'][1]['rows']==0 and out['parents'][1]['precision_at_5'] is None


def test_same_family_repeated_legend_uses_transformed_masks_and_rejects_ties(tmp_path):
    import json
    import numpy as np
    from ISeg.ISeg_f2d.storage import Writer
    folder=tmp_path/'views'/'v'/'mask'
    (folder/'masks').mkdir(parents=True)
    archive=Writer(folder/'masks','sample')
    # Source pixels x=3/9 land in 10px crop at x=2/8.
    shape=(8,10)
    parents=[]
    targets=[]
    components=[]
    assets={}
    for i,x in enumerate([3,9]):
        key='native'+str(i)
        source=np.zeros((12,14),np.uint8)
        source[4:6,x-1:x+1]=255
        pred=source[2:10,1:11].copy()
        parents.append(dict(parent_id=key,children=[dict(geometry_mask=archive.add(key,pred))]))
        targets.append(dict(series_id=key+'-GT',family='scatter',label='Duplicated',mask_key=key,x=[i],y=[i]))
        assets[key]=source
        # Inverted row values ensure the spatial assignment never picks the GT
        # giving the lowest numeric error.
        components.append(dict(group_id=key,kind='scatter',child_ids=[key],rows=[dict(child_id=key,x=1-i,y=1-i,legend_text='Duplicated')]))
    archive.close()
    (folder/'mask_index.json').write_text(json.dumps(dict(shape=list(shape),parents=parents,storage=archive.storage)))
    view=dict(view_id='v',view=dict(view_size_hw=list(shape),source_size_hw=[12,14],source_to_view=[[1,0,-1],[0,1,-2],[0,0,1]]),
              measurement=dict(components=components))
    oracle=dict(panels=[dict(region_id='p',axis_limits={'x':[0,1],'y':[0,1]},series=targets)])
    path=tmp_path/'GT.npz'
    def score():
        np.savez(path,**assets)
        return parent_quality(dict(views=[view]),oracle,[dict(predicted_view_id='v',target_region_id='p')],
                              mask_asset={'path':str(path)},trace_dir=tmp_path)
    first=score()
    assert [p['gt_series_id'] for p in first['parents']]==['native0-GT','native1-GT']
    assert all(p['identity_evidence']['iou']==1 for p in first['parents'])
    assert first['matched_at_5']==0
    assets['native1']=assets['native0']
    tied=score()
    assert all(p['gt_series_id'] is None for p in tied['parents'])
    assert {p['identity_evidence']['reason'] for p in tied['parents']}=={'tied_or_outcompeted_mask_assignment','no_mask_overlap'}
    assert tied['gt_points']==2 and tied['unverified_identity_rows']==2


def test_log_axis_errors_follow_display_range_in_decades():
    from scr.metric.parent_quality import _score
    panel=dict(axis_limits={'x':[1,1000],'y':[0,1]},axis_scales={'x':'log','y':'linear'})
    series=dict(family='scatter',x=[1],y=[.3])
    hits,_=_score(panel,series,[dict(x=9,y=.3)])
    assert len(hits[5])==0
