from scr.metric.end_to_end import score_vlm_tasks,summarize_vlm_tasks

def test_reversed_labels_and_false_complete_not_accepted():
    truth=dict(layout='single',family=['curve'],axes=[dict(dimension='y',side='left',tick_labels=['3','2','1'],title='Y',scale_type='linear',increasing_towards='up')])
    responses=dict(layout=dict(layout=dict(layout_type='single')),chart_type=dict(chart_type=dict(types=['curve'],other_types=[],complete=True)),coordinate=dict(coordinate=dict(axes=[dict(dimension='y',side='left',tick_labels=['1','2','3'],tick_labels_order='top_to_bottom',sequence_complete=True)])))
    s=score_vlm_tasks(responses,truth)
    assert s['layout_correct'] and s['family_exact']
    assert s['axis_exact_count']==0 and s['axes'][0]['false_complete']
    responses['coordinate']['coordinate']['axes'][0]['tick_labels']=['3','2','1']
    assert score_vlm_tasks(responses,truth)['axis_exact_count']==1

def test_failed_calls_stay_in_denominator():
    truth=dict(layout='single',family=['curve'],axes=[dict(dimension='x',side='bottom',tick_labels=['0'],title=None,scale_type='linear',increasing_towards='right')])
    s=score_vlm_tasks({},truth)
    summary=summarize_vlm_tasks([dict(score=s,errors={'coordinate':'timeout'},split='holdout')])
    assert summary['overall']['axis_text_sequence']['total']==1
    assert summary['overall']['axis_text_sequence']['correct']==0
    assert summary['overall']['failed_requests']==1


def test_categorical_positions_are_not_assumed_zero_based(tmp_path):
    import json
    from scr.metric.end_to_end import vlm_task_truth
    (tmp_path/'tasks').mkdir()
    def put(name,d):(tmp_path/name).write_text(json.dumps(d))
    put('sample.json',dict(layout='single'))
    put('oracle.json',dict(panels=[dict(axis_limits={'x':[.5,3.5]},axis_categories={'x':['A','B','C']},
        data_to_pixel_affine=[[10,0,4],[0,10,2],[0,0,1]],series=[dict(family='bar',bar_orientation='vertical',x=[1,2,3])])]))
    put('registry.json',dict(regions=[dict(axes=[dict(axis_id='x',dimension='x',side={'value':'bottom'})])]))
    put('tasks/semantic.json',dict(axes=[dict(axis_id='x',scale='categorical',tick_candidates=[dict(raw_text=s,parsed_value=None) for s in ['A','B','C']])]))
    native=vlm_task_truth(tmp_path, source_to_view=[[1,0,0],[0,1,0],[0,0,1]])['axes'][0]
    assert native['tick_labels']==['A','B','C'] and native['pixel_positions']==[14,24,34]
    shifted=vlm_task_truth(tmp_path, source_to_view=[[.5,0,2],[0,.5,9],[0,0,1]])['axes'][0]
    assert shifted['pixel_positions']==[9,14,19]


def test_ideal_geometry_uses_existing_calibrator():
    from scr.metric.end_to_end import vlm_ideal_geometry_calibration
    axis=dict(axis_id='a',dimension='x',side='bottom',tick_labels_order='left_to_right',tick_labels=['0','1','2'],sequence_complete=True,annotations=[],scale_type='linear',increasing_towards='right')
    truth=dict(pixel_positions=[10.,20.,30.],values=[0.,1.,2.],scale_type='linear',tick_labels=['0','1','2'])
    assert vlm_ideal_geometry_calibration(axis,truth)['usable']
    axis['tick_labels']=['0','1','3']
    assert not vlm_ideal_geometry_calibration(axis,truth)['usable']
    axis['tick_labels']=['0','1']
    assert vlm_ideal_geometry_calibration(axis,truth)['reason']=='axis_slot_contract_mismatch'


def test_math_renderer_wrappers_are_not_transcription_errors():
    from scr.metric.end_to_end import _vlm_text
    assert _vlm_text(r'$\mathdefault{10^{-3}}$')==_vlm_text('10⁻³')=='10^-3'
    assert _vlm_text(r'$\mathdefault{0.0}$')=='0.0'
    assert _vlm_text('1.00')!=_vlm_text('1.0')
