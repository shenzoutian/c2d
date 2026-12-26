"""Program-derived legend/instance receipts; synthetic CPU evidence only."""
from copy import deepcopy
import hashlib,json
import numpy as np
from PIL import Image
import pytest
from ISeg.ISeg_f2d.storage import Writer
from scr.route.legend_binding import bind_legend_entries,observe_legend_entries
from scr.route.semantic_graph import build_semantic_record
from scr.cv_measure import extract_geometry
from scr.route.association import associate


def semantic():
    component=dict(component_id='c',subseries_id='sub',type='scatter',color=dict(description=None,rgb_hint='#ff0000'),marker=dict(shape='circle',filled=True))
    axis=dict(axis_id='x',dimension='x',side='bottom',title=None,unit_raw=None,scale_type='linear',increasing_towards='right', tick_labels_order='left_to_right',tick_labels=['0','1'],sequence_complete=True,annotations=[])
    return dict(schema_version='f2d.vlm.v4',images_id='image.png',image_son_id='p',chart_type=dict(types=['scatter'],other_types=[],complete=True),
        legend=dict(entries=[dict(entry_id='e',text='A',label_role='series',binding=dict(status='resolved',series_ids=['s']))],series=[dict(series_id='s',components=[component])],complete=True),
        coordinate=dict(axes=[axis,dict(axis,axis_id='y',dimension='y',side='left',increasing_towards='up', tick_labels_order='top_to_bottom',tick_labels=['1','0'])],systems=[dict(coordinate_id='xy',x_axis_id='x',y_axis_id='y')],bindings=[dict(component_id='c',binding=dict(status='resolved',coordinate_id='xy'))],complete=True))


def fixture(root,empty=False):
    root.mkdir();shape=[40,40];w=Writer(root,'p');symbol=np.zeros(shape,np.uint8);symbol[3:6,4:12]=255
    geo=np.zeros(shape,np.uint8)
    if not empty:geo[20:22,20:22]=64
    entry=dict(entry_id='entry-0',box=[30.,30.,35.,35.],symbol_mask=w.add('symbol',symbol),visual=dict(file='unused.npz'))
    child=dict(child_id='child-0',geometry_mask=w.add('geometry',geo),visible_mask=w.add('visible',geo),presence_score=.9)
    index=dict(format='iseg-f2d-mask.v2',provenance={'mock':True},visual_interface='rgb_shape_v1',shape=shape,parent_semantics='predicted_legend_entry_and_type',
      children_status='computed',coordinate_space='view_pixels',entries=[entry],parents=[dict(parent_id='parent-0',entry_id='entry-0',kind='scatter',children=[child])],
      axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=shape,mask=w.add('axis',np.zeros(shape,np.uint8))))
    index['storage']=w.storage;w.close();return index


class VLM:
    """Observer fixture receives only legend focus/highlight, no child identities."""
    def __init__(self,text='A',status='readable',error=None):self.calls=[];self.text=text;self.status=status;self.error=error
    def observe_legend_symbol(self,*,focus,highlight):
        self.calls.append(dict(focus=deepcopy(focus),highlight=deepcopy(highlight)))
        from scr.vlm.focus import validate_symbol_focus
        sources=focus['source_images']
        assert len(validate_symbol_focus(focus,sources[0]['path'],sources[1]['path']))==2
        receipt=dict(source_file_sha256s=[i['file_sha256'] for i in sources],
            context_file_sha256s=[i['file_sha256'] for i in focus['images']],
            highlight_file_sha256s=[i['file_sha256'] for i in highlight['images']],request_sha256='fixture',cache_hit=False)
        if self.error is not None:receipt['error']=self.error
        else:receipt['observation']=dict(status=self.status,observed_text=self.text if self.status=='readable' else None,reason=None,uniqueness='unique' if self.status=='readable' else 'none',candidate_texts=[],color=dict(description=None,rgb_hint='#ff0000'))
        return receipt


def build_fixture_binding(index,root,source,output,observer,*,semantic_seed=None):
    observations=observe_legend_entries(index,root,source,output,observer)
    old=semantic_seed or semantic();coordinate={k:v for k,v in old['coordinate'].items() if k!='bindings'}
    sem=build_semantic_record(index,observations['legend_items'],old['chart_type'],coordinate,
        images_id=source.name,image_son_id=index.get('sample_id','p'),geometry=extract_geometry(index,root))
    return sem,bind_legend_entries(index,root,observations,sem,output)


def make_binding(tmp_path,*,empty=False,vlm=None):
    index=fixture(tmp_path/'masks',empty);source=tmp_path/'image.png';Image.new('RGB',(40,40),'white').save(source)
    observer=vlm or VLM();sem,binding=build_fixture_binding(index,tmp_path/'masks',source,tmp_path/'legend_binding',observer)
    return index,source,observer,binding,sem


def test_parent_binding_ignores_diagnostic_boxes_and_replays_without_any_png(tmp_path,monkeypatch):
    index,source,vlm,bindings,sem=make_binding(tmp_path)
    assert len(vlm.calls)==1 and len(bindings['legend_items'])==1
    assert set(bindings['items'][0])=={'target_id','group_id','child_id','kind','predicted_entry_id','mask_roles','mask_evidence','binding'}
    index['entries'][0]['box']=[0.,30.,4.,35.]
    for path in tmp_path.rglob('*.png'):path.unlink()
    def forbidden(*a,**kw):raise AssertionError('Measurement must not read RGB or PNG')
    monkeypatch.setattr(Image,'open',forbidden)
    import cv2
    monkeypatch.setattr(cv2,'imread',forbidden)
    result=associate(index,tmp_path/'masks',sem,bindings)[0]
    assert result['status']=='resolved' and result['target_id']=='child-0'
    assert result['subseries_id']=='child-0' and result['coordinate_id']=='xy'
    assert result['evidence']['legend_binding']['series_id']=='entry-0'
    assert result['evidence']['method']=='iseg_parent_child_semantic_derivation.v1'
    assert 'visual_consistency' not in result['evidence'] and 'target_highlight' not in result['evidence']
    assert all(e['mode']=='L' for e in result['evidence']['mask_evidence'])
    assert 'path' not in json.dumps(result['evidence']['symbol_observation'])


def test_empty_geometry_still_observes_legend_and_preserves_known_series(tmp_path):
    index,source,vlm,bindings,sem=make_binding(tmp_path,empty=True)
    assert len(vlm.calls)==1
    result=associate(index,tmp_path/'masks',sem,bindings)[0]
    assert result['status']=='unassigned' and result['evidence']['reason']=='empty_geometry_mask'
    assert result['evidence']['legend_binding']['status']=='resolved'
    assert result['evidence']['legend_binding']['series_id']=='entry-0'


def test_empty_symbol_never_calls_observer(tmp_path):
    index=fixture(tmp_path/'masks');index['entries'][0]['symbol_mask']='axis'
    source=tmp_path/'image.png';Image.new('RGB',(40,40),'white').save(source)
    vlm=VLM();sem,bindings=build_fixture_binding(index,tmp_path/'masks',source,tmp_path/'legend_binding',vlm)
    assert not vlm.calls and bindings['legend_items'][0]['symbol_observation']=={'error':'empty_symbol_mask'}
    assert associate(index,tmp_path/'masks',sem,bindings)[0]['evidence']['reason']=='empty_symbol_mask'


def test_inference_origin_and_original_identity_bound_without_reading_rgb(tmp_path):
    index=fixture(tmp_path/'masks');source=tmp_path/'image.png';Image.new('RGB',(40,40),'white').save(source)
    index['provenance']=dict(image_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),checkpoint_sha256='1'*64,model_config_sha256='2'*64)
    sem,bindings=build_fixture_binding(index,tmp_path/'masks',source,tmp_path/'legend_binding',VLM());source.unlink()
    assert associate(index,tmp_path/'masks',sem,bindings)[0]['status']=='resolved'
    bad=deepcopy(bindings);bad['original_rgb']['input_file_sha256']='0'*64
    with pytest.raises(ValueError,match='original RGB differs'):associate(index,tmp_path/'masks',sem,bad)
    bad=deepcopy(bindings);bad['origin']['checkpoint_sha256']='3'*64
    with pytest.raises(ValueError,match='origin changed'):associate(index,tmp_path/'masks',sem,bad)
    index.pop('provenance')
    with pytest.raises(ValueError,match='production Mask provenance'):associate(index,tmp_path/'masks',sem,bindings)


@pytest.mark.parametrize('fault',[ 'mask_pixels','mask_support','legend_pixels','symbol_focus','focus_mask_pixels','focus_source',
    'observation_source','observation_context','observation_highlight','missing_focus','missing_highlight','missing_receipt',
    'forged_legend','forged_instance','changed_parent','legacy_visual','legacy_target_hint','extra_record','duplicate_legend',
    'missing_legend','extra_legend','duplicate_target','missing_target'])
def test_receipt_tampering_rejected_before_cv(tmp_path,fault):
    index,source,vlm,bindings,sem=make_binding(tmp_path);bad=deepcopy(bindings);target=bad['items'][0];legend=bad['legend_items'][0]
    if fault=='mask_pixels':target['mask_evidence'][2]['pixel_sha256']='0'*64
    elif fault=='mask_support':target['mask_evidence'][2]['support_pixels']=0
    elif fault=='legend_pixels':legend['symbol_evidence']['pixel_sha256']='0'*64
    elif fault=='symbol_focus':legend['symbol_focus']['crop_bbox'][0]=1
    elif fault=='focus_mask_pixels':legend['symbol_focus']['images'][1]['pixel_sha256']='0'*64
    elif fault=='focus_source':legend['symbol_focus']['source_images'][0]['file_sha256']='0'*64
    elif fault.startswith('observation_'):
        key={'observation_source':'source_file_sha256s','observation_context':'context_file_sha256s','observation_highlight':'highlight_file_sha256s'}[fault]
        legend['symbol_observation'][key][0]='0'*64
    elif fault=='missing_focus':legend.pop('symbol_focus')
    elif fault=='missing_highlight':legend.pop('symbol_highlight')
    elif fault=='missing_receipt':legend.pop('symbol_observation')
    elif fault=='forged_legend':legend['binding']['reason']='invented'
    elif fault=='forged_instance':target['binding']['component_id']='forged-component'
    elif fault=='changed_parent':target['predicted_entry_id']='foreign-entry'
    elif fault=='legacy_visual':target['binding']['visual_consistency']={}
    elif fault=='legacy_target_hint':target['target_highlight']={}
    elif fault=='extra_record':bad['legacy']={}
    elif fault=='duplicate_legend':bad['legend_items'].append(deepcopy(legend))
    elif fault=='missing_legend':bad['legend_items']=[]
    elif fault=='extra_legend':extra=deepcopy(legend);extra['predicted_entry_id']='extra';bad['legend_items'].append(extra)
    elif fault=='duplicate_target':bad['items'].append(deepcopy(target))
    else:bad['items']=[]
    with pytest.raises(ValueError):associate(index,tmp_path/'masks',sem,bad)


def test_observation_failure_keeps_hash_chain_and_uses_native_child_identity(tmp_path):
    index,source,vlm,bindings,sem=make_binding(tmp_path,vlm=VLM(error='fixture transport failure'))
    relation=associate(index,tmp_path/'masks',sem,bindings)[0]
    assert relation['status']=='resolved' and relation['entry_id']==index['entries'][0]['entry_id']
    assert relation['component_id']==index['parents'][0]['children'][0]['child_id']
    assert relation['evidence']['legend_binding']['reason']=='fixture transport failure'
    assert 'observation' not in relation['evidence']['symbol_observation']
    bad=deepcopy(bindings);bad['legend_items'][0]['symbol_observation']['observation']=dict(status='readable',observed_text='A',reason=None)
    with pytest.raises(ValueError,match='only an explicit error'):associate(index,tmp_path/'masks',sem,bad)


def test_all_predicted_entries_observed_once_even_without_children(tmp_path):
    index=fixture(tmp_path/'masks');index['parents'][0]['children']=[]
    index['entries'].append(dict(index['entries'][0],entry_id='orphan-entry'))
    source=tmp_path/'image.png';Image.new('RGB',(40,40),'white').save(source);vlm=VLM()
    sem,bindings=build_fixture_binding(index,tmp_path/'masks',source,tmp_path/'legend_binding',vlm)
    assert len(vlm.calls)==2 and len(bindings['legend_items'])==2 and len(bindings['items'])==1
    relation=associate(index,tmp_path/'masks',sem,bindings)[0]
    assert relation['status']=='unassigned' and relation['child_id'] is None
    assert relation['evidence']['legend_binding']['status']=='resolved'
    assert relation['evidence']['reason']=='predicted_parent_has_no_children'


@pytest.mark.parametrize('has_child', [False, True])
def test_empty_native_inventory_round_trips_through_measure_artifacts(tmp_path, has_child):
    from scr.route.pipeline import measure_artifacts
    index=fixture(tmp_path/'masks', empty=True)
    if not has_child:
        index['parents'][0]['children']=[]
    source=tmp_path/'image.png'
    Image.new('RGB',(40,40),'white').save(source)
    sem,bindings=build_fixture_binding(index,tmp_path/'masks',source,tmp_path/'legend_binding',VLM())
    result=measure_artifacts(index,tmp_path/'masks',sem,bindings,tmp_path/'measurement')
    parent,=result['parents']
    expected=['child-0'] if has_child else []
    assert parent['entry_id']=='entry-0' and parent['parent_id']=='parent-0' and parent['kind']=='scatter'
    assert parent['attempted_child_ids']==parent['input_child_ids']==expected
    assert parent['numeric_child_ids']==[]
    assert parent['candidate_count']==parent['measured_count']==0
    if has_child:
        assert parent['status']=='unmeasured'
        receipt,=parent['child_outcomes']
        assert receipt['child_id']=='child-0' and receipt['status']=='empty_mask'
    else:
        assert parent['status']=='empty' and parent['child_outcomes']==[]


def test_native_series_without_legend_symbol_keeps_children_and_skips_text_request(tmp_path):
    from scr.route.contracts.masks import NO_LEGEND_SYMBOL, validate_masks
    root = tmp_path/'masks'
    from scr.route.contracts.masks import AXIS_SEMANTICS, FORMAT
    from scr.route.pipeline import measure_artifacts
    axes = np.zeros((120, 120), np.uint8)
    axes[100, 20:101] = axes[20:101, 20] = 255
    for position in (20, 60, 100):
        axes[100:105, position] = axes[position, 16:21] = 255
    point = np.zeros_like(axes)
    point[60,60] = 255
    writer = Writer(root, 'p')
    axis_key = writer.add('axis', axes)
    point_key = writer.add('point', point)
    writer.close()
    child = dict(child_id='child-0', geometry_mask=point_key, visible_mask=point_key)
    entry = dict(entry_id='series-2', symbol_status='unavailable', symbol_source=NO_LEGEND_SYMBOL)
    index = dict(format=FORMAT, shape=[120,120], sample_id='p', parent_semantics='native_series_with_typed_membership',
                 children_status='computed', provenance={'mock':True}, entries=[entry], storage=writer.storage,
                 parents=[dict(parent_id='series-2', entry_id='series-2', kind='scatter', children=[child])],
                 axis_tick=dict(status='computed', semantics=AXIS_SEMANTICS, shape=[120,120], mask=axis_key))
    source = tmp_path/'image.png'
    Image.new('RGB', (120,120), 'white').save(source)
    vlm = VLM()
    seed = semantic()
    seed['coordinate']['axes'][0]['tick_labels'] = ['0','5','10']
    seed['coordinate']['axes'][1]['tick_labels'] = ['10','5','0']
    record, bindings = build_fixture_binding(index, root, source, tmp_path/'bindings', vlm, semantic_seed=seed)
    assert not vlm.calls
    assert record['legend']['entries'][0]['text'] is None
    assert record['legend']['series'][0]['series_id'] == 'series-2'
    assert 'symbol' not in bindings['items'][0]['mask_roles']
    relation, = associate(index, root, record, bindings)
    assert relation['status'] == 'resolved' and relation['group_id'] == relation['series_id'] == 'series-2'
    assert relation['child_id'] == relation['component_id'] == 'child-0'
    assert relation['evidence']['symbol_observation'] == {'error':NO_LEGEND_SYMBOL}
    assert relation['evidence']['measurement_identity_basis'] == 'native_parent_and_coordinate'
    result = measure_artifacts(index, root, record, bindings, tmp_path/'measurement')
    row, = result['components'][0]['rows']
    assert row['released'] and row['series_id'] == 'series-2' and row['child_id'] == 'child-0'
    assert (row['x'],row['y']) == pytest.approx((5.,5.))

    forged = deepcopy(bindings)
    forged['legend_items'][0]['symbol_evidence'] = {'mask_key':'geometry'}
    with pytest.raises(ValueError, match='Unavailable legend symbol'):
        associate(index, root, record, forged)
    index['entries'][0]['symbol_mask'] = 'geometry'
    with pytest.raises(ValueError, match='Unavailable ISeg legend symbol'):
        validate_masks(index)
