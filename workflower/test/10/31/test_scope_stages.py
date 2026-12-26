"""CPU scope provenance: preserve gray masks and keep clipping causes separate."""
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from ISeg.ISeg_f2d.storage import Writer
from ISeg.ISeg_f2d.storage import Archive
from scr.route.scope import apply_scope


def fixture(tmp_path):
    root=tmp_path/'raw';writer=Writer(root,'v');arrays={}
    for key in ('axis','symbol','geometry','visible'):
        value=np.zeros((4,5),np.uint8);value[1,1]=255;value[2,2]=64
        arrays[key]=value;writer.add(key,value)
    writer.close()
    visual=root/'visuals/e.npz';visual.parent.mkdir();np.savez(visual,rgb=np.zeros((1,1,3),np.uint8))
    index=dict(format='iseg-f2d-mask.v2',visual_interface='rgb_shape_v1',sample_id='v',
        parent_semantics='predicted_legend_entry_and_type',children_status='computed',shape=[4,5],
        entries=[dict(entry_id='e',box=[0,0,2,2],symbol_mask='symbol',visual=dict(file='visuals/e.npz'))],
        parents=[dict(parent_id='p',entry_id='e',kind='curve',children=[dict(child_id='child',geometry_mask='geometry',visible_mask='visible')])],
        axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=[4,5],mask='axis'),storage=writer.storage,
        physical_scope=dict(method='padding_inverse.v1',raw_root=str(tmp_path/'model_canvas'),
            removed_support_pixels=dict(axis=0,symbol=0,geometry=0,visible=1)))
    return root,index,arrays


def test_valid_view_retains_padding_cause_without_changing_pixels(tmp_path):
    root,index,arrays=fixture(tmp_path);before=deepcopy(index);valid=tmp_path/'valid.png'
    Image.fromarray(np.full((4,5),255,np.uint8)).save(valid)
    result=apply_scope(index,root,valid,tmp_path/'scoped');scope=result['physical_scope']
    assert index==before
    assert scope['removed_support_pixels']==before['physical_scope']['removed_support_pixels']
    assert scope['stages'][0]==before['physical_scope']
    assert all(n==0 for n in scope['stages'][1]['removed_support_pixels'].values())
    receipt=scope['stages'][1]['valid_mask']
    assert receipt['valid_pixels']==20 and receipt['excluded_pixels']==0
    assert receipt['sha256']==hashlib.sha256(valid.read_bytes()).hexdigest()
    archive=Archive(tmp_path/'scoped',result)
    try:
        for key,value in arrays.items():assert np.array_equal(archive[key],value)
    finally:archive.close()


def test_view_exclusions_are_additive_and_reapplication_is_not_double_counted(tmp_path):
    root,index,arrays=fixture(tmp_path);valid=tmp_path/'valid.png'
    mask=np.full((4,5),255,np.uint8);mask[2,2]=0;Image.fromarray(mask).save(valid)
    first=apply_scope(index,root,valid,tmp_path/'first')
    second=apply_scope(first,tmp_path/'first',valid,tmp_path/'second')
    scope=second['physical_scope']
    assert scope['removed_support_pixels']==dict(axis=1,symbol=1,geometry=1,visible=2)
    assert [s['removed_support_pixels']['visible'] for s in scope['stages']]==[1,1,0]
    assert scope['stages'][0]['raw_root']==index['physical_scope']['raw_root']
    assert len(scope['stages'])==3
    archive=Archive(tmp_path/'second',second)
    try:
        for key,value in arrays.items():
            expected=value.copy();expected[2,2]=0
            assert np.array_equal(archive[key],expected)
    finally:archive.close()
    assert (tmp_path/'second/visuals/e.npz').read_bytes()==(root/'visuals/e.npz').read_bytes()


def test_scoped_and_portable_archives_keep_native_prediction_with_hash(tmp_path):
    from scr.route.reporting import _snapshot_mask_archive
    from ISeg.ISeg_f2d.storage import read, save, sha
    root,index,_=fixture(tmp_path)
    native=root/'native-prediction.json'
    save(native,{'parents':[{'id':'series-2'}]})
    index['native_export']=dict(file=native.name,sha256=sha(native),scope='before_view_exclusions')
    valid=tmp_path/'valid.png'
    Image.new('L',(5,4),255).save(valid)
    scoped=tmp_path/'scoped'
    result=apply_scope(index,root,valid,scoped)
    assert (scoped/native.name).read_bytes()==native.read_bytes()
    report_index=_snapshot_mask_archive(scoped/'annotations/v.json',tmp_path/'report','view')
    portable=read(report_index)
    assert portable['native_export']==result['native_export']
    assert (report_index.parent/portable['mask_root']/native.name).read_bytes()==native.read_bytes()
