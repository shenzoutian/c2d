"""GT identity uses two observed cap masks in the correct pixel coordinate system."""
import numpy as np
import pytest

from scr.metric.parent_quality import _bar_mask_matches

def example(*, horizontal=False, shared=False, fragment=False, cropped=False):
    shape=(36,34)
    assets={}
    refs=[]
    for sid,x0 in [('A',3),('B',17)]:
        mask=np.zeros(shape,np.uint8)
        mask[5:26,x0:x0+7]=255
        assets[sid]=mask.T if horizontal else mask
        refs.append(dict(series_id=sid,mask_key=sid,bar_orientation='horizontal' if horizontal else 'vertical',
                         bar_bboxes_norm=[[0,0,1,1]]))
    affine=np.eye(3)
    if cropped:
        affine[:2,:2]*=2
        affine[:2,2]=[-3,-4]
    size=list(assets['A'].shape)
    archive={}
    native={}
    def child(gid,cid,x):
        masks={}
        for k,y in [('end_a',5),('end_b',25)]:
            target=np.zeros((size[0]*2,size[1]*2),np.uint8)
            if not shared or k=='end_b':
                observed=np.array([[p,y,1] if not horizontal else [y,p,1] for p in range(x,x+7)])
                canvas=observed@affine.T
                target[canvas[:,1].astype(int),canvas[:,0].astype(int)]=255
            key=cid+'.'+k
            archive[key]=target
            masks[k+'_mask']=key
        native.setdefault(gid,{'children':[]})['children'].append(dict(child_id=cid,orientation=refs[0]['bar_orientation'],**masks))
    child('p1','b1',17);child('p2','b2',3)
    if fragment:child('p3','b3',17)
    return _bar_mask_matches(archive,native,list(native),refs,assets,dict(source_size_hw=size),affine)

@pytest.mark.parametrize('horizontal', [False,True])
@pytest.mark.parametrize('cropped', [False,True])
def test_two_ends_bind_to_one_bar_in_source_frame(horizontal,cropped):
    matched=example(horizontal=horizontal,cropped=cropped)
    assert matched['p1'][0]['series_id']=='B'
    assert matched['p2'][0]['series_id']=='A'
    assert matched['p1'][1]['matched_child_cap_pairs']=={'b1':{'B':[0]}}

def test_shared_single_cap_or_fragmented_owner_stays_ambiguous():
    assert all(r is None for r,e in example(shared=True).values())
    refs=example(fragment=True)
    assert refs['p1'][0] is None and refs['p3'][0] is None
    assert refs['p1'][1]['reason']=='multiple_parents_claim_same_bar_series'
    assert refs['p2'][0]['series_id']=='A'

def test_shared_baseline_with_both_native_caps_selects_the_correct_height():
    shape=[35,24]
    refs=[]; assets={}
    for name,top in [('short',16),('tall',4)]:
        mask=np.zeros(shape,np.uint8)
        mask[top:29,6:16]=255
        assets[name]=mask
        refs.append(dict(series_id=name,mask_key=name,bar_orientation='vertical',bar_bboxes_norm=[[0,0,1,1]]))
    archive={}
    for name,y in [('a',4),('b',28)]:
        field=np.zeros(shape,np.uint8);field[y,6:16]=255
        archive[name]=field
    native={'g':dict(children=[dict(child_id='c',orientation='vertical',end_a_mask='a',end_b_mask='b')])}
    def identify():
        return _bar_mask_matches(archive,native,['g'],refs,assets,dict(source_size_hw=shape),np.eye(3))['g']
    assert identify()[0]['series_id']=='tall'
    # Two geometrically indistinguishable targets cannot assign a native group.
    assets['short']=assets['tall'].copy()
    assert identify()[0] is None
    # One shared baseline alone cannot select either artist, regardless of height.
    assets['short'][:16]=0
    archive['a'][:]=0
    assert identify()[0] is None
