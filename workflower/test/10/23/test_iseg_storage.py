import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from ISeg.ISeg_f2d.storage import Writer, Archive


def make_archive(tmp_path):
    raster=np.zeros((12,18),dtype=np.uint8);raster[3:6,7:10]=127
    writer=Writer(tmp_path,'sample');writer.add('mask',raster);writer.close()
    return {'shape':[12,18],'storage':writer.storage},raster


def test_roundtrip_gray_sparse_and_empty_masks(tmp_path):
    index,raster=make_archive(tmp_path)
    with Archive(tmp_path,index) as masks:
        assert np.array_equal(masks['mask'],raster)
    other=tmp_path/'empty';writer=Writer(other,'sample');writer.add('empty',np.zeros((12,18),dtype=np.uint8));writer.close()
    with Archive(other,{'shape':[12,18],'storage':writer.storage}) as masks:
        assert not masks['empty'].any()


@pytest.mark.parametrize('field,value',[
    ('file','../outside.npz'),('file','/tmp/outside.npz'),('offset_xy',[-1,3]),
    ('offset_xy',[float('nan'),3]),('offset_xy',[True,3]),('offset_xy',[19,3]),
    ('shape',[1,2]),('shape',[3.0,3]),('array','../mask')])
def test_rejects_invalid_metadata(tmp_path,field,value):
    index,_=make_archive(tmp_path);index['storage']['mask'][field]=value
    with Archive(tmp_path,index) as masks:
        with pytest.raises(ValueError):masks['mask']


def test_rejects_external_symlink(tmp_path):
    index,_=make_archive(tmp_path/'inside')
    target=tmp_path/'outside.npz';np.savez(target,mask=np.ones((3,3),dtype=np.uint8))
    (tmp_path/'inside'/'escape.npz').symlink_to(target)
    index['storage']['mask']['file']='escape.npz'
    with Archive(tmp_path/'inside',index) as masks:
        with pytest.raises(ValueError,match='escapes'):masks['mask']


def test_rejects_corrupt_dtype_even_under_optimized_python(tmp_path):
    index,_=make_archive(tmp_path)
    np.savez(tmp_path/'wrong.npz',mask=np.ones((3,3),dtype=np.float64)*np.nan)
    index['storage']['mask']['file']='wrong.npz'
    path=tmp_path/'index.json';path.write_text(json.dumps(index))
    code="from ISeg.ISeg_f2d.storage import Archive,read; a=Archive(__import__('sys').argv[1],read(__import__('sys').argv[2])); a['mask']"
    result=subprocess.run([sys.executable,'-O','-c',code,str(tmp_path),str(path)],capture_output=True,text=True,cwd=Path(__file__).resolve().parents[4],env=os.environ.copy())
    assert result.returncode!=0 and 'ValueError' in result.stderr


@pytest.mark.parametrize('value',['..','../sample','a/b','a\\b','',None])
def test_writer_rejects_unsafe_sample_ids(tmp_path,value):
    with pytest.raises(ValueError):Writer(tmp_path,value)


def test_writer_rejects_unsafe_keys_families_and_duplicate_output(tmp_path):
    writer=Writer(tmp_path,'safe');a=np.zeros((2,2),dtype=np.uint8)
    with pytest.raises(ValueError):writer.add('../key',a)
    with pytest.raises(ValueError):writer.add('key',a,'../data')
    with pytest.raises(ValueError):writer.add('key',a.astype(float))
    writer.add('key',a)
    with pytest.raises(ValueError):writer.add('key',a)
    writer.close()
    another=Writer(tmp_path,'safe')
    with pytest.raises(FileExistsError):another.add('other',a)
