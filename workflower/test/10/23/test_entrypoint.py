"""Exercise the sole CLI in a different cwd using only the active f2d-env."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]


def run_cli(tmp_path,*args):
    return subprocess.run([sys.executable,str(ROOT/'run.py'),*map(str,args)],cwd=tmp_path,
                          text=True,capture_output=True,timeout=60)


def chart_type_response():
    return dict(schema_version='f2d.vlm.v7',images_id='panel.png',image_son_id=None,
        chart_type=dict(types=['curve'],other_types=[],complete=True,issues=[]))


def test_validate_contract_from_other_cwd(tmp_path):
    payload=tmp_path/'chart.json';payload.write_text(json.dumps(chart_type_response()))
    checked=run_cli(tmp_path,'validate','chart_type',payload)
    assert checked.returncode==0,checked.stderr
    assert json.loads(checked.stdout)==dict(task='chart_type',structural='valid',cross_reference='contract_validator')


def test_binding_validation_reports_that_structure_alone_is_not_a_cross_check(tmp_path):
    payload=tmp_path/'legend.json';payload.write_text(json.dumps(dict(items=[])))
    checked=run_cli(tmp_path,'validate','legend_binding',payload)
    assert checked.returncode==0,checked.stderr
    assert json.loads(checked.stdout)==dict(task='legend_binding',structural='valid',
        cross_reference='not_performed_here')
    without=run_cli(tmp_path,'validate','instance_binding',payload,'--semantic',payload)
    assert without.returncode==1 and 'legend_bindings_archive' in without.stderr


def test_validate_rejects_invalid_contract_without_writing_output(tmp_path):
    payload=tmp_path/'chart.json';payload.write_text(json.dumps(dict(chart_type_response(),chart_type={})))
    rejected=run_cli(tmp_path,'validate','chart_type',payload)
    assert rejected.returncode==1 and 'F2D error' in rejected.stderr
    assert not list(tmp_path.glob('*/*'))
