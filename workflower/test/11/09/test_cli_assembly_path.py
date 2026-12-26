"""CPU wiring tests for the single CLI assembly path (no model construction)."""
import json
from pathlib import Path

import pytest

import run
from scr.route import assembly


class FakePipeline:
    def __init__(self, status='complete'):
        self.status = status
        self.calls = []

    def run(self, source, output, *, soft_mask=None):
        self.calls.append((Path(source), Path(output), soft_mask))
        Path(output).mkdir(parents=True, exist_ok=True)
        return dict(format='f2d-result.v1', status=self.status, views=[], candidate_count=0, released_count=0)


def test_extract_uses_the_shared_assembly_path(tmp_path, monkeypatch):
    source = tmp_path/'source.png'; source.write_bytes(b'not-a-real-image')
    fake = FakePipeline()
    monkeypatch.setattr(assembly, 'build_pipeline', lambda config, output: fake)
    output = tmp_path/'run'
    assert run.main(['extract', str(source), '--output', str(output)]) == 0
    assert fake.calls and fake.calls[0][2] is None
    assert json.loads((output/'config.json').read_text())['format'] == 'f2d-runtime.v2'
    assert json.loads((output/'run_manifest.json').read_text())['command'] == 'extract'


def test_crop_constructs_only_the_detector(tmp_path, monkeypatch):
    source = tmp_path/'source.png'; source.write_bytes(b'not-a-real-image')
    seen = {}
    monkeypatch.setattr(assembly, 'build_detector', lambda config, output: seen.setdefault('detector', object()))
    monkeypatch.setattr(assembly, 'build_pipeline', lambda *a: pytest.fail('crop must not build the VLM/ISeg pipeline'))
    monkeypatch.setattr('scr.cv_crop.crop_panels',
        lambda source, destination, detector, **options: dict(status='complete', panels=[]))
    output = tmp_path/'run'
    assert run.main(['crop', str(source), '--output', str(output)]) == 0
    assert 'detector' in seen


@pytest.mark.parametrize("command,result,expected", [
    ('extract', dict(status='held'), ('held', 'held')),
    ('measure', dict(status='complete'), ('complete', 'complete')),
    ('measure', dict(status='held'), ('held', 'held')),
    ('serve', dict(status='running'), ('complete', 'running')),
    ('serve', dict(status='exited'), ('interrupted', 'exited')),
    ('serve', dict(status='failed'), ('failed', 'failed')),
])
def test_run_status_maps_each_command_explicitly(command, result, expected):
    assert run.run_status(command, result) == expected


@pytest.mark.parametrize("command,result", [
    ('extract', dict(status='almost_done')),
    ('extract', dict()),
    ('measure', dict(status='measured_ish')),
    ('serve', dict(status='complete')),
    ('serve', dict()),
])
def test_run_status_never_promotes_an_unknown_or_unmapped_status(command, result):
    with pytest.raises(ValueError):
        run.run_status(command, result)


def test_extract_surfaces_a_held_run_as_a_nonzero_exit(tmp_path, monkeypatch):
    source = tmp_path/'source.png'; source.write_bytes(b'not-a-real-image')
    monkeypatch.setattr(assembly, 'build_pipeline', lambda config, output: FakePipeline(status='held'))
    output = tmp_path/'run'
    assert run.main(['extract', str(source), '--output', str(output)]) == 2
    assert json.loads((output/'run_manifest.json').read_text())['status'] == 'held'


def test_batch_owns_the_initial_manifest(tmp_path, monkeypatch):
    from scr.route import batch
    from scr.route.io import save_json
    def execute(manifest, config, output, **kwargs):
        assert not (output/'run_manifest.json').exists()
        save_json(output/'run_manifest.json',dict(command='batch',status='complete',processed_count=2))
        return dict(status='complete')
    monkeypatch.setattr(batch,'run_batch',execute)
    output=tmp_path/'batch'
    assert run.main(['batch','--manifest',str(tmp_path/'selection.json'),'--output',str(output)])==0
    assert json.loads((output/'run_manifest.json').read_text())['processed_count']==2
