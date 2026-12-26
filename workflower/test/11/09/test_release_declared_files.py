"""The VLM release pins every declared contract and generated schema."""
from pathlib import Path

import pytest

from scr.vlm import release


def test_every_declared_contract_and_schema_is_pinned():
    manifest = release.verify_release()
    declared = set(release.declared_files())
    assert declared <= set(manifest['files'])
    assert {'scr/route/contracts/masks.py', 'scr/route/contracts/digest.py',
            'scr/route/contracts/status.py'} <= declared
    assert {'scr/route/schema/coordinate.schema.json', 'scr/route/schema/legend_binding.schema.json'} <= declared


def test_an_unpinned_declared_contract_is_release_drift(tmp_path, monkeypatch):
    contracts = tmp_path / 'contracts'
    contracts.mkdir()
    (contracts / 'newly_added.py').write_text('VALUE = 1\n')
    monkeypatch.setattr(release, 'CONTRACTS', contracts)
    with pytest.raises(ValueError, match='missing declared files: scr/route/contracts/newly_added.py'):
        release.verify_release()


def test_declared_files_are_sorted_project_relative_paths():
    declared = release.declared_files()
    assert declared == sorted(declared)
    assert all(Path(name).suffix in {'.py', '.json', '.txt'} for name in declared)
