"""Retain native model evidence alongside scoped F2D Mask archives."""
from pathlib import Path
import shutil

from .storage import sha


def _copy_file(relative, source, destination, expected_sha=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    src, dst = (source / relative).resolve(), (destination / relative).resolve()
    if Path(relative).is_absolute() or not src.is_relative_to(source) or not dst.is_relative_to(destination):
        raise ValueError('ISeg evidence path outside archive')
    if expected_sha is not None and sha(src) != expected_sha:
        raise ValueError('ISeg evidence archive SHA256 mismatch')
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def copy_visuals(index, source, destination):
    for relative in {entry['visual']['file'] for entry in index['entries'] if 'visual' in entry}:
        _copy_file(relative, source, destination)


def copy_evidence(index, source, destination):
    for spec in (index.get('diagnostics', {}).get('probability_archive'), index.get('native_export')):
        if spec is not None:
            _copy_file(spec['file'], source, destination, spec['sha256'])
