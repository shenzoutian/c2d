"""Content-addressed local VLM release; no old workspace authority."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

from scr.route.contracts.digest import sha256_file

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SCHEMAS = ROOT.parent / 'route' / 'schema'
CONTRACTS = ROOT.parent / 'route' / 'contracts'
TASKS = ('layout', 'chart_type', 'coordinate')
PROMPTS = (*TASKS, 'system', 'symbol_observation', 'tick_audit', 'tick_numeric', 'tick_cards', 'bar_tip_values')


def declared_files():
    """Released files the code declares, independent of the manifest.

    Every cross-module contract and every generated schema belongs to the
    release, so a new contract file cannot be added without pinning it: an
    unpinned contract is drift the manifest itself could not detect.
    """
    return sorted([f'scr/route/contracts/{p.name}' for p in CONTRACTS.glob('*.py')]
                  + [f'scr/route/schema/{p.name}' for p in SCHEMAS.glob('*.schema.json')]
                  + [f'scr/vlm/prompts/{name}.txt' for name in PROMPTS])


def verify_release():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    if manifest['format'] != 'f2d-vlm-release.v1':
        raise ValueError('Unsupported VLM release')
    if manifest['tasks']!=list(TASKS):raise ValueError('VLM release tasks differ from declared tasks')
    missing=[name for name in declared_files() if name not in manifest['files']]
    if missing:
        raise ValueError('VLM release is missing declared files: '+', '.join(missing)+'; run run.py export-schemas')
    for name, expected in manifest['files'].items():
        path = (PROJECT / name).resolve()
        if not path.is_relative_to(PROJECT):
            raise ValueError('Release path escapes project')
        if sha256_file(path) != expected:
            raise ValueError('VLM release drift: ' + name)
    return manifest


def refresh_manifest():
    """Re-pin every released file after an intentional, reviewed edit.

    Declared contracts and schemas join the release when missing; every pin is
    refreshed, and a pin whose file disappeared is an error, not a dropped entry.
    """
    path = ROOT / 'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest['format'] != 'f2d-vlm-release.v1':
        raise ValueError('Unsupported VLM release')
    manifest['tasks']=list(TASKS)
    for name in declared_files():
        manifest['files'].setdefault(name, '')
    changed = []
    for name in manifest['files']:
        target = (PROJECT / name).resolve()
        if not target.is_relative_to(PROJECT) or not target.is_file():
            raise ValueError('Released file is missing: ' + name)
        digest = sha256_file(target)
        if digest != manifest['files'][name]:
            changed.append(name)
            manifest['files'][name] = digest
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return changed


@dataclass(frozen=True)
class Release:
    manifest: dict
    processor: dict
    schemas: dict
    prompts: dict
    identity: str


def load_release():
    manifest = verify_release()
    return Release(manifest, json.loads((ROOT/'processor.json').read_text()),
        {t: json.loads((SCHEMAS/(t+'.schema.json')).read_text()) for t in TASKS},
        {t: (ROOT/'prompts'/(t+'.txt')).read_text().strip() for t in PROMPTS},
        hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())
