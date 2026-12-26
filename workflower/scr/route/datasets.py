"""Read-only dataset catalog, with GT isolated behind a separate evaluation API.

This module never imports either source project or performs model inference.
Only image paths, hashes and catalog metadata leave load_inputs(). Predictions
must be completed before read_evaluation_targets() is used by an evaluator.
"""
from __future__ import annotations
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re

from .contracts.digest import sha256_file
import sqlite3
import zlib


ROLES = ('benchmark', 'showcase', 'partial_reference')
STARRY_INVENTORY = 'metadata/manifests/image_inventory.json'
STARRY_FILES = 'metadata/manifests/file_manifest.json'
NATIVE_DIGEST_FILES = ('manifest.jsonl', 'manifests/release_manifest.json')
SOURCE_FIELDS = ('kind', 'dataset', 'license', 'source_id', 'source_group', 'transform', 'recipe_id')
DOCUMENT_KINDS = ('manifest', 'truth', 'geometry', 'calibration', 'quality', 'scene', 'eval')


_sha = sha256_file


def _sample_id(value):
    if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) is None:
        raise ValueError('invalid_dataset_sample_id')
    return value


def _inside(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('dataset_asset_outside_root')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('dataset_asset_outside_root')
    return path


def _verified(path, expected):
    if not isinstance(expected, str) or re.fullmatch(r'[0-9a-f]{64}', expected) is None:
        raise ValueError('invalid_dataset_asset_hash')
    actual = _sha(path)
    if actual != expected:
        raise ValueError('dataset_asset_hash_mismatch:' + str(path))
    return actual


def _native_rows(root):
    path = _inside(root, 'manifest.jsonl')
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    ids = [_sample_id(row['sample_id']) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate_dataset_sample_id')
    return rows


def public_manifest(root):
    return Path(root) / 'inputs' / 'manifest.jsonl'


def sealed_target_index(root):
    """Verify the scorer catalogs once, after the prediction inventory is final."""
    root = Path(root).resolve()
    release_path = _inside(root, 'sealed/manifests/release_manifest.json')
    release = json.loads(release_path.read_text())
    checksums = _inside(root, 'sealed/manifests/file_checksums.jsonl')
    _verified(checksums, release['file_checksums_sha256'])
    files = {}
    with checksums.open() as handle:
        for line in handle:
            item = json.loads(line)
            if item['path'] in files:
                raise ValueError('duplicate_sealed_asset_path')
            files[item['path']] = item['sha256']
    public_hash = _verified(_inside(root, 'inputs/manifest.jsonl'), release['public_input_manifest_sha256'])
    if files['inputs/manifest.jsonl'] != public_hash:
        raise ValueError('sealed_and_public_manifest_hash_mismatch')
    scoring = _inside(root, 'sealed/scoring_manifest.jsonl')
    _verified(scoring, files['sealed/scoring_manifest.jsonl'])
    groups = {}
    with scoring.open() as handle:
        for line in handle:
            row = json.loads(line)
            sid = _sample_id(row['sample_id'])
            if sid in groups:
                raise ValueError('duplicate_sealed_scoring_id')
            groups[sid] = {k: row.get(k) for k in ('primary_group','subgroup')}
    with public_manifest(root).open() as handle:
        public_ids = {json.loads(line)['sample_id'] for line in handle}
    if set(groups) != public_ids or len(groups) != release['sample_count']:
        raise ValueError('sealed_and_public_sample_inventory_mismatch')
    return dict(root=str(root), groups=groups, files=files, release_sha256=_sha(release_path))


def _starry_catalog(root):
    files = json.loads(_inside(root, STARRY_FILES).read_text())['files']
    checksums = {item['path']: item['sha256'] for item in files}
    if len(checksums) != len(files):
        raise ValueError('duplicate_starry_asset')
    inventory = _inside(root, STARRY_INVENTORY)
    _verified(inventory, checksums[STARRY_INVENTORY])
    rows = []
    for image in json.loads(inventory.read_text()):
        sid = image['sha256']
        if re.fullmatch(r'[0-9a-f]{64}', sid) is None or image['asset_id'] != sid:
            raise ValueError('invalid_starry_image_id')
        if checksums.get(image['path']) != sid:
            raise ValueError('starry_image_inventory_hash_mismatch')
        rows.append(dict(sample_id=sid, image=image['path'], target_ids=image['targets']))
    return rows, checksums


def _select(rows, sample_ids):
    lookup = {row['sample_id']: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError('duplicate_dataset_sample_id')
    ids = list(lookup) if sample_ids is None else list(sample_ids)
    for sid in ids:
        _sample_id(sid)
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate_selected_sample_id')
    if not set(ids).issubset(lookup):
        raise ValueError('unknown_dataset_sample_id:' + ','.join(sorted(set(ids) - set(lookup))))
    return [lookup[sid] for sid in ids]


def _database(path):
    # immutable=1 prevents SQLite sidecars and locking for these static sources.
    connection = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA query_only=ON')
    return connection


def database_digest(dataset_path):
    """Match the source project's native inventory digest, without importing it."""
    path = Path(dataset_path).expanduser().resolve()
    if (path/STARRY_INVENTORY).is_file():
        return _sha(_inside(path, STARRY_FILES))
    if public_manifest(path).is_file():
        # Every model input is pinned in this image-only catalog. Scoring
        # assets are read and verified separately after predictions finish.
        return _sha(_inside(path, 'inputs/manifest.jsonl'))
    if (path / 'train_manifest.json').is_file():
        return _sha(_inside(path, 'train_manifest.json'))
    if path.is_dir():
        digest = hashlib.sha256()
        for name in NATIVE_DIGEST_FILES:
            digest.update(name.encode())
            digest.update(_inside(path, name).read_bytes())
        return digest.hexdigest()
    return _sha(path)


def declared_roles(roles):
    """Declared catalogue paths as resolved paths, from the run configuration."""
    declared = roles or {}
    if not isinstance(declared, dict):
        raise ValueError('dataset_roles_must_be_a_mapping')
    return {role: Path(declared[role]).expanduser().resolve() for role in ROLES if declared.get(role)}


def dataset_role(dataset_path, roles=None):
    """Role of one dataset path in the catalogue this run declares.

    Roles are host configuration, never code constants: nothing is a benchmark
    unless the run says so, and an undeclared path is historical evidence.
    """
    path = Path(dataset_path).expanduser().resolve()
    for role, declared in declared_roles(roles).items():
        if path == declared:
            return role
    return 'historical'


def load_inputs(dataset_path, sample_ids=None, *, roles=None):
    """Return image-only inference inputs, never GT/registry/tasks/Mask content.

    Catalog group/source fields describe selection provenance and must not be
    forwarded to the VLM. Only image_path supplies model pixels. A selected
    benchmark subset supports its own descriptive summary, not full-benchmark
    metrics. Partial scientific references have their own reviewed-series scope;
    showcase/historical records are per-sample-only.
    """
    path = Path(dataset_path).expanduser().resolve()
    role = dataset_role(path, roles)
    inputs = []
    if public_manifest(path).is_file():
        manifest = _inside(path, 'inputs/manifest.jsonl')
        with manifest.open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        selected = _select(rows, sample_ids)
        for row in selected:
            sid = _sample_id(row['sample_id'])
            image = _inside(path/'inputs', row['image'])
            if not image.is_relative_to(path/'inputs'/'images'):
                raise ValueError('public_dataset_image_outside_image_directory')
            inputs.append(dict(sample_id=sid, image_path=str(image), image_sha256=_verified(image,row['sha256']),
                               role=role, split='test', group={}, source={}))
        catalog_format = 'public-image-manifest'
    elif (path / 'train_manifest.json').is_file():
        manifest = _inside(path, 'train_manifest.json')
        raw = json.loads(manifest.read_text(encoding='utf8'))
        rows = [dict(sample_id=str(r['id']), image=r['image'], sha256=r['sha256']) for r in raw['samples']]
        selected = _select(rows, sample_ids)
        for row in selected:
            sid = _sample_id(row['sample_id'])
            image = _inside(path, row['image'])
            if not image.is_relative_to(path / 'images'):
                raise ValueError('public_dataset_image_outside_image_directory')
            inputs.append(dict(sample_id=sid, image_path=str(image), image_sha256=_verified(image, row['sha256']),
                               role=role, split='val_internal', group={}, source={}))
        catalog_format = 'public-image-manifest'
    elif (path/STARRY_INVENTORY).is_file():
        rows, _ = _starry_catalog(path)
        selected = _select(rows, sample_ids)
        for row in selected:
            sid = row['sample_id']
            image = _inside(path, row['image'])
            if not image.is_relative_to(path/'images'):
                raise ValueError('starry_input_outside_images')
            inputs.append(dict(sample_id=sid, image_path=str(image), image_sha256=_verified(image,sid),
                               role=role, split='real_figures', group={}, source={}))
        catalog_format = 'starry-image-inventory'
    elif path.is_dir():
        rows = _native_rows(path)
        selected = _select(rows, sample_ids)
        for row in selected:
            sid = row['sample_id']
            image = _inside(path, Path('samples') / sid / 'image.png')
            digest = _verified(image, row['files']['image.png'])
            source = {key: row.get('source', {}).get(key) for key in SOURCE_FIELDS if key in row.get('source', {})}
            source['rendered_synthetic'] = source.get('kind') in {
                'synthetic', 'procedural_gap_fill', 'public_conditioned_reference_style_synthesis'}
            inputs.append(dict(sample_id=sid, image_path=str(image), image_sha256=digest,
                role=role, split=row['split'],
                group={key: row.get(key) for key in ('primary_group', 'subgroup', 'complexity_tier')},
                source=source))
        catalog_format = 'native-manifest'
    else:
        with closing(_database(path)) as connection:
            rows = [dict(row) for row in connection.execute(
                'SELECT sample_id,image_path,image_sha256,split,source_kind,recipe_id,license,'
                'human_status,parameter_group,template_group,style_group FROM samples ORDER BY sample_id')]
        selected = _select(rows, sample_ids)
        for row in selected:
            image = _inside(path.parent, row['image_path'])
            digest = _verified(image, row['image_sha256'])
            inputs.append(dict(sample_id=row['sample_id'], image_path=str(image), image_sha256=digest,
                role=role, split=row['split'],
                group={key: row[key] for key in ('parameter_group', 'template_group', 'style_group')},
                source=dict(kind=row['source_kind'], recipe_id=row['recipe_id'], license=row['license'],
                    human_status=row['human_status'], rendered_synthetic=row['source_kind'] == 'synthetic')))
        catalog_format = 'sqlite'
    full = bool(rows) and len(selected) == len(rows)
    return dict(format='f2d-dataset-inputs.v1', dataset_path=str(path), role=role,
        catalog_format=catalog_format, database_sha256=database_digest(path),
        total_samples=len(rows), selected_count=len(inputs), full_dataset_selected=full,
        aggregate_eligible=role == 'benchmark' and full,
        subset_summary_eligible=role == 'benchmark' and not full,
        metrics_scope=('full_benchmark' if full else 'selected_benchmark_subset_only')
            if role == 'benchmark' else ('reviewed_series_partial_reference' if role == 'partial_reference'
                                         else 'per_sample_only_excluded_from_all_aggregates'),
        redraw=role not in ('benchmark','partial_reference'), inference_payload_policy='image_only_no_catalog_metadata_or_GT',
        inputs=inputs)


def read_evaluation_targets(dataset_path, sample_id, *, roles=None, sealed_index=None):
    """Explicit GT access for post-inference evaluation; no inference fallback.

    Returns the original versioned target format, not a fabricated current
    metric adapter. The caller must convert coordinate/mask semantics explicitly.
    """
    path = Path(dataset_path).expanduser().resolve()
    sample_id = _sample_id(sample_id)
    documents, hashes = {}, {}
    mask_asset=None
    group=None
    if (path/STARRY_INVENTORY).is_file():
        rows, checksums = _starry_catalog(path)
        row = _select(rows, [sample_id])[0]
        targets, reviews = [], {}
        for tid in row['target_ids']:
            _sample_id(tid)
            if tid in reviews:
                raise ValueError('duplicate_starry_image_target')
            target_name, review_name = f'GT/{tid}.json', f'metadata/reviews/{tid}.json'
            for name in (target_name, review_name):
                hashes[name] = _verified(_inside(path, name), checksums[name])
            target = json.loads(_inside(path, target_name).read_text())
            if target['target_id'] != tid or target['preferred_image'] != row['image']:
                raise ValueError('starry_target_image_identity_mismatch')
            review = json.loads(_inside(path, review_name).read_text())
            if review['target_id'] != tid:
                raise ValueError('starry_review_target_identity_mismatch')
            targets.append(target)
            reviews[tid] = review
        documents = dict(starry_targets=targets, starry_reviews=reviews)
        notes = ['Only reviewed series digitized from the publication are reference data.',
                 'Unreferenced visible series and absent spatial Mask GT cannot support whole-figure precision.']
    elif path.is_dir():
        if public_manifest(path).is_file():
            index = sealed_index if sealed_index is not None else sealed_target_index(path)
            if index['root'] != str(path):
                raise ValueError('sealed_index_dataset_mismatch')
            group=index['groups'][sample_id]
            folder=Path('sealed/samples')/sample_id
            files={name:index['files'][str(folder/name)] for name in ('oracle.json','consumer_view.json','masks.npz')}
            hashes['sealed_release_manifest.json']=index['release_sha256']
        else:
            row = _select(_native_rows(path), [sample_id])[0]
            folder = Path('samples')/sample_id
            files=row['files']
        for name in ('oracle.json', 'consumer_view.json'):
            asset = _inside(path, folder / name)
            hashes[name] = _verified(asset, files[name])
            documents[name.removesuffix('.json')] = json.loads(asset.read_text(encoding='utf8'))
        if 'masks.npz' in files:
            asset=_inside(path,folder/'masks.npz')
            mask_asset=dict(path=str(asset),sha256=_verified(asset,files['masks.npz']))
        notes = [
            'Native data_to_pixel_affine uses bottom-left Matplotlib display pixels; current source pixels are top-left.',
            'Native masks are isolated amodal artist alpha and ignore other series/panel occlusion; align scope before comparing visible predictions.',
            'Native validation is automated; independent full human GT review is incomplete.',
        ]
    else:
        with closing(_database(path)) as connection:
            if connection.execute('SELECT 1 FROM samples WHERE sample_id=?', (sample_id,)).fetchone() is None:
                raise ValueError('unknown_dataset_sample_id:' + sample_id)
            records = connection.execute(
                'SELECT kind,encoding,payload,uncompressed_bytes,sha256 FROM documents WHERE sample_id=?',
                (sample_id,)).fetchall()
        for record in records:
            if record['kind'] not in DOCUMENT_KINDS or record['encoding'] != 'zlib-json':
                raise ValueError('unsupported_GT_document_encoding_or_kind')
            raw = zlib.decompress(record['payload'])
            if len(raw) != record['uncompressed_bytes'] or hashlib.sha256(raw).hexdigest() != record['sha256']:
                raise ValueError('GT_document_hash_or_size_mismatch:' + record['kind'])
            documents[record['kind']] = json.loads(raw)
            hashes[record['kind']] = record['sha256']
        if 'truth' not in documents or 'eval' not in documents:
            raise ValueError('required_GT_documents_missing')
        notes = ['Original figure2data v2 sidecars require an explicit current-metric adapter.',
                 'Showcase/historical GT supports per-sample evaluation only.']
    return dict(format='f2d-evaluation-targets.v1', usage='post_inference_evaluation_only',
        sample_id=sample_id, role=dataset_role(path, roles), database_path=str(path),
        documents=documents, document_sha256=hashes, mask_asset=mask_asset, adaptation_notes=notes,group=group)
