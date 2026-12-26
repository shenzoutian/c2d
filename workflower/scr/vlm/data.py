"""Annotation import for the released VLM contract and explicit leakage checks."""
import json
from collections import Counter
from pathlib import Path

from scr.route.contracts.digest import sha256_file
from .messages import TASKS, build_messages, verify_contract
from .training import serialize_with_spans
from copy import deepcopy


def file_hash(path):
    return sha256_file(path)


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def prepare_annotations(source, destination, *, holdout):
    """Import independently reviewed labels for the current contract.

    The supplied holdout index records source IDs, hashes and template groups.
    Every crop must carry an actual materialized view + mask/transform provenance.
    Source/document/template groups may not cross splits. No automatic test split
    is carved out of the established benchmark or showcase.
    """
    contract = verify_contract()
    rows, seen, groups, names = [], set(), {}, {}
    counts, contexts = Counter(), Counter()
    blocked_ids = set(holdout['source_ids'])
    blocked_hashes = set(holdout['image_sha256'])
    blocked_groups = set(holdout.get('template_groups', []))
    for row in read_jsonl(source):
        row=deepcopy(row)
        required = {'task','image','images_id','image_son_id','response','context',
                    'source_id','source_image','source_sha256','split','group_keys','context_kind','review'}
        if not required.issubset(row):
            raise ValueError('missing annotation metadata: '+str(sorted(required-set(row))))
        if row['split'] not in {'train','val'}:
            raise ValueError('preparation accepts only train/val; final test remains separate')
        if Path(row['source_image']).name != row['images_id'] or file_hash(row['source_image']) != row['source_sha256']:
            raise ValueError('source basename/hash mismatch')
        if row['source_id'] in blocked_ids or row['source_sha256'] in blocked_hashes:
            raise ValueError('benchmark/showcase leakage: '+row['source_id'])
        if set(row['group_keys']) & blocked_groups:
            raise ValueError('held-out template leakage')
        if not row['group_keys'] or not row['review'].get('visible_content_verified'):
            raise ValueError('source grouping and post-crop visibility review are required')
        if not row['review'].get('raw_text_verified'):
            raise ValueError('raw transcription must be reviewed, not copied from parsed values/renderer markup')
        if row['context_kind'] not in {'gt','predicted','controlled_corruption'}:
            raise ValueError('unknown context provenance')
        if row['context_kind'] != 'gt' and not row['review'].get('answerable_given_context'):
            raise ValueError('predicted/corrupt context requires target answerability review')
        if row['image_son_id'] is not None:
            view = row.get('view')
            if not view or not {'source_box_px','crop_to_source','excluded_mask_path',
                               'physical_view_revision','image_sha256'}.issubset(view):
                raise ValueError('child requires actual crop/exclusion/revision provenance')
            if file_hash(row['image']) != view['image_sha256']:
                raise ValueError('child image hash drift')
        elif file_hash(row['image']) != row['source_sha256']:
            raise ValueError('uncut original must be the actual source bytes')
        old = names.setdefault(row['images_id'], row['source_sha256'])
        if old != row['source_sha256']:
            raise ValueError('same images_id with different source bytes')
        # Every source and identical decoded/encoded image must be split together.
        for key in ['source:'+row['source_id'], 'hash:'+row['source_sha256'],
                    'view_hash:'+file_hash(row['image']), *row['group_keys']]:
            previous = groups.setdefault(key, row['split'])
            if previous != row['split']:
                raise ValueError('cross-split source/document/template leakage: '+key)
        key = (row['source_id'],row['image_son_id'],row['task'],row['context_kind'])
        if key in seen:
            raise ValueError('duplicate annotation task/variant')
        seen.add(key)
        build_messages(row['task'], row['image'], images_id=row['images_id'],
            image_son_id=row['image_son_id'], context=row['context'], response=row['response'])
        _, spans = serialize_with_spans(row['response'])
        for phrase in row.get('phrase_masks', []):
            if phrase['field_path'] not in spans or not phrase.get('object_id'):
                raise ValueError('phrase mask requires an existing scalar field path and physical object')
            if any(k in phrase['field_path'].split('/') for k in
                   ('schema_version','images_id','image_son_id','series_id','component_id','subseries_id','entry_id',
                    'axis_id','coordinate_id','binding','bindings','image_range','parent_image_son_id')):
                raise ValueError('IDs/control fields/geometry must not acquire fabricated phrase masks')
            if not phrase.get('transform_verified') or not phrase.get('mask_sha256'):
                raise ValueError('phrase mask transform/hash not verified')
            if file_hash(phrase['mask']) != phrase['mask_sha256']:
                raise ValueError('phrase mask hash drift')
        counts[(row['split'],row['task'])] += 1
        contexts[row['context_kind']] += 1
        rows.append(row)
    # Do not accept a corpus with one of the declared global observation task families absent.
    for split in ('train','val'):
        if any(not counts[(split,task)] for task in TASKS):
            raise ValueError('all declared global observation tasks must be represented in each split')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for split in ('train','val'):
        (destination/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'
            for r in rows if r['split']==split))
    result = dict(status='annotations_validated_not_training_authorized',
        source_sha256=file_hash(source), contract=contract, holdout=holdout,
        counts={f'{s}/{t}':n for (s,t),n in counts.items()},context_variants=dict(contexts),
        files={s+'.jsonl':file_hash(destination/(s+'.jsonl')) for s in ('train','val')},
        engineering_gates={'real_processor_alignment':False,'real_model_gradient':False,
            'memory_smoke':False,'real_model_save_reload':False,'smam_adaptation':False},
        train_ready=False)
    (destination/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result
