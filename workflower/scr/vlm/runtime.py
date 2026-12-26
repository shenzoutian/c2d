"""Non-localizing semantics and independent legend-symbol observation."""
from collections import OrderedDict
from pathlib import Path
from copy import deepcopy
import threading

MAX_SYMBOL_CACHE = 2048

from scr.route.contracts.semantic import TRACE_PREFIX, validate
from .messages import canonical, build_user_text, identity, system_prompt
from .release import load_release


TICK_CONFIDENCE = ('high', 'medium', 'low')
TASK_MAX_TOKENS = {'layout': 256, 'chart_type': 256, 'coordinate': 1024}
TASK_REQUEST_TIMEOUTS = {'layout': 30, 'chart_type': 30, 'coordinate': 45}


def _crossing_references(references):
    """Find physical slots whose proposed original-label indices cross on screen."""
    pairs = list(references.items())
    crossed = set()
    for i, (left, first) in enumerate(pairs):
        for right, second in pairs[i+1:]:
            if first > second:
                crossed.update((left, right))
    return crossed


def review_tick_slots(payload, axis, positions, *, allow_category_unit):
    """Keep the observed value on its physical tick. Original numeric labels provide provenance."""
    from collections import Counter, defaultdict
    from scr.cv_measure.calibration.numeric import number
    from scr.route.contracts.semantic import TickAudit

    raw_slots = payload.get('slots')
    if not isinstance(raw_slots, dict):
        raise ValueError('tick audit requires a map keyed by physical slot ID')
    labels = axis['tick_labels']
    numeric = axis['scale_type'] != 'categorical'
    keys = [f'slot_{i}' for i in range(len(positions))]
    slots = {}
    claimed = {}
    reasons = defaultdict(list)
    raw_missing = payload.get('missing_source_indices')
    missing = {i for i in raw_missing if type(i) is int and 0 <= i < len(labels)} if isinstance(raw_missing,list) else set()
    original_indices = defaultdict(list)
    if numeric:
        for index, label in enumerate(labels):
            value = number(label)
            if value is not None:
                original_indices[value].append(index)
    corrections = {}
    trace_notes = {}
    for key, position in zip(keys, positions):
        raw = raw_slots.get(key)
        slot = dict(position=position, status='uncertain', text='nan', source_index=None)
        slots[key] = slot
        if numeric:
            confidence = raw.get('confidence') if isinstance(raw, dict) else None
            slot['confidence'] = confidence if confidence in TICK_CONFIDENCE else None
        if not isinstance(raw, dict):
            reasons[key].append('absent_or_malformed_slot')
            continue
        status, text = raw.get('status'), raw.get('text')
        if numeric and slot['confidence'] is None:
            reasons[key].append('missing_or_invalid_pair_confidence')
            continue
        if status in ('uncertain', 'extra'):
            if text == 'nan' and (numeric or ('source_index' in raw and raw['source_index'] is None)):
                slot['status'] = status
            else:
                reasons[key].append('ignored_slot_has_inconsistent_fields')
            continue
        if status != 'anchor':
            reasons[key].append('invalid_slot_status')
            continue
        if numeric and slot['confidence'] == 'low':
            reasons[key].append('low_pair_confidence')
            continue
        if not isinstance(text, str) or not text.strip() or text.strip().lower() == 'nan':
            reasons[key].append('unreadable_anchor_text')
            continue
        if numeric:
            value = number(text)
            if value is None:
                reasons[key].append('unreadable_numeric_anchor')
                continue
            matches = original_indices[value]
            if len(matches) == 1:
                claimed[key] = matches[0]
            elif not matches:
                corrections[key] = dict(reason='visible_value_absent_from_original', reviewed_text=text)
            else:
                trace_notes[key] = 'multiple_matching_original_labels'
        else:
            index = raw.get('source_index')
            if 'source_index' not in raw or (index is not None and
                    (type(index) is not int or not 0 <= index < len(labels))):
                reasons[key].append('absent_or_unusable_source_index')
                continue
            if index is not None:
                claimed[key] = index
            if index is None or labels[index] != text:
                reasons[key].append('category_anchor_requires_matching_original')
                continue
        slot.update(status='anchor', text=text)

    counts = Counter(claimed.values())
    for key, index in claimed.items():
        if counts[index] > 1:
            if numeric:
                trace_notes[key] = 'duplicate_numeric_reading'
            else:
                reasons[key].append('duplicate_source_index')
        if index in missing and not numeric:
            reasons[key].append('source_declared_both_missing_and_anchored')
    # Unreliable original indices cannot move or disqualify a direct numeric
    # observation. A category, by contrast, needs an unambiguous source ID.
    candidates = {k: i for k, i in claimed.items() if k not in reasons and k not in trace_notes}
    for key in _crossing_references(candidates):
        if numeric:
            trace_notes[key] = 'crossed_original_reading_order'
        else:
            reasons[key].append('crossed_original_reading_order')
    for key, index in claimed.items():
        if key in reasons:
            slots[key].update(status='uncertain', text='nan')
        elif key not in trace_notes:
            slots[key]['source_index'] = index
    conflict_missing = sorted(missing.intersection(claimed.values()))
    audited = dict(status='reviewed',original_labels=list(labels),slots=list(slots.values()),
                   missing_source_indices=sorted(missing.difference(claimed.values())))
    TickAudit.model_validate(audited)
    unit = not numeric and allow_category_unit and payload.get('category_unit') is True
    receipt = dict(method='direct_numeric_tick_value_v1' if numeric else 'independent_category_tick_slots_v1',
                   raw_response={k:v for k,v in payload.items() if k not in ('status','provenance')},
                   discarded_slots=dict(reasons), numeric_corrections=corrections,
                   unlinked_original_indices=trace_notes, conflicting_missing_source_indices=conflict_missing,
                   unknown_slot_ids=sorted(set(raw_slots)-set(keys)),
                   unassigned_source_indices=sorted(set(range(len(labels))) -
                       {slot['source_index'] for slot in slots.values() if slot['source_index'] is not None}))
    return audited, unit, receipt


class VLMRuntime:
    def __init__(self, client, *, model, release=None):
        if not model or client.max_attempts != 1:
            raise ValueError('An explicit model and one attempt per task are required')
        self.client, self.model = client, model
        self.release = release or load_release()
        self.client.release = self.release
        self._symbol_observations = OrderedDict()
        self._symbol_lock = threading.Lock()

    def infer_task(self, task, image, *, images_id, image_son_id=None, context=None):
        ids = identity(images_id, image_son_id)
        def check(payload):
            validate(task, payload, ids)
        result = self.client.complete_json(Path(image), system_prompt=system_prompt(self.release),
            user_prompt=build_user_text(task, images_id=images_id, image_son_id=image_son_id,
                                        context=context, release=self.release),
            model=self.model, response_schema=self.release.schemas[task],
            response_schema_name=TRACE_PREFIX+'_'+task, response_validator=check,
            training_message_format=True, request_context={**ids, **(context or {})},
            max_tokens=TASK_MAX_TOKENS.get(task, 2048),
            request_timeout=TASK_REQUEST_TIMEOUTS.get(task, 90))
        if result.get('status') != 'ok':
            raise ValueError(f'{task} inference failed: {result.get("error", result)}')
        payload = {k:v for k,v in result.items() if k not in {'status','provenance'}}
        check(payload)
        return payload

    def audit_ticks(self, source, marked, crops, axis, positions, *, allow_category_unit):
        """Review each physical slot by its immutable ID on a registered image pair."""
        keys = [f'slot_{i}' for i in range(len(positions))]
        numeric = axis['scale_type'] != 'categorical'
        properties = dict(status=dict(enum=['anchor','extra','uncertain']), text=dict(type='string', minLength=1))
        if numeric:
            properties['confidence'] = dict(enum=list(TICK_CONFIDENCE))
        else:
            properties['source_index'] = dict(type=['integer','null'])
        slot = dict(type='object', additionalProperties=False, properties=properties, required=list(properties))
        schema = dict(type='object', additionalProperties=False,
            properties=dict(slots=dict(type='object', properties={k:slot for k in keys}, required=keys,
                                       additionalProperties=False),
                            missing_source_indices=dict(type='array',items=dict(type='integer')),
                            category_unit=dict(type='boolean') if allow_category_unit else dict(const=False)),
            required=['slots','missing_source_indices','category_unit'])
        context = dict(dimension=axis['dimension'], side=axis['side'], scale_type=axis['scale_type'],
                       positions=positions, original_labels=axis['tick_labels'], allow_category_unit=allow_category_unit)
        def checked(payload):
            return review_tick_slots(payload,axis,positions,allow_category_unit=allow_category_unit)
        max_tok = min(2048, max(512, 96 * len(positions) + 256))
        result = self.client.complete_json(source, additional_image_paths=[marked,crops],
            image_roles=['original_rgb','axis_tick_review','axis_tick_slot_crops'], image_canvas_groups=[0,0,1],
            system_prompt=system_prompt(self.release), user_prompt=self.release.prompts['tick_numeric' if numeric else 'tick_audit']+'\n'+canonical(context),
            model=self.model,response_schema=schema,response_schema_name='tick_audit',
            response_validator=checked, training_message_format=True, request_context=context,
            max_tokens=max_tok, request_timeout=75)
        if result.get('status') != 'ok':
            raise ValueError('tick audit failed: '+str(result.get('error')))
        return checked(result)

    def read_tick_cards(self, image):
        reading = dict(type='object', additionalProperties=False, required=['text','confidence'],
                       properties=dict(text=dict(type=['string','null']),confidence=dict(enum=list(TICK_CONFIDENCE))))
        fields = {key: reading for key in ('A','B','C')}
        schema = dict(type='object', properties=fields, required=list(fields), additionalProperties=False)
        def check(payload):
            for key in fields:
                item = payload.get(key)
                if (not isinstance(item,dict) or 'text' not in item or
                        not (item['text'] is None or isinstance(item['text'],str)) or
                        item.get('confidence') not in TICK_CONFIDENCE):
                    raise ValueError('incomplete independent tick readings')
        result = self.client.complete_json(image, system_prompt=system_prompt(self.release),
            user_prompt=self.release.prompts['tick_cards'], model=self.model,
            response_schema=schema, response_schema_name='tick_cards', response_validator=check,
            training_message_format=True, max_tokens=384, request_timeout=30)
        if result.get('status') != 'ok':
            raise ValueError('independent tick reading failed: '+str(result.get('error')))
        return {key: result[key] for key in fields}

    def detect_bar_value_labels(self, image):
        """Check on the full chart whether bars carry explicit printed numeric data labels matching the value axis."""
        schema = dict(
            type='object',
            additionalProperties=False,
            required=['has_bar_value_labels', 'labels_match_value_axis', 'sample_values'],
            properties=dict(
                has_bar_value_labels=dict(type='boolean'),
                labels_match_value_axis=dict(type='boolean'),
                sample_values=dict(type='array', items=dict(type='string'), maxItems=4),
            ),
        )
        prompt = (
            "Inspect the bars in this bar chart carefully.\n"
            "1. has_bar_value_labels: true ONLY if explicit numeric data labels are printed directly on, above, or "
            "beside individual bars themselves (false if numbers appear ONLY on any top/bottom/left/right axis tick "
            "line, legend, title, or as p-values/asterisks/sample-size notes like n=10, p<0.05, *).\n"
            "2. labels_match_value_axis: if has_bar_value_labels is true, answer true ONLY if those printed bar "
            "numbers represent the SAME physical quantity and numeric magnitude as the bar length along the numeric "
            "value axis (or if the chart has no numeric value axis). Answer false if the printed labels represent an "
            "auxiliary/different variable or format than the value axis — for example: percentages (%) printed on a "
            "count/frequency axis, raw gene/sample counts printed on a -log10(P)/score/rate axis, fractions (a/b) "
            "printed on a percentage axis, or percentage-difference annotations printed above pairs of bars.\n"
            "3. sample_values: if has_bar_value_labels is true, list 1 to 3 exact printed labels from the bars; "
            "otherwise return []."
        )
        def check(payload):
            if not isinstance(payload.get('has_bar_value_labels'), bool):
                raise ValueError('missing has_bar_value_labels boolean')
            if not isinstance(payload.get('labels_match_value_axis'), bool):
                raise ValueError('missing labels_match_value_axis boolean')
            vals = payload.get('sample_values')
            if not isinstance(vals, list) or not all(isinstance(v, str) for v in vals):
                raise ValueError('invalid sample_values list')
        result = self.client.complete_json(
            image,
            system_prompt=system_prompt(self.release),
            user_prompt=prompt,
            model=self.model,
            response_schema=schema,
            response_schema_name='bar_label_presence',
            response_validator=check,
            training_message_format=True,
            max_tokens=112,
            request_timeout=30,
        )
        if result.get('status') != 'ok':
            raise ValueError('bar label presence check failed: ' + str(result.get('error')))
        return dict(
            has_bar_value_labels=bool(result['has_bar_value_labels']),
            labels_match_value_axis=bool(result['labels_match_value_axis']),
            sample_values=list(result['sample_values']),
        )

    def read_bar_tip_values(self, image, keys):
        reading = dict(
            type='object',
            additionalProperties=False,
            required=['has_label', 'text', 'confidence'],
            properties=dict(
                has_label=dict(type='boolean'),
                text=dict(type=['string', 'null']),
                confidence=dict(enum=list(TICK_CONFIDENCE)),
            ),
        )
        fields = {key: reading for key in keys}
        schema = dict(type='object', properties=fields, required=list(fields), additionalProperties=False)
        def check(payload):
            for key in fields:
                item = payload.get(key)
                if (not isinstance(item, dict) or not isinstance(item.get('has_label'), bool) or
                        'text' not in item or
                        not (item['text'] is None or isinstance(item['text'], str)) or
                        item.get('confidence') not in TICK_CONFIDENCE):
                    raise ValueError('incomplete bar tip value readings')
        result = self.client.complete_json(
            image,
            system_prompt=system_prompt(self.release),
            user_prompt=self.release.prompts['bar_tip_values'],
            model=self.model,
            response_schema=schema,
            response_schema_name='bar_tip_values',
            response_validator=check,
            training_message_format=True,
            max_tokens=1024,
            request_timeout=45,
        )
        if result.get('status') != 'ok':
            raise ValueError('bar tip reading failed: ' + str(result.get('error')))
        return {key: result[key] for key in fields}

    def observe_legend_symbol(self, *, focus, highlight):
        """Read one predicted legend symbol's adjacent text once per byte input.

        Only the verified native RGB/mask context pair and symbol highlight are
        sent to the model. ISeg hierarchy and semantic candidate IDs never
        enter this observation. Model failures remain explicit, cached receipts;
        invalid local image evidence is rejected before caching or transport.
        """
        from .focus import validate_symbol_focus
        from .highlight import validate_symbol_highlight
        from .symbol import observe_symbol
        sources=focus.get('source_images') if isinstance(focus,dict) else None
        if (not isinstance(sources,list) or len(sources)!=2
                or any(not isinstance(item,dict) or not isinstance(item.get('path'),str) for item in sources)):
            raise ValueError('Legend observation requires original RGB/symbol source receipts')
        validate_symbol_focus(focus,sources[0]['path'],sources[1]['path'])
        validate_symbol_highlight(highlight,focus)
        source_hashes=[item['file_sha256'] for item in sources]
        context_hashes=[item['file_sha256'] for item in focus['images']]
        highlight_hashes=[item['file_sha256'] for item in highlight['images']]
        height,width=focus['source_shape']
        if focus['crop_bbox']==[0,0,width,height]:
            # Keep all native evidence intact, but do not present a full chart
            # as a local legend context. No component is selected or trimmed.
            return dict(error='legend_context_is_full_canvas',
                source_file_sha256s=source_hashes,context_file_sha256s=context_hashes,
                highlight_file_sha256s=highlight_hashes,request_sha256=None,cache_hit=False)
        # File bytes matter: equivalent PNG pixels can differ on the wire.
        key=tuple(source_hashes+context_hashes+highlight_hashes)
        with self._symbol_lock:
            cached=self._symbol_observations.get(key)
            if cached is not None:
                self._symbol_observations.move_to_end(key)
        cache_hit=cached is not None
        if not cache_hit:
            receipt=dict(source_file_sha256s=source_hashes,context_file_sha256s=context_hashes,
                highlight_file_sha256s=highlight_hashes,request_sha256=None)
            trace_start=len(self.client.response_traces)
            try:
                receipt['observation']=observe_symbol(self.client,self.release,self.model,focus,highlight)
            except Exception as exc:
                receipt['error']=f'{type(exc).__name__}: {exc}'
            finally:
                traces=self.client.response_traces[trace_start:]
                if traces:receipt['request_sha256']=traces[-1].get('request_sha256')
            with self._symbol_lock:
                self._symbol_observations[key]=receipt
                self._symbol_observations.move_to_end(key)
                while len(self._symbol_observations) > MAX_SYMBOL_CACHE:
                    self._symbol_observations.popitem(last=False)
                cached=receipt
        receipt=deepcopy(cached)
        receipt['cache_hit']=cache_hit
        return receipt
