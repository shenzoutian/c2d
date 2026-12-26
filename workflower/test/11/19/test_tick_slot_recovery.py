"""Physical tick/value reads retain slot identity across independent label inventories."""
from copy import deepcopy
import json

from PIL import Image

from scr.vlm.client import VLMHTTPClient
from scr.vlm.runtime import VLMRuntime, review_tick_slots


def review(labels, claims, *, missing=(), categorical=False):
    raw = dict(slots={f'slot_{i}': claim for i, claim in enumerate(claims)},
               missing_source_indices=list(missing), category_unit=categorical)
    before = deepcopy(raw)
    audit, unit, receipt = review_tick_slots(raw, dict(tick_labels=labels, scale_type='categorical' if categorical else 'linear'),
                                             list(range(len(claims))), allow_category_unit=categorical)
    assert receipt['raw_response'] == raw == before
    assert unit is categorical
    return [slot['text'] for slot in audit['slots']], receipt, audit


def numeric(text, confidence='high'):
    return dict(status='anchor', text=text, confidence=confidence)


def test_numeric_same_value_on_neighboring_slots_preserves_observations_for_ranked_selection():
    labels = ['0.0','0.2','0.4','0.6','0.8','1.0']
    claims = [numeric(labels[i]) for i in [0,1,3,3,4,5]]
    claims[3]['confidence'] = 'medium'
    texts, receipt, audit = review(labels, claims)
    assert texts == ['0.0','0.2','0.6','0.6','0.8','1.0']
    assert receipt['discarded_slots'] == {}
    assert receipt['unlinked_original_indices'] == {'slot_2':'duplicate_numeric_reading','slot_3':'duplicate_numeric_reading'}
    assert [s['source_index'] for s in audit['slots']] == [0,1,None,None,4,5]
    assert [s['confidence'] for s in audit['slots'][2:4]] == ['high','medium']


def test_crossed_category_bindings_and_unusable_indices_do_not_move_other_slots():
    labels = ['A','B','C','D','E','F','G','H','I']
    claims = [dict(status='anchor', text=t, source_index=i) for t,i in
              [('A',0),('C',2),('B',1),('D',3),('E',None),('F',22),('wrong',6),('H',7),('I',8)]]
    texts, receipt, audit = review(labels, claims, missing=[4,7,22,4], categorical=True)
    assert texts == ['A','nan','nan','D','nan','nan','nan','nan','I']
    assert set(receipt['discarded_slots']) == {'slot_1','slot_2','slot_4','slot_5','slot_6','slot_7'}
    assert receipt['discarded_slots']['slot_7'] == ['source_declared_both_missing_and_anchored']
    assert audit['missing_source_indices'] == [4]


def test_visible_numbers_take_precedence_over_missing_and_incorrect_global_list():
    texts, receipt, audit = review(['200','400','600','800','1000',None],
                                  [numeric('600'),numeric('1000'),numeric('1200')], missing=[1,2])
    assert texts == ['600','1000','1200']
    assert audit['missing_source_indices'] == [1]
    assert receipt['conflicting_missing_source_indices'] == [2]
    assert [s['source_index'] for s in audit['slots']] == [2,4,None]
    assert receipt['numeric_corrections']['slot_2']['reason'] == 'visible_value_absent_from_original'


def test_crossed_or_ambiguous_original_labels_drop_only_the_numeric_provenance():
    labels = ['1','0','2','2.0','3']
    claims = [numeric('0'),numeric('1'),numeric('2'),dict(numeric('3'),source_index=1000)]
    texts, receipt, audit = review(labels, claims)
    assert texts == ['0','1','2','3']
    assert [s['source_index'] for s in audit['slots']] == [None,None,None,4]
    assert receipt['unlinked_original_indices'] == dict(slot_0='crossed_original_reading_order',
        slot_1='crossed_original_reading_order',slot_2='multiple_matching_original_labels')


def test_low_missing_or_invalid_confidence_and_unreadable_value_never_become_anchors():
    claims = [numeric('-3', 'medium'), numeric('-2','low'), dict(status='anchor',text='-1'),
              numeric('0','certain'), numeric('?'), numeric('1')]
    texts, receipt, audit = review([], claims)
    assert texts == ['-3','nan','nan','nan','nan','1']
    assert [s['confidence'] for s in audit['slots']] == ['medium','low',None,None,'high','high']
    assert receipt['discarded_slots'] == dict(slot_1=['low_pair_confidence'],slot_2=['missing_or_invalid_pair_confidence'],
        slot_3=['missing_or_invalid_pair_confidence'],slot_4=['unreadable_numeric_anchor'])


def test_http_missing_slot_retains_correct_physical_ids_and_wire_diagnostic(tmp_path,monkeypatch):
    source = tmp_path / 'source.png'
    Image.new('RGB',(64,64),'white').save(source)
    payload = dict(slots=dict(slot_0=numeric('6'),slot_2=numeric('2','medium')),
                   missing_source_indices=[],category_unit=False)

    class Response:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(payload)))])

    monkeypatch.setattr('scr.vlm.client.requests.post',lambda *a,**kw:Response())
    client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    runtime=VLMRuntime(client,model='mock')
    axis=dict(dimension='y',side='left',tick_labels=['6','4','2'],scale_type='linear')
    audit,_,receipt=runtime.audit_ticks(source,source,source,axis,[10.,25.,40.],allow_category_unit=False)
    assert [(slot['position'],slot['text']) for slot in audit['slots']]==[(10.,'6'),(25.,'nan'),(40.,'2')]
    assert receipt['discarded_slots']=={'slot_1':['absent_or_malformed_slot']}
    trace=client.response_traces[-1]
    schema=trace['request_payload_without_image']['response_format']['json_schema']['schema']
    assert list(schema['properties'])==['slots','missing_source_indices','category_unit']
    slot=schema['properties']['slots']['properties']['slot_0']
    assert list(slot['properties'])==['status','text','confidence']
    assert set(slot['required'])=={'text','status','confidence'}
    assert trace['status']=='accepted' and trace['decoder_conformance']=='not_wire_schema_valid'
    assert json.loads(trace['raw_text'])==payload


def test_large_tick_response_schema_generates_in_physical_screen_order():
    from scr.vlm.serialization import ordered_schema
    keys = [f'slot_{i}' for i in range(23)]
    properties = {key: dict(type='string') for key in reversed(keys)}
    assert list(ordered_schema(dict(type='object',properties=properties))['properties']) == keys
