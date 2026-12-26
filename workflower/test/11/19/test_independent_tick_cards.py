from copy import deepcopy

from scr.route.tick_recheck import recheck_slots, apply_readings
from scr.route.contracts.semantic import TickAudit


def shifted():
    labels = ['7.5', '5.0', '2.5', '0.0', '−2.5', '−5.0', '−7.5']
    slots = [dict(position=10., status='extra', text='nan', source_index=None)]
    slots += [dict(position=20.+i*10, status='anchor', text=t, source_index=i) for i,t in enumerate(labels[:-1])]
    return dict(scale_type='linear'), dict(status='reviewed', original_labels=labels, slots=slots, missing_source_indices=[])

def cards(a, b, c):
    return {key:dict(text=value, confidence='high' if value is not None else 'low')
            for key,value in zip('ABC',(a,b,c))}


def test_route_only_independently_read_slots_preserving_first_pass():
    axis, audit = shifted()
    original = deepcopy(audit)
    slots, shift = recheck_slots(axis, audit)
    assert slots == [6, 1, 4] and shift == 1
    result, decision = apply_readings(audit, slots, shift, cards('-7.5','5',None))
    TickAudit.model_validate(result)
    assert audit == original and decision == 'independently_confirmed_shift'
    assert [(s['position'],s['source_index']) for s in result['slots'] if s['status']=='anchor'] == [(20.,1),(70.,6)]
    assert all(s['text'] == 'nan' for s in result['slots'] if s['status']!='anchor')


def test_disagreeing_or_insufficient_local_observations_preserve_audit():
    axis, audit = shifted()
    ids, shift = recheck_slots(axis, audit)
    for text in (cards('−5.0','7.5','0.0'),cards('−7.5','5.0','0.0'),cards('−7.5',None,None),
                 {**cards('−7.5','5.0',None),'B':dict(text='5.0',confidence='low')}):
        result, _ = apply_readings(audit, ids, shift, text)
        assert result == audit


def test_other_axes_and_irregular_edge_are_not_sent_for_independent_reading():
    axis, audit = shifted()
    assert recheck_slots({'scale_type':'categorical'}, audit) is None
    audit['slots'][0]['position'] = 18.5
    assert recheck_slots(axis, audit) is None
    audit['slots'] = audit['slots'][1:]
    assert recheck_slots(axis, audit) is None
