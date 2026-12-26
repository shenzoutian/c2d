"""Gate coverage and single-count regressions for publication and reporting."""
from copy import deepcopy

import pytest

from scr.route.publication import publish
from scr.route.reporting import _view_components, _view_measurements


def view(branches, *, aggregate=True):
    entry = dict(view_id='v', branches=deepcopy(branches))
    if aggregate:
        entry['measurement'] = dict(status='measured',
            components=[dict(c, branch=b['branch']) for b in branches for c in b['measurement']['components']],
            candidate_count=sum(len(b['measurement']['components']) for b in branches), released_count=0)
    return entry


def branch(name, calibrations=None, components=()):
    return dict(branch=name, status='complete',
                measurement=dict(status='measured', components=list(components), calibrations=dict(calibrations or {})))


def test_components_are_enumerated_once_when_the_view_measurement_aggregates_branches():
    entry = view([branch('mask', {'x': {'status': 'valid'}}, [dict(component_id='a'), dict(component_id='b')])])
    assert [c['component_id'] for c in _view_components(entry)] == ['a', 'b']


def test_components_fall_back_to_branches_without_an_aggregate():
    entry = view([branch('mask', components=[dict(component_id='a')])], aggregate=False)
    assert [c['component_id'] for c in _view_components(entry)] == ['a']
    assert [c['branch'] for c in _view_components(entry)] == ['mask']


def test_calibrations_are_read_from_the_measurement_that_owns_them():
    entry = view([branch('mask', {'x': {'status': 'valid'}})])
    assert _view_measurements(entry) == [b['measurement'] for b in entry['branches']]
    bare = dict(view_id='v', measurement=dict(calibrations={'x': {'status': 'valid'}}))
    assert _view_measurements(bare) == [bare['measurement']]


def test_publish_requires_every_gate_input_and_records_coverage():
    measurement = dict(components=[], calibrations={}, status='measured')
    semantic = dict(chart_type=dict(complete=True), legend=dict(entries=[], series=[], complete=True),
                    coordinate=dict(systems=[], bindings=[], complete=True))
    with pytest.raises(TypeError):
        publish(measurement, semantic, [], scope=None, masks=None, axis_inventory=[])
    with pytest.raises(ValueError, match='frame_gate_requires'):
        publish(measurement, semantic, [], scope=None, masks=None, axis_inventory=None, coordinate_evidence={})
    result = publish(measurement, semantic, [], scope=None, masks=None, axis_inventory=[], coordinate_evidence={})
    assert result['gate_coverage']['scope'] is False and result['gate_coverage']['masks'] is False
    assert result['gate_coverage']['axis_inventory'] is False and result['gate_coverage']['coordinate_evidence'] is False
    assert result['gate_coverage']['not_assessed'] == ['axis_inventory', 'coordinate_evidence', 'masks', 'scope']
    assert result['physical_frame_audit']['assessment'] == 'not_assessed'
