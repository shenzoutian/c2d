"""Single-authority contract guards: one list per shared vocabulary."""
from scr.route.contracts import masks, status


def test_measurement_mask_keys_correspond_to_index_mask_keys():
    assert len(masks.INDEX_CHILD_KEYS) == len(masks.MEASUREMENT_CHILD_KEYS)
    index_child = {'geometry_mask': 'g', 'visible_mask': 'v', 'end_a_mask': 'b', 'end_b_mask': 'd'}
    measurement_child = {'mask_key': 'g', 'visible_mask_key': 'v', 'end_a_mask_key': 'b', 'end_b_mask_key': 'd'}
    # Same four roles, same order, different naming stage: index vs measurement.
    assert masks.index_mask_keys(index_child) == ['g', 'v', 'b', 'd']
    assert masks.measurement_mask_keys(measurement_child) == ['g', 'v', 'b', 'd']
    assert masks.index_mask_keys({'geometry_mask': 'g'}) == ['g']
    assert masks.measurement_mask_keys({'width': 1}) == []


def test_status_vocabulary_is_the_only_one():
    assert status.TERMINAL == ('complete', 'partial', 'held', 'failed', 'interrupted')
    import run
    assert run.TERMINAL_STATUSES == set(status.TERMINAL)


def test_index_validation_rejects_a_broken_child_role():
    index = dict(format=masks.FORMAT, shape=[10, 10], children_status='computed',
                 axis_tick=dict(status='not_computed', semantics=masks.AXIS_SEMANTICS, shape=[10, 10]),
                 entries=[dict(entry_id='e', symbol_mask='s')],
                 parents=[dict(parent_id='p', entry_id='e', kind='bar',
                               children=[dict(child_id='c', geometry_mask='g', visible_mask='v')])])
    import pytest
    with pytest.raises(ValueError, match='end_a_mask'):
        masks.validate_masks(index)
    index['parents'][0]['children'][0].update(end_a_mask='b', end_b_mask='d')
    assert masks.validate_masks(index) is index
    index['parents'][0]['kind'] = 'pie'
    with pytest.raises(ValueError, match='Unsupported predicted instance kind'):
        masks.validate_masks(index)
