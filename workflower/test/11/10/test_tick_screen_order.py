"""Screen ordering at semantic and pixel boundaries, without model claims."""
import pytest
from pydantic import ValidationError
from scr.route.contracts.semantic import Axis
from scr.cv_measure.calibration.numeric import calibrate_axis


def axis(dim='x', order='left_to_right', labels=None):
    return dict(axis_id='a1', dimension=dim, side='bottom' if dim=='x' else 'left',
                title=None,unit_raw=None,scale_type='linear',increasing_towards='right' if dim=='x' else 'up',
                tick_labels_order=order,tick_labels=labels or ['0','5','10'],
                sequence_complete=True,annotations=[])


@pytest.mark.parametrize('dim,order', [('x','right_to_left'),('y','bottom_to_top'),
                                       ('x','top_to_bottom'),('y','left_to_right')])
def test_contract_rejects_noncanonical_order(dim,order):
    with pytest.raises(ValidationError):
        Axis.model_validate(axis(dim,order))


@pytest.mark.parametrize('positions', [[110,60,10],[10,10,110],[10,110,60]])
def test_cv_rejects_unsorted_or_duplicate_pixel_slots(positions):
    result=calibrate_axis(axis(),dict(status='bound',positions=positions))
    assert result['reason']=='tick_positions_not_strictly_increasing'


def test_unreadable_slot_is_not_removed_and_shifted():
    observed=axis(labels=['0',None,'10'])
    Axis.model_validate(observed)
    result=calibrate_axis(observed,dict(status='bound',positions=[10,60,110]))
    assert result['reason']=='unreadable_tick_text'


def test_true_inverted_axis_keeps_screen_order_and_opt_in():
    observed=axis(labels=['10','5','0'])
    observed['increasing_towards']='left'
    Axis.model_validate(observed)
    result=calibrate_axis(observed,dict(status='bound',positions=[10,60,110]),allow_declared_inverted=True)
    assert result['status']=='valid' and result['slope']<0
    assert result['values']==[10,5,0]
