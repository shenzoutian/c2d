"""Oracle evaluation tests, never presented as real model quality."""
import pytest

from scr.metric.end_to_end import _calibration_quality


def fixture(*, slope=-.01, intercept=1.7, status='valid'):
    oracle=dict(image=dict(height=200),panels=[dict(region_id='g',
        axis_scales=dict(x='linear',y='linear'),axis_categories=dict(x=None,y=None),
        axis_limits=dict(x=[0,1],y=[0,1]),
        data_to_pixel_affine=[[100,0,10],[0,100,20],[0,0,1]])])
    # y_source = 200 - (100*y+20); crop begins at source y=10.
    prediction=dict(views=[dict(view_id='v',view=dict(crop_to_source=[[1,0,3],[0,1,10],[0,0,1]]),
        measurement=dict(calibrations=dict(y=dict(status=status,kind='linear',slope=slope,intercept=intercept,
            raw=dict(dimension='y',side='left')))))])
    matches=[dict(predicted_view_id='v',target_region_id='g')]
    return prediction,oracle,matches


def test_inverts_bottom_left_and_crop_translation():
    result=_calibration_quality(*fixture())
    assert result['target_linear_numeric_axes']==2
    assert result['assessed_fraction_all_GT']==.5
    axis=result['axes'][0]
    assert axis['direction_correct'] and axis['within_one_percent']
    assert axis['rmse_fraction_axis_range']==pytest.approx(0,abs=1e-12)


def test_detects_self_consistent_but_reversed_values():
    result=_calibration_quality(*fixture(slope=.01,intercept=-.7))
    axis=result['axes'][0]
    assert not axis['direction_correct'] and not axis['within_one_percent']
    assert axis['max_abs_fraction_axis_range']==pytest.approx(1)


def test_held_axes_are_not_given_zero_error_and_keep_gt_denominator():
    result=_calibration_quality(*fixture(status='held'))
    assert result['assessed_axes']==0 and result['target_linear_numeric_axes']==2
    assert result['mean_axis_rmse_fraction_range'] is None


def test_no_detections_still_retains_all_target_axes():
    _,oracle,_=fixture()
    result=_calibration_quality(dict(views=[]),oracle,[])
    assert result['target_linear_numeric_axes']==2 and result['assessed_axes']==0


def test_letterbox_inverse_scale_and_translation():
    prediction,oracle,matches=fixture(slope=-.005,intercept=1.7)
    prediction['views'][0]['view']['crop_to_source']=[[.5,0,3],[0,.5,10],[0,0,1]]
    axis=_calibration_quality(prediction,oracle,matches)['axes'][0]
    assert axis['direction_correct']
    assert axis['rmse_fraction_axis_range']==pytest.approx(0,abs=1e-12)
