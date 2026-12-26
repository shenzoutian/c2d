"""Conservative geometry gates introduced by the authoritative child path."""
import numpy as np
from scr.route.legend_binding import symbol_preflight
from scr.cv_measure.api import endpoint_orientation
from scr.cv_measure.geometry.curve import extract_curve_trace


def test_separated_substantial_symbol_rows_are_ambiguous_without_pixel_edits():
    mask=np.zeros((80,100),np.uint8);mask[20:25,10:35]=255;mask[42:49,10:35]=255
    original=mask.copy()
    assert symbol_preflight(mask)=='symbol_multiple_separated_rows'
    assert np.array_equal(mask,original)


def test_horizontal_dashes_and_aligned_line_marker_are_one_symbol_row():
    mask=np.zeros((80,100),np.uint8);mask[30:32,10:18]=255;mask[30:32,22:30]=255;mask[27:36,35:43]=255
    assert symbol_preflight(mask) is None


def test_bar_direction_uses_endpoint_roles_and_preserves_uncertainty():
    assert endpoint_orientation([10.,20.],[50.,20.])['orientation']=='horizontal'
    assert endpoint_orientation([10.,50.],[10.,20.])['orientation']=='vertical'
    assert endpoint_orientation([10.,10.],[11.,11.])['orientation']=='unknown'
    assert endpoint_orientation(None,[10.,10.])['reason']=='missing_endpoint_mask'


def test_curve_cleanup_recovers_original_fragment_centres_as_isolated_points():
    mask=np.zeros((30,30),np.uint8);mask[3,3]=1;mask[8,8:11]=1;mask[18,18:23]=1
    result=extract_curve_trace(mask,mask.astype(float),target_id='k',series_id='g',
        binding=dict(status='mask_instance_verified',image_source='ISeg',mask_key='k',group_id='g'))
    assert set(result.source_points_px)=={(float(x),float(y)) for y,x in zip(*np.nonzero(mask))}
    assert all(len(s)==1 for s in result.source_segments_px)
    assert sorted(result.quality['raw_component_areas'])==[1,3,5]
    assert result.quality['cleanup_removed_pixel_count']==9
    assert result.quality['review_reasons']==['observed_runs_without_trace']
