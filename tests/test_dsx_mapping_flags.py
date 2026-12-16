"""Verification evidence cannot be promoted through Python truthiness."""
import pytest

from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.stitching import PixelCalibration


def plan():
    return ScanPlan(Position('0', '0', '21.72'), 1, 1, 1, '0', '0', '0',
                    '1', '1', 64, 64, 'recorded-calibration',
                    stage_to_pixel_matrix=((1., 0.), (0., 1.)))


@pytest.mark.parametrize('value', ['false', 'true', 0, 1, None, [], {}])
def test_non_boolean_verification_is_rejected_at_plan_json_boundary(value):
    data = plan().to_dict()
    data['stage_mapping_verified'] = value
    with pytest.raises(ValueError, match='stage_mapping_verified'):
        ScanPlan.from_dict(data)


@pytest.mark.parametrize('value', ['false', 'true', 0, 1, None, [], {}])
def test_direct_stitching_api_cannot_promote_truthy_verification(value):
    calibration = PixelCalibration(1., 1., 64, 64, 'recorded-calibration',
        stage_to_pixel_matrix=((1., 0.), (0., 1.)), stage_mapping_verified=value)
    with pytest.raises(ValueError, match='stage_mapping_verified'):
        calibration.matrix()


@pytest.mark.parametrize('value', [False, True])
def test_boolean_declaration_roundtrips_without_changing_its_value(value):
    data = plan().to_dict()
    data['stage_mapping_verified'] = value
    result = ScanPlan.from_dict(data)
    assert result.stage_mapping_verified is value
    assert result.to_dict()['stage_mapping_verified'] is value
