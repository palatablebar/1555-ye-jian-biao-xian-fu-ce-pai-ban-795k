from dataclasses import replace
import pytest
from linebeads.night_accuracy.service import check_point, prepare_verification, performance, ranked_error, boundary_diagnostics


def test_no_outcome_gets_undefined_metrics(prediction):
    # TRAP-43
    row = replace(prediction,outcome=None)
    stats = performance([check_point(row,prepare_verification([]))])
    assert (stats.status,stats.count,stats.mae,stats.error) == ('NO_MATURE_RESULT',0,None,None)


def test_empty_calibration_requires_review(prediction):
    # TRAP-44
    checked = check_point(prediction,prepare_verification([]))
    assert checked.uncertain and checked.upper is None


def test_conformal_finite_sample_quantile_is_conservative():
    assert ranked_error([1,2,3,4,5],.8) == 5
    assert ranked_error([1,2,3,4,5],.4) == 3
    with pytest.raises(ValueError,match='比例'):
        ranked_error([1],1)


def test_interval_stretches_toward_observed_misses(prediction):
    source = replace(prediction,score=8.,outcome=12.,observed=True)
    checked = check_point(source,prepare_verification([source]))
    assert checked.lower == 8. and checked.upper == 12.


def test_censored_target_does_not_fit_error_band(prediction):
    point = replace(prediction,observed=False,outcome=0.)
    assert prepare_verification([point]).size == 0


def test_interval_is_exact_when_residual_vanishes(prediction):
    anchor = replace(prediction,outcome=prediction.score,observed=True)
    check = check_point(anchor,prepare_verification([anchor],coverage=.8))
    assert check.lower == check.upper == check.estimate


def test_cutoff_slices_separate_underrun_and_overrun(prediction):
    checks = [check_point(replace(prediction,score=score,outcome=outcome,observed=True),prepare_verification([]))
              for score,outcome in [(2.0,4.0),(3.0,2.0),(4.0,4.0)]]
    stats = boundary_diagnostics(checks,3)
    assert (stats['实绩超线'],stats['估计超线'],stats['额外复测'],stats['漏查']) == (2,2,1,1)


def test_zone_interval_uses_only_its_own_calibration(prediction):
    # Two zones with very different residual spread: each zone must use its own band.
    wide = [replace(prediction,key=f'w{i}',cohort='宽区',score=10.,outcome=10.+i*4,observed=True) for i in range(4)]
    tight = [replace(prediction,key=f't{i}',cohort='紧区',score=10.,outcome=10.+i*.2,observed=True) for i in range(4)]
    bounds = prepare_verification(wide+tight)
    wide_check = check_point(replace(prediction,cohort='宽区',score=10.),bounds)
    tight_check = check_point(replace(prediction,cohort='紧区',score=10.),bounds)
    assert wide_check.upper - wide_check.lower > tight_check.upper - tight_check.lower
    assert wide_check.zone_calibrated and tight_check.zone_calibrated


def test_zone_without_its_own_calibration_is_marked_uncalibrated(prediction):
    source = replace(prediction,key='s1',cohort='有区',score=10.,outcome=12.,observed=True)
    bounds = prepare_verification([source])
    unseen = check_point(replace(prediction,key='s2',cohort='新临时区',score=10.),bounds)
    assert not unseen.zone_calibrated
    # It still carries the pooled interval but is flagged for review.
    assert unseen.lower is not None and unseen.upper is not None


def test_sparse_calibration_has_no_zone_bands(prediction):
    bounds = prepare_verification([])
    assert bounds.zones == ()
