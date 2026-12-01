"""Keep completed cap failures distinct from incomplete references."""
import pytest

from paper_support.scripts.build_fresh_assets import check_reference_completion


def test_complete_failed_cap_is_reportable():
    summary = dict(complete=True, diagnostic_screen_passed=False,
        stopping_reason='sampling_cap_reached', samples_per_chain=20000,
        maximum_samples=20000)
    assert check_reference_completion(summary) is False


@pytest.mark.parametrize('complete, count', [(False, 20000), (True, 19000)])
def test_incomplete_reference_remains_an_error(complete, count):
    summary = dict(complete=complete, diagnostic_screen_passed=False,
        stopping_reason='sampling_cap_reached', samples_per_chain=count,
        maximum_samples=20000)
    with pytest.raises(ValueError):
        check_reference_completion(summary)


def test_passing_reference_remains_qualified():
    assert check_reference_completion(dict(complete=True,
        diagnostic_screen_passed=True)) is True
