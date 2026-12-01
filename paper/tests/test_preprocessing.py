"""Check calendar coverage and selection before counting station years."""
import pandas as pd
import pytest

from package._shared.preprocessing import select_annual
import data.scripts.prepare_annual_maxima as preparation


def selection_rules(minimum_years=1):
    return dict(first_year=1996, last_year=2025,
                minimum_valid_day_fraction=.7,
                minimum_accepted_years=minimum_years)


def test_calendar_coverage_boundaries():
    table = pd.DataFrame(dict(station=['A', 'B', 'C', 'D'],
        year=[2023, 2023, 2024, 2024], value=[1., 2., 3., 4.],
        n_valid_daily=[255, 256, 256, 257],
        expected_days=[365, 365, 366, 366]))
    _, selected = select_annual(table, 'station', 'value', selection_rules())

    assert selected.station.tolist() == ['B', 'D']


def test_count_years_after_coverage_filter():
    table = pd.DataFrame(dict(station=['A'] * 10 + ['B'] * 10,
        year=list(range(2000, 2010)) * 2, value=[1.] * 20,
        n_valid_daily=[300] * 9 + [200] + [300] * 10,
        expected_days=[366, 365, 365, 365, 366, 365, 365, 365, 366, 365] * 2))
    accepted, selected = select_annual(table, 'station', 'value',
                                      selection_rules(10))

    assert len(accepted) == 19
    assert set(selected.station) == {'B'}
    assert len(selected) == 10


def test_missing_years_do_not_count_at_zero_threshold():
    table = pd.DataFrame(dict(station=['A', 'A'], year=[2023, 2024],
        value=[1., float('nan')], n_valid_daily=[1, 0],
        expected_days=[365, 366]))
    rules = selection_rules(2)
    rules['minimum_valid_day_fraction'] = 0
    accepted, selected = select_annual(table, 'station', 'value', rules)

    assert len(accepted) == 1
    assert selected.empty


def test_duplicate_station_years_are_rejected():
    table = pd.DataFrame(dict(station=['A', 'A'], year=[2023, 2023],
        value=[1., 2.], n_valid_daily=[300, 300], expected_days=[365, 365]))
    with pytest.raises(ValueError, match='Duplicate annual'):
        select_annual(table, 'station', 'value', selection_rules())


def test_uk_daily_quality_and_duplicate_dates(tmp_path, monkeypatch):
    monkeypatch.setattr(preparation, 'ROOT', tmp_path)
    folder = tmp_path / 'county/00001_station/qc-version-1'
    folder.mkdir(parents=True)
    path = folder / 'observations_qcv-1_2024.csv'
    lines = ['data', 'ob_date,src_id,ob_day_cnt,prcp_amt,prcp_amt_q',
             '2024-01-01,1,1,2.5,0', '2024-01-01,1,1,7.5,256',
             '2024-01-02,1,2,99,0', '2024-01-03,1,1,-1,0',
             '2024-01-04,1,1,,0', '2024-01-05,1,1,7.5,0', 'end data']
    path.write_text('\n'.join(lines) + '\n')
    annual = preparation.uk_file(path)

    assert annual['n_valid_daily'] == 2
    assert annual['n_duplicate_daily_records'] == 1
    assert annual['n_non_daily_records'] == 1
    assert annual['n_invalid_daily_records'] == 2
    assert annual['annual_max_rainfall_mm'] == 7.5
    assert annual['max_date'] == '2024-01-01'
    assert annual['max_prcp_amt_q'] == '256'
    assert annual['expected_days'] == 366
