"""Shared calendar-year coverage and station record-length selection."""
import json

import numpy as np

from .paths import ROOT


def load_rules():
    return json.loads((ROOT / 'data/preprocessing.json').read_text())


def select_annual(table, station_key, value_column, rules=None):
    """Apply annual coverage before counting accepted years per station.

    Parameters
    ----------
    table : pandas.DataFrame
        Annual values with year, n_valid_daily, and expected_days columns.
    station_key, value_column : str
        Station identifier and annual response columns.
    rules : dict, optional
        Selection settings; otherwise read data/preprocessing.json.

    Returns
    -------
    accepted, selected : pandas.DataFrame
        All accepted annual blocks and the retained station subset.
    """
    rules = load_rules() if rules is None else rules
    table = table.loc[table.year.between(rules['first_year'],
                                        rules['last_year'])].copy()
    if table.duplicated([station_key, 'year']).any():
        raise ValueError('Duplicate annual station records')
    if not table.n_valid_daily.between(0, table.expected_days).all():
        raise ValueError('Valid-day counts exceed the calendar year')

    table['completeness'] = table.n_valid_daily / table.expected_days
    percent = round(100 * rules['minimum_valid_day_fraction'])
    good = (np.isfinite(table[value_column]) & table.n_valid_daily.gt(0)
            & (100 * table.n_valid_daily >= percent * table.expected_days))
    accepted = table.loc[good].copy()
    lengths = accepted.groupby(station_key).year.nunique()
    retained = lengths.index[lengths.ge(rules['minimum_accepted_years'])]
    selected = accepted.loc[accepted[station_key].isin(retained)].copy()

    return accepted, selected
