import warnings

import numpy as np
import pandas as pd
import pytest

from inspections import config, prepare
from inspections.rank import main, priority_list, read_due


@pytest.fixture(scope='module')
def ranked(tables):
    return priority_list('2024-06', tables)


def test_list_is_ranked_by_score(tables, ranked):
    v = tables['visits']
    due = v[(v.month == '2024-06') & v.opener].licenseno
    assert sorted(ranked.licenseno) == sorted(due)
    assert list(ranked['rank']) == list(range(1, len(ranked) + 1))
    assert ranked.risk_score.is_monotonic_decreasing and ranked.risk_score.between(0, 1).all()
    assert {'last_routine_priority_violation', 'last_inspection_comments', 'days_since_last_visit'} <= set(ranked.columns)


def test_explicit_due_list(tables):
    with pytest.warns(UserWarning, match=r'1 of 3 .*no history: L999'):     # L999 has no history: warned, still ranked
        out = priority_list('2025-03', tables, due=['L001', 'L005', ' L999 ', 'L001'])
    assert set(out.licenseno) == {'L001', 'L005', 'L999'}
    assert out.set_index('licenseno').loc['L999', 'last_inspection_comments'] == ''


def test_nothing_from_the_month_or_later_is_used(tables, ranked):
    """Changing every visit from the planned month on must not change the list."""
    v = tables['visits'].copy()
    later = v.visit_ts.dt.tz_localize(None) >= pd.Timestamp('2024-06-01')
    v.loc[later, ['hit', 'n_severe']] = [True, 5]
    v.loc[later, 'role'] = 'fail'
    altered = dict(tables, visits=v)
    out = priority_list('2024-06', altered)
    pd.testing.assert_frame_equal(out, ranked)


def test_text_option_runs(tables):
    out = priority_list('2024-06', tables, with_text=True)
    assert len(out) > 0 and out.risk_score.is_monotonic_decreasing


def test_month_without_visits_needs_a_due_list(tables):
    with pytest.raises(ValueError, match='--due'), pytest.warns(UserWarning, match='stale'):
        priority_list('2030-01', tables)


@pytest.mark.parametrize('month', ['2024-6', '2024-13', 'June 2024', '2024-06-01', ''])
def test_malformed_month_is_refused(tables, month):
    with pytest.raises(ValueError, match='YYYY-MM'):
        priority_list(month, tables)


def test_month_before_any_labels_is_refused(tables):
    with pytest.raises(ValueError, match='no labelled routine visits'):
        priority_list('2019-06', tables, due=['L001'])


def test_empty_due_list_is_refused(tables):
    with pytest.raises(ValueError, match='no license numbers'):
        priority_list('2024-06', tables, due=['', ' '])


def test_stale_snapshot_warns(tables):
    latest = tables['visits'].visit_ts.max()
    month = (latest + pd.Timedelta(days=120)).strftime('%Y-%m')
    with pytest.warns(UserWarning, match='stale'):
        out = priority_list(month, tables, due=['L001', 'L002'])
    assert len(out) == 2


def test_recent_month_does_not_warn(tables):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        priority_list('2024-06', tables)


def test_read_due(tmp_path):
    good = tmp_path / 'due.csv'
    good.write_text('LicenseNo,name\n 001 ,a\n,b\n001,c\n002,d\n')
    assert read_due(good).tolist() == ['001', '002']                   # header case, spaces, blanks, duplicates, leading zeros
    for content, message in [('license,name\n1,a\n', 'no licenseno column'), ('licenseno\n', 'no license numbers'),
                             ('', 'is empty')]:
        bad = tmp_path / 'bad.csv'
        bad.write_text(content)
        with pytest.raises(ValueError, match=message):
            read_due(bad)
    with pytest.raises(FileNotFoundError, match='due list not found'):
        read_due(tmp_path / 'missing.csv')


def test_missing_tables_point_to_prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PROCESSED', tmp_path)
    with pytest.raises(FileNotFoundError, match='inspections.prepare'):
        prepare.load_processed(('visits',))


def test_cli_reports_errors_without_a_traceback(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['rank', '--month', '2026/12'])
    with pytest.raises(SystemExit) as exit_:
        main()
    assert exit_.value.code == 2 and 'month must be YYYY-MM' in capsys.readouterr().err
