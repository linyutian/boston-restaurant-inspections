"""Produce a month's priority list: the routine inspections due that month, highest risk first.

    python -m inspections.rank --month 2026-12 --due due.csv     # licenses the city has due (column: licenseno)
    python -m inspections.rank --month 2026-10                   # replay: the routine visits actually made that month
    python -m inspections.rank --month 2026-12 --due due.csv --with-text

The model is refit on every labelled routine visit from 2020 up to the end of the previous month,
and only data from before the first day of the month is used, as in the evaluation (TECHNICAL.md
§6). By default it is model (b), the simpler option with no detectable loss on the final test;
`--with-text` adds the inspector-comment score (the pre-declared primary model of notebook 05).

The list carries, for each place, the facts an inspector can check: the result of its last routine
inspection and the comments written there, masked for personal data. Scores rank places within the
month; as probabilities they drift with the city-wide rate, so the model is refit each run.

Bad input stops with a specific message: a malformed month, a month with no labelled history
before it, a due list without a `licenseno` column or with no license numbers, or missing processed
tables. Two cases only warn, because the list is still usable: license numbers with no inspection
history in a given due list (they are ranked on missing-value defaults), and a month well past the latest visit in the
data (the snapshot is stale; refresh it with `download` and `prepare`).
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from inspections import config, features, models, prepare, text

LABEL_START = config.TRAIN_START
STALE_DAYS = 45            # warn if the month starts this long after the latest visit in the data
REFRESH = 'python -m inspections.download --only inspections && python -m inspections.prepare'


def month_start(month):
    """t0 for a 'YYYY-MM' month; a clear ValueError for anything else."""
    if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', str(month)):
        raise ValueError(f"month must be YYYY-MM, e.g. 2026-12 (got {month!r})")
    return pd.Timestamp(f'{month}-01')


def read_due(path):
    """License numbers from a due-list CSV with a `licenseno` column; blanks dropped, duplicates kept once."""
    try:
        df = pd.read_csv(path, dtype=str)
    except FileNotFoundError:
        raise FileNotFoundError(f'due list not found: {path}') from None
    except pd.errors.EmptyDataError:
        raise ValueError(f'due list {path} is empty; it needs a licenseno column with one license number per row') from None
    cols = {c.strip().lower(): c for c in df.columns}
    if 'licenseno' not in cols:
        raise ValueError(f'due list {path} has no licenseno column (columns found: {", ".join(map(str, df.columns))})')
    due = df[cols['licenseno']].str.strip().replace('', np.nan).dropna()
    if due.empty:
        raise ValueError(f'due list {path} lists no license numbers')
    return due.drop_duplicates().reset_index(drop=True)


def routine_rows(visits):
    """Routine, scheduled visits: cycle openers that are neither irregular nor complaint-driven."""
    return visits[visits.opener & ~visits.irregular & ~visits.complaint_driven]


def priority_list(month, tables, due=None, with_text=False, n_comments=3):
    """The ranked list for `month` ('YYYY-MM'), as a DataFrame (rank 1 = visit first).

    `due`: license numbers the city has due that month; if None, the routine visits recorded in that month."""
    t0 = month_start(month)
    visits, violations, licenses = tables['visits'], tables['violations'], tables['licenses']
    naive = visits.visit_ts.dt.tz_localize(None)
    past = visits[naive < t0]                                       # nothing from the month itself, or later

    routine = routine_rows(visits)
    train = routine[(routine.visit_ts.dt.tz_localize(None) >= LABEL_START) & (routine.visit_ts.dt.tz_localize(None) < t0)]
    if train.empty or train.hit.nunique() < 2:
        raise ValueError(f'no labelled routine visits before {month} to fit the model on (labels start {LABEL_START[:7]})')
    latest = naive.max()
    if (t0 - latest).days > STALE_DAYS:
        warnings.warn(f'the latest visit in the data is {latest:%Y-%m-%d}, {(t0 - latest).days} days before {month}: '
                      f'the inspection history is stale, so refresh it first ({REFRESH})', stacklevel=2)
    given = due is not None
    if not given:
        due = routine.loc[routine.month == month, 'licenseno'].drop_duplicates()
        if due.empty:
            raise ValueError(f'no routine visits recorded in {month}; pass the due list with --due')
    due = pd.Series(due, dtype=object).dropna().astype(str).str.strip()
    due = pd.Series(pd.unique(due[due.ne('')]), name='licenseno', dtype=str)
    if due.empty:
        raise ValueError('the due list has no license numbers')
    unknown = sorted(set(due) - set(past.licenseno))
    if given and unknown:                                           # in a replay these are first-ever visits
        shown = ', '.join(unknown[:10]) + (f' and {len(unknown) - 10} more' if len(unknown) > 10 else '')
        warnings.warn(f'{len(unknown)} of {len(due)} due license numbers have no inspection before {month} '
                      f'(new, mistyped or outside FS/FT/RF); they are ranked with no history: {shown}', stacklevel=2)

    keys = pd.concat([features.decision_keys(train), pd.DataFrame({'licenseno': due, 't0': t0})], ignore_index=True)
    is_train = np.r_[np.ones(len(train), bool), np.zeros(len(due), bool)]
    y = np.r_[train.hit.to_numpy(), np.zeros(len(due), bool)]      # due rows carry no label; only train rows are fit
    groups = keys.licenseno.to_numpy()

    past_viol = violations[violations.visit_ts.dt.tz_localize(None) < t0]
    group_counts = features.violation_group_counts(past_viol)
    X, lr = features.build_model_b(keys, past, group_counts, licenses, with_asof=True)
    com = text.clean_comments(past_viol)
    windows = text.text_windows(keys, past, com, models.N_CYCLES)
    text_inputs = windows.comments.map(' '.join) if with_text else None
    scores = models.fit_and_score(X, y, is_train, ~is_train, text=text_inputs, groups=groups)

    last1 = text.text_windows(keys[~is_train], past, com, 1).comments
    scan = text.NameScan(com.text)
    d = keys[~is_train].copy()
    d['risk_score'] = scores['with_text' if with_text else 'model_b']
    d['category'] = d.licenseno.map(licenses.category)
    d['last_routine_date'] = lr.loc[d.index, 'routine_ts'].dt.date
    d['last_routine_priority_violation'] = lr.loc[d.index, 'severe'].map({True: 'yes', False: 'no'})
    d['last_routine_failed'] = lr.loc[d.index, 'is_fail'].map({True: 'yes', False: 'no'})
    d['days_since_last_visit'] = X.loc[d.index, 'days_since_last_visit']
    d['last_inspection_comments'] = last1.map(lambda cs: ' | '.join(scan.snippet(c, 120) for c in cs[:n_comments]))
    d['tiebreak'] = np.random.default_rng(config.SEED).random(len(d))
    d = d.sort_values(['risk_score', 'tiebreak'], ascending=[False, True]).drop(columns=['t0', 'tiebreak'])
    d.insert(0, 'rank', np.arange(1, len(d) + 1))
    assert scan.ok(d.last_inspection_comments), 'a displayed comment failed the personal-data scan'
    return d.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--month', required=True, help='the month to plan, YYYY-MM')
    parser.add_argument('--due', help='CSV with a licenseno column: the licenses due that month')
    parser.add_argument('--with-text', action='store_true', help='add the inspector-comment score (model (b) + text)')
    parser.add_argument('--out', help='output CSV (default: data/outputs/priority_list_<month>.csv)')
    args = parser.parse_args()
    warnings.showwarning = lambda message, *_, **__: print(f'warning: {message}', file=sys.stderr)

    try:
        month_start(args.month)
        due = read_due(args.due) if args.due else None
        tables = prepare.load_processed(('visits', 'violations', 'licenses'))
        ranked = priority_list(args.month, tables, due, args.with_text)
    except (ValueError, FileNotFoundError) as e:
        parser.exit(2, f'error: {e}\n')
    out = config.ROOT / 'data' / 'outputs' / f'priority_list_{args.month}.csv' if args.out is None else args.out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out, index=False)
    half = len(ranked) // 2
    print(f'{args.month}: {len(ranked):,} routine inspections ranked ({"model (b) + text" if args.with_text else "model (b)"}); '
          f'visit the first {half:,} in the first half of the month')
    print(f'written to {out}')


if __name__ == '__main__':
    main()
