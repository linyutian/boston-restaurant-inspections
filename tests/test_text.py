import pandas as pd

from inspections.text import NameScan, clean_comment, clean_comments, is_masked, mask_for_release, text_windows


def test_clean_comment_masks_personal_data():
    s = clean_comment('Call inspector at jane.doe@boston.gov or 617-635-5300. (P) Spoke with Mr. Smith; PIC John Doe agreed.')
    assert '@' not in s and '617' not in s and '(P)' not in s
    assert 'Smith' not in s and 'John' not in s and 'PIC' in s
    assert clean_comment('phone 617  635 5300') == 'phone'      # a double space cannot hide a phone number


def test_clean_comments_drops_empty(tables):
    viol = tables['violations'].copy()
    viol.loc[viol.index[0], 'comments'] = 'Mr. Smith'
    com = clean_comments(viol)
    assert len(com) == viol.comments.notna().sum() - 1 and (com.text.str.len() > 0).all()


def _visits(days, openers):
    ts = [pd.Timestamp('2024-01-01', tz='America/New_York') + pd.Timedelta(days=d) for d in days]
    return pd.DataFrame({'licenseno': 'A', 'visit_ts': ts, 'opener': openers})


def test_text_windows_before_t0_newest_first_deduplicated():
    visits = _visits([0, 7, 100, 200], [True, False, True, True])
    at = visits.visit_ts.dt.tz_localize(None)                       # comments carry their visit's timestamp
    com = pd.DataFrame({'licenseno': 'A', 'ts': [at[0], at[1], at[1], at[2], at[3]],
                        'text': ['old', 'follow-up note', 'old', 'second cycle', 'too late']})
    keys = pd.DataFrame({'licenseno': ['A', 'A'], 't0': pd.to_datetime(['2024-07-01', '2024-01-01'])})
    W2 = text_windows(keys, visits, com, n_cycles=2)
    assert W2.comments[0] == ['second cycle', 'old', 'follow-up note']    # 'too late' is after t0; 'old' appears once
    assert W2.comments[1] == []                                            # nothing before the first visit
    assert (W2.latest_ts[0] < keys.t0[0])
    W1 = text_windows(keys, visits, com, n_cycles=1)
    assert W1.comments[0] == ['second cycle']


def test_name_scan():
    scan = NameScan([f'the walk in cooler at {t}f' for t in range(30, 60)])     # 'walk' appears in 30 distinct comments
    assert scan.possibly_a_name('Gwendolyn') and not scan.possibly_a_name('Walk') and not scan.possibly_a_name('Monday')
    assert '[…]' in scan.snippet('Gwendolyn said the walk in cooler was fixed')
    assert scan.ok(['the walk in cooler']) and not scan.ok(['email me at a@b.com']) and not scan.ok(['Gwendolyn'])
    assert len(scan.snippet('word ' * 100, width=40)) <= 42


def test_mask_for_release():
    common = [f'the walk in cooler at {t}f, call the office' for t in range(30, 60)]
    raw = pd.Series(common + ['Call 617 -635 -5352 or jane.doe @ boston.gov', 'per manager Gwendolyn Smith: Walk in fixed',
                              'email k.doe@boston now', 'Mr. Smith', None, 'cold hold @ 41F'])
    out = mask_for_release(raw)
    assert out.index.equals(raw.index) and out[:30].tolist() == raw[:30].tolist()      # ordinary comments untouched
    assert out[30] == 'Call or' and out[32] == 'email now' and out[35] == 'cold hold @ 41F'
    assert 'Gwendolyn' not in out[31] and 'Smith' not in out[31] and 'Walk in fixed' in out[31]
    assert pd.isna(out[33]) and pd.isna(out[34])                                         # masked to nothing, or missing
    assert clean_comments(pd.DataFrame({'licenseno': 'A', 'resultdttm': 'r', 'visit_ts': pd.Timestamp('2024-01-01', tz='UTC'),
                                        'comments': out})).text.tolist() == [clean_comment(s) for s in out.dropna()]


def test_is_masked():
    assert is_masked(pd.Series(['cooler at 45F', 'per […] walk in fixed', None]))
    assert not is_masked(pd.Series(['cooler at 45F', None])) and not is_masked(pd.Series([None], dtype=object))
