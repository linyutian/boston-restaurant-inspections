"""Risk-register checks: record each check, print it, and stop on failure.

    CHECKS = CheckLog()
    check = CHECKS.check
    check('R15', 'text comes only from visits before t0', ok, detail)
    pd.DataFrame(CHECKS)          # the full list, at the end of a notebook

On the published data (inspector comments masked, data/README.md) the text model reproduces the logged
results to within MASKED_TEXT_HITS first-half hits instead of exactly; the notebooks widen only those
checks, and leave results/experiments.csv as published.
"""

MASKED_TEXT_HITS = 2          # measured: 2024 rehearsal +2 hits, test period −2 hits (of ~1,860)


class CheckLog(list):
    """A list of check records (dicts), so `pd.DataFrame(log)` gives the summary table."""

    def check(self, risk, what, ok, detail=''):
        """Record a check against risk `risk`; raise AssertionError if it fails."""
        self.append({'risk': risk, 'check': what, 'result': 'pass' if ok else 'FAIL', 'detail': detail})
        assert ok, f'{risk} failed: {what} ({detail})'
        print(f'✓ {risk}: {what}' + (f'  [{detail}]' if detail else ''))
