# Which Boston restaurants should inspectors visit first?

A monthly priority list for Boston's routine food inspections, built from public data. It changes
the **order** of the month's inspections, not their number, so that kitchens with serious hazards
are visited first.

> Independent analysis of public data. Not affiliated with or endorsed by the City of Boston.

**Project page:** [linyutian.github.io/boston-restaurant-inspections](https://linyutian.github.io/boston-restaurant-inspections/),
the problem, data, model choice, evaluation and limitations on one page.

## The task
- **Decision-maker:** Boston's Inspectional Services Department (ISD), which runs the health
  inspectors and sets the inspection order.
- **Unit:** one routine inspection of a restaurant, take-out or retail food store (about 470 a
  month). The city's schedule decides who is due, and that stays fixed.
- **Label:** the visit finds at least one **Priority violation**, the FDA Food Code class for
  hazards that directly cause foodborne illness. That's about 22% of visits.
- **Inputs:** only what is known on the first day of the month: the establishment's inspection
  record, how strict recent inspections have been within 1 km, and inspectors' notes from its last
  two inspections.
- **Metric:** the share of visits in the first half of the month that find a Priority violation.
  It is compared with today's order, a no-ML rule ("places whose last inspection found a Priority
  violation or failed go first") and perfect hindsight.

## Data and approach
- **Data:** 20 years of [Analyze Boston inspection records](https://data.boston.gov/dataset/food-establishment-inspections)
  (908k violation rows, about 217k visits) and 311 complaints. The small, de-identified tables are
  in [`data/`](data/README.md); the large raw file is downloaded by script. Personal names are
  dropped or hashed.
- **Tabular models:** logistic regression and LightGBM (tuned, ranking objective, longer history).
  The chosen model is a **33-input logistic regression**, the simplest within noise of the best.
- **Inspector notes:** TF-IDF, sentence embeddings and fine-tuned DistilBERT. Each text score is
  stacked onto the tabular model. TF-IDF was kept; the deep models added nothing on top of it.
- **Validation:** every input is computed as of the month's start, with truncation tests against
  leakage. Choices were made on 2022–23 folds and checked on 2024. **January 2025 – October 2026
  was scored once at the end.** Confidence intervals come from resampling months.

## Results (test period, 11,198 routine inspections)
| Order of visits within the month | First-half visits finding a Priority violation | Days sooner each is found |
|---|---|---|
| Today's order | 23.2% | — |
| No-ML rule: previous inspection | 30.3% | 3.0 |
| **Model** | **33.3%** | **4.9** |
| Perfect hindsight (ceiling) | 44.7% | 11.2 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme_capture_curve_test_dark.png">
  <img src="results/figures/readme_capture_curve_test_light.png" width="640" alt="Share of each month's Priority violations found as inspectors work through the month's list, January 2025 to October 2026. By the halfway point, today's order has found 52% of them, the simple rule 68%, the machine-learning model 74%, and perfect hindsight 100%.">
</picture>

- **Model vs the rule:** +3.0 hits per 100 early visits [+2.3, +3.7]. The gain holds in each year
  and for each license type. The model without the notes scores 33.0%, so the notes' contribution
  is too small to detect.
- **Impact:** with the same staff, about 300 more serious violations a year are found in the first
  half of the month, and about **6,700 days of uncorrected hazards** are removed. That equals about
  1,330 extra inspections, or **about $177,000 a year** of inspector time, for about $7,200 a year
  to run.
- **Fairness:** no neighbourhood or income group is worse off than under today's order. Lower-income
  areas gain most, because hazards are more common there.
- **Limits:** the no-ML rule delivers 60–70% of the gain on its own. Part of the area signal
  reflects inspectors, not kitchens. Effects on illness are not measured; only a pilot can measure
  them.

## Reproduce
```bash
git clone https://github.com/linyutian/boston-restaurant-inspections.git && cd boston-restaurant-inspections
uv venv --python 3.14 && source .venv/bin/activate          # Python 3.12+; macOS: brew install libomp
uv pip install -r requirements-lock.txt && uv pip install -e . --no-deps
pytest                                                       # 49 tests, about 10 seconds
python -m inspections.rank --month 2026-10                   # replay a past month's list
```
There are two ways to get data:
1. **Reproduce the published numbers:** use the committed 2026-11-10 snapshot in `data/processed/`
   (908,247 rows; SHA-256 in `data/raw/manifest.json`). No download is needed. Everything
   reproduces exactly except the primary text model, because the committed inspector comments are
   masked: it scores +2.99 instead of +3.02 per 100 visits over the rule (2 hits of about 5,600;
   same CI). Details: [data/README.md](data/README.md).
2. **Use current data:** `python -m inspections.download --only inspections && python -m inspections.prepare`
   (about 400 MB). This **overwrites** the committed snapshot in `data/processed/`
   (`git checkout data/processed` restores it). The portal serves only its latest version, so the
   numbers move slightly. Then plan a month with `python -m inspections.rank --month 2026-12 --due due.csv`.
- **`due.csv`:** one column, `licenseno`, listing the establishments due that month. Leave out
  `--due` to replay a past month. Bad input (a malformed month, a missing column, unknown license
  numbers, a stale snapshot) gets a specific error or warning ([TECHNICAL.md §10](TECHNICAL.md#error-handling)).
- **Output:** the list is written to `data/outputs/`, ranked, with each place's last inspection
  result and notes. The model is refit on every run.

**Where each published number and figure comes from.** Run a notebook with Restart & Run All, or
`jupyter nbconvert --to notebook --execute --inplace notebooks/05_final_test.ipynb`. Each logs to
`results/experiments.csv` and redraws its figures in `results/figures/`.

| Numbers and figures | Notebook | Needs |
|---|---|---|
| Visit counts, label definition, hit rates by year | `01_data_and_labels` | the raw inspections CSV (path 2) |
| Today's order, Rule 1, Rule 2 and the ceiling on 2024 | `02_metric_and_baselines` | committed tables only |
| Logistic regression vs LightGBM (backtest 2022–24) | `03_tabular_models` | committed tables only |
| Tuning round, model (b), two-week replay | `03b_tuning_round` | committed tables only |
| TF-IDF vs sentence embeddings vs DistilBERT | `04_text_models` | `uv pip install -e ".[dl]"`; cached DistilBERT scores are committed; text results need unmasked comments to match exactly |
| Test-period results table, capture curve (`readme_capture_curve_test_*.png`), fairness | `05_final_test` | committed tables; primary model within 2 hits (see above) |
| Hazard-days, capacity value, break-even (`readme_impact_tiers_*.png`) | `06_business_impact` | committed tables; primary model within 2 hits |

| Path | Contents |
|---|---|
| `notebooks/` | 01 data and labels · 02 metric and baselines · 03/03b tabular models and tuning · 04 inspector notes · 05 one-time test and fairness · 06 business impact |
| `src/inspections/` | the package: `download`, `prepare`, `features`, `models`, `text`, `metrics`, `rank` |
| `docs/` | the project page (GitHub Pages); its figures are copies of `results/figures/readme_*_test_*` and `readme_impact_tiers_*` |
| [TECHNICAL.md](TECHNICAL.md) | methodology, full results, assumptions, limitations, recommendations, how to reuse or port the code |
| [CONTRIBUTING.md](CONTRIBUTING.md) | setup for development and the rules for changing the analysis |

## License and data
Code and documentation are released under the [MIT License](LICENSE). The data comes from
[Analyze Boston](https://data.boston.gov/) (City of Boston open data), [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)
and the [US Census Bureau ACS](https://www.census.gov/programs-surveys/acs); it is subject to those
sources' terms. Model scores describe statistical risk from past records, not a finding about any
establishment.
