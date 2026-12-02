# Data

A snapshot of the public data behind the published results, minus the files that are too large or
contain personal information. `raw/manifest.json` records each file's source, download time, row
count and SHA-256.

## What is committed

| File | Contents | Source |
|---|---|---|
| `raw/311_food_rodent_20261110.csv` | 311 food-safety and rodent cases: id, dates, type, status, neighbourhood, coordinates | [Analyze Boston, 311 Service Requests](https://data.boston.gov/dataset/311-service-requests) |
| `raw/weather_logan_20261110.csv` | Daily weather at Logan Airport (downloaded, not used by the models) | [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily), station USW00014739 |
| `raw/census_income_zcta_20261111.csv` | Median household income by ZIP code area (ACS 5-year 2020–2024, table B19013) | [US Census Bureau](https://www.census.gov/programs-surveys/acs) |
| `raw/earnings_isd_2025_20261111.csv` | 2025 pay of Inspectional Services staff: title and pay only, **no names** | [Analyze Boston, Employee Earnings Report](https://data.boston.gov/dataset/employee-earnings-report) |
| `processed/visits.parquet` | One row per inspection visit: license number, timestamps, result, violation counts, split and label | built by `python -m inspections.prepare` |
| `processed/licenses.parquet` | One row per license: category, issue date, property id, ZIP, coordinates; owner as a **hashed** id | built by `prepare` |
| `processed/violations.parquet` | One row per cited violation: license, timestamps, code, description, level, inspector comment. Comments are **masked**: emails, phone numbers and likely personal names removed (`text.mask_for_release`) | built by `prepare` |
| `processed/complaints.parquet` | Food and rodent 311 complaints: time, type, coordinates | built by `prepare` |
| `processed/nb04_e3_scores_*.parquet` | Cached out-of-fold DistilBERT scores, so notebook 04 doesn't retrain for hours | notebook 04 |

## What is not committed, and why

| File | Reason |
|---|---|
| `raw/food_inspections_*.csv` | 388 MB (over GitHub's file limit), and it holds license holders' personal names |
| `outputs/priority_list_*.csv` | Risk rankings of identifiable establishments; generate your own with `python -m inspections.rank` |

## Rebuilding the rest

```bash
python -m inspections.download --only inspections   # fresh inspections snapshot, added to the manifest
python -m inspections.prepare                       # rebuilds all processed tables; comments masked by default
```

`prepare --raw-comments` keeps the comments as the city publishes them. Use it only locally and never
commit the result.

The portal updates daily, so a fresh download is a newer snapshot than the one used for the
published results (2026-11-10, 908,247 rows): headline numbers can shift slightly.

**Masking and the text model.** The published results were computed on unmasked comments. With the
committed masked table, every number reproduces exactly except the primary model, which also uses the
comment text: it finds 2 fewer serious violations out of about 5,600 on the test period (first-half
hit rate 33.28% instead of 33.32%; +2.99 instead of +3.02 per 100 visits over Rule 1, same 95% CI).
Notebooks 05 and 06 detect the masked table: their reproduction checks then allow the text model a
difference of up to 2 hits (and print it), and they leave `results/experiments.csv` as published.
Rebuilding with `--raw-comments` restores exact reproduction.

## Terms

The data belongs to its publishers and is subject to their terms: Analyze Boston (City of Boston
open data), NOAA (US government work) and the US Census Bureau. The license holder's identity has
been reduced to a hashed id. Business license numbers are public identifiers in the source data.
