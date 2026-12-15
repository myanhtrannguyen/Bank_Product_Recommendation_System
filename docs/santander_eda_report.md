# Santander Product Recommendation EDA Report

The labeled dataset contains 13,647,309 monthly snapshots for 956,645 customers. Income is missing in 20.48% of snapshots, with higher missingness toward the end of the observation period. Across 16 consecutive-month transitions, six products account for 86.69% of all observed acquisitions.

This report uses the saved EDA results for `train_ver2.csv`. Coverage, missingness, range checks, categorical frequencies, and product counts use the full file. Numeric summaries and histograms use a random sample of 136,419 snapshots. [EDA notebook](../src/eda/santander_product_eda.ipynb)

## Dataset coverage

| Source | Snapshot dates | Months | Rows | Unique customers | Columns |
| --- | --- | ---: | ---: | ---: | ---: |
| `train_ver2.csv` | Jan 28, 2015–May 28, 2016 | 17 | 13,647,309 | 956,645 | 48 |

Each row represents one monthly customer snapshot. The audit found zero invalid keys and zero duplicate customer-month keys. The file contains 24 customer and snapshot fields and 24 binary product indicators. [Data dictionary](data_dictionary.md)

Monthly coverage rose from 632,110 customers in June 2015 to 829,817 in July, an increase of 31.28%. Of the July customers, 630,249 (75.95%) also had a June snapshot. Over the same interval, the current-account ownership rate fell from about 78% to 61%. The ownership rates describe different monthly customer populations, and the high number of unmatched customers limits the transitions observable in July.

## Missing values and data quality

| Field | Missing snapshots | Missing share |
| --- | ---: | ---: |
| `conyuemp` | 13,645,501 | 99.987% |
| `ult_fec_cli_1t` | 13,622,516 | 99.818% |
| `renta` | 2,794,375 | 20.476% |
| `segmento` | 189,368 | 1.388% |
| `canal_entrada` | 186,126 | 1.364% |
| `indrel_1mes`, `tiprel_1mes` (each) | 149,781 | 1.097% |
| `nomprov`, `cod_prov` (each) | 93,591 | 0.686% |
| `ind_nomina_ult1`, `ind_nom_pens_ult1` (each) | 16,063 | 0.118% |

Income missingness rose from 17.11% in August 2015 to 24.59% in May 2016, an increase of 7.48 percentage points. Missingness for `segmento` and `canal_entrada` peaked in October 2015 at 3.44% and 3.42%, respectively, then fell below 1% during February–May 2016. A blank `ult_fec_cli_1t` can reflect the field's conditional definition because it records the last date of primary status when that status has ended by month-end.

The full-file range checks found 22 age values outside 0–120 years, 38 negative tenure values, and zero negative incomes. Dates and numeric values that were present passed the notebook's parsing checks. Every observed product status was a valid binary value, with missing statuses confined to the payroll and pension-payment columns.

## Customer feature distributions

| Numeric feature | Sample median | Sample 25th–75th percentiles |
| --- | ---: | ---: |
| Age (years) | 39 | 24–50 |
| Customer tenure (months) | 51 | 23–135 |
| Gross household income | 101,792.45 | 68,553.65–156,338.64 |

Sample income is right-skewed, with a mean of 134,726.11 and a 99th percentile of 541,555.44. Across all snapshots, 99.31% of rows record Spain as the country of residence, and 32.31% record Madrid as the province. The largest customer segments are `02 - PARTICULARES` (58.33%) and `03 - UNIVERSITARIO` (36.17%). The activity flag marks 54.11% of snapshots as inactive and 45.69% as active.

## Product ownership and acquisition

Ownership rates use snapshots with a known status for the product. Among snapshots with all 24 statuses known, about 53% show one product held and 19% show zero products held.

An acquisition is an observed `0 → 1` change for the same customer between consecutive months. For each product, the denominator is the number of matched customer-month pairs with known statuses in both months and a starting status of `0`. The analysis found 561,710 acquisitions across all 24 products from February 2015 through May 2016.

| Product | Ownership rate | Acquisitions | Acquisition rate |
| --- | ---: | ---: | ---: |
| Direct debit | 12.79% | 153,146 | 1.386% |
| Pension payments | 5.94% | 84,709 | 0.711% |
| Payroll | 5.47% | 73,753 | 0.616% |
| Credit card | 4.44% | 69,118 | 0.571% |
| Current account | 65.55% | 69,103 | 1.607% |
| Payroll account | 8.09% | 37,098 | 0.318% |
| Particular account | 12.90% | 3,869 | 0.0351% |
| Guarantees | 0.0023% | 4 | 0.000032% |
| Savings account | 0.0102% | 2 | 0.000016% |

Current accounts have 4.30 million eligible pairs and direct debit has 11.05 million, so current accounts have a higher acquisition rate even though direct debit has more acquisitions. The Particular account has a higher ownership rate than direct debit and a much lower acquisition rate. For rare products such as guarantees and savings accounts, the count of positive examples is especially important when interpreting product-level evaluation scores.

## Temporal evaluation

The project split assigns rows by snapshot month. The row counts below come from the notebook's monthly coverage table. [Split script](../src/eda/split_santander_data.py)

| Split | Snapshot months | Rows |
| --- | --- | ---: |
| Train | Jan 2015–Jan 2016 | 9,941,602 |
| Validation | Feb–Apr 2016 | 2,774,254 |
| Test | May 2016 | 931,453 |

The previous-month snapshot is available for 99.29% to 99.49% of customers per month during February–May 2016. Product-label coverage also requires a known status in both snapshots. For rolling evaluation, pair February with January, March with February, April with March, and May with April.

Fit imputation and encoding on the training months, tune on February–April, and reserve May for final evaluation. Keep an income-missing indicator to track the change in coverage across months. Evaluate each product only on pairs with known statuses so missing payroll or pension-payment labels remain distinct from observed non-ownership.
