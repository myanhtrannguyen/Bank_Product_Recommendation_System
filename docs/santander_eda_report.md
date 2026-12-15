# Santander Product Recommendation EDA Report

The labeled dataset contains 13.65 million monthly customer snapshots. The main modeling distinction is between products customers already hold and products they begin holding. Current accounts have the highest ownership rate, while direct debit accounts for the most observed acquisitions. Customer coverage also changes sharply in July 2015, so pooled statistics can hide differences between months.

The analysis uses the saved notebook outputs. Coverage, data quality, categorical distributions, and product statistics use the full CSV files. Numeric distributions use random samples of 136,419 labeled rows and 92,973 unlabeled rows. [EDA notebook](../src/eda/santander_product_eda.ipynb)

## Dataset coverage

| Source | Snapshot months | Rows | Unique customers | Columns |
| --- | --- | ---: | ---: | ---: |
| `train_ver2.csv` | Jan 2015–May 2016 | 13,647,309 | 956,645 | 48 |
| `test_ver2.csv` | Jun 2016 | 929,615 | 929,615 | 24 |

The original test file contains the customer and snapshot fields. The labeled file adds 24 product indicators. The EDA found zero invalid or duplicate customer-month keys. All 929,615 June customers appear at least once in the labeled history. [Data dictionary](data_dictionary.md)

Between June and July 2015, coverage rose from 632,110 to 829,817 customers, an increase of 31.3%. Only 75.95% of July customers matched a June record, compared with 99.45% of June customers matching May. The share holding a current account fell from about 78% to 61% over the same interval. These ownership rates describe two monthly populations with substantially different customer coverage.

## Data quality and feature distributions

| Field | Labeled file missing | June file missing |
| --- | ---: | ---: |
| `conyuemp` | 99.987% | 99.989% |
| `ult_fec_cli_1t` | 99.818% | 99.819% |
| `renta` | About 20% | 24.52% |
| `segmento` | 1.39% | 0.24% |
| `canal_entrada` | 1.36% | 0.22% |

The first two fields contain values for very few snapshots. For `ult_fec_cli_1t`, a blank can reflect the field's conditional definition. Income is right-skewed and materially incomplete in both sources. Sample median age is 39 in the labeled file and 38 in June. Sample median tenure is 51 and 55 months, respectively. The numeric samples also contain one age of 127 in the labeled file and one tenure of `-999999` in June, both outside the notebook's reference ranges.

The June snapshot has a higher share of inactive customers than the pooled labeled history (57.47% versus 54.11%). Entry channel `KHQ` rises from 4.33% to 8.06%, while `KHE` falls from 29.71% to 27.07%. These comparisons use one June snapshot against 17 pooled labeled months.

## Product ownership and acquisition

Ownership rates use snapshots with a known binary status for the product. Among snapshots with all 24 statuses known, roughly 53% hold one product and 19% hold zero. The payroll and pension-payment indicators each have 16,063 snapshots without a known binary status, about 0.118% of labeled rows.

The notebook counts an acquisition when the same customer has status `0` in the previous month and `1` in the current month. The acquisition rate uses consecutive-month pairs with a known status in both months and a previous status of `0`. The counts cover transitions from February 2015 through May 2016, using January 2015 as the first prior snapshot.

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

Current accounts have 4.30 million eligible customer-month pairs, compared with 11.05 million for direct debit. This accounts for the higher current-account acquisition rate despite its lower acquisition count. The Particular account is widely held and has an acquisition rate of 0.0351%. Guarantees and savings accounts have six observed acquisitions combined. For recommendation, these differences support ranking products by acquisition propensity among eligible customers and reporting the number of positive examples alongside each product-level score.

## Temporal evaluation

The internal split uses the labeled file and assigns each row by its snapshot month. Counts below are aggregated from the notebook's monthly coverage table. [Split script](../src/eda/split_santander_data.py)

| Split | Snapshot months | Rows |
| --- | --- | ---: |
| Train | Jan 2015–Jan 2016 | 9,941,602 |
| Validation | Feb–Apr 2016 | 2,774,254 |
| Internal test | May 2016 | 931,453 |

Previous-month customer records are available for 99.29% to 99.49% of customers in the validation and internal test months. Product-level label coverage also depends on both statuses being known. For rolling evaluation, February acquisitions use January as the prior snapshot, March uses February, April uses March, and May uses April. Fit preprocessing and model parameters using the training period, tune on February–April, and reserve May for the final labeled evaluation. The original June file is the unlabeled scoring set.
