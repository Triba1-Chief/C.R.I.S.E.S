# Can the current market pattern predict next month's cluster?

In this exploratory backtest, a random forest beat a persistence rule but fell short of the majority baseline by **17 predictions**. Keep the dashboard descriptive. These labels are produced by a statistical model and have no independent crisis-event ground truth.

## Holdout results

Each row uses a fresh model trained on earlier months only. The final three columns count correct predictions on the same pairs. Totals weight country-months equally.

| Target year | Training pairs | Countries tested | Test pairs | Forest | Persistence | Majority |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2014 | 711 | 15 | 171 | 47 | 44 | 46 |
| 2015 | 882 | 15 | 171 | 57 | 45 | 40 |
| 2016 | 1,053 | 16 | 183 | 61 | 48 | 66 |
| 2017 | 1,236 | 17 | 188 | 62 | 70 | 89 |
| 2018 | 1,424 | 17 | 186 | 56 | 53 | 59 |
| **Total** | | | **899** | **283 (31.48%)** | **260 (28.92%)** | **300 (33.37%)** |

## Why a separate experiment?

Of 3,276 rows produced by model.py, 448 lacked dates. The last paired bond and CDS observation was January 2019. Deficit observations extend to 2025 but are sparse and generally annual. Interpolating them from future values would distort a monthly test. This experiment excludes the fiscal series and uses 2014–2018 as five complete calendar evaluation years. It leaves the original three-feature pipeline and dashboard unchanged.

1. Start before imputation. Keep only dated country-months with both market changes observed. Reject duplicate paired country-months.
2. Standardize each series within country using the current and preceding 11 consecutive months. A gap restarts the window. Exclude zero-variance windows. This leaves 1,647 eligible country-months, including training history and unpaired endpoints.
3. For each January cutoff, fit the scaler and four-component Gaussian mixture on eligible observations strictly before that date across all countries. Freeze both for the year. Cluster IDs need only be consistent inside each fold.
4. Fit a 100-tree forest on current features and next-month cluster labels where **both** months precede the cutoff. Score by target month. December can predict January, but that pair is excluded from training. Each prediction uses the preceding month's observations, including those available earlier in the test year.
5. Compare against repeating the current cluster and always predicting the most common training target. No missing month is bridged.

## Reproduce from the repository root

Install requirements.txt in an isolated environment. With an authorized workbook at `data/Final Greek Crisis Data.xlsx`, run the following commands. Skip model.py if you already have the unfilled CSV. It overwrites that CSV. The validation script only reads the input.

```sh
python src/model.py
python src/validate_regimes.py
python -m unittest test_regime_validation
```

The synthetic tests run without the workbook. The benchmark accepts a custom unfilled CSV path as its sole argument. The reported run used Python 3.13, pandas 2.3.1, NumPy 2.3.1, scikit-learn 1.7.0 and openpyxl 3.1.5. Random seed 42. Input CSV SHA-256 on Windows was `b9f8b203ed12d942996f8053aa39fdcdeba0c12017fd53724359bde84100e22d`. Line endings can change the hash.

## Limits

The evaluation assumes monthly values are known at month-end. Release lags, revisions and upstream data quality remain unverified. Complete-case selection changes country coverage. Serial dependence and shared shocks mean the 899 observations are not independent. No statistical significance or real-time warning capability is claimed. A crisis forecasting study would require independent event dates, data vintages and an evaluation of missed events and false alarms.
