# C.R.I.S.E.S | What the model can support

Use the dashboard for historical comparisons. No experiment here measures crisis incidence. A mixture component describes resemblance to a statistical group. Its number has no intrinsic risk ordering. Component 2 was chosen by index. Its posterior is not an event probability.

## Replaying the reported result

The exact 83% could not be reproduced. The original script on the available filled panel gave 259, 251, 255, 256 and 269 correct out of 320 per fold (80.625% pooled). Carrying the current label forward scored 1,280/1,600 (80%). The last forest fold reached 84.06%. No one fold identifies the original run. Its exact file version, environment and aggregation remain unverified.

The 3,276-row input has only 148 complete rows. Country-wise interpolation in both directions and country medians use the full series. The legacy model uses deviations in yields, CDS and fiscal deficits over 12 rows. Both scaling and four-component clustering precede validation. Sorting by country then date and applying TimeSeriesSplit to rows lets 2024 training rows precede 2008 tests. Adjacent rows within a country need not be adjacent months. Ten scored rows lack dates and 115 of 1,925 pairs cannot establish a one-month horizon. Multiple mechanisms change together, so the difference cannot be assigned to any single one.

## Calendar evaluation

Use observed paired yield and CDS changes, trailing 12 consecutive months within country, no imputation. This leaves 1,647 eligible rows in 17 countries. Predict the next calendar month's cluster from current standardized deviations. Refit scaling and the four-component mixture using only history before each test year (2014–18), then freeze them. Train supervised models only on targets before January. Later months can use newly observed current features. This is rolling one-step evaluation, not a forecast made for a full year in January. Results assume prompt publication with no revisions.

| Model | Correct / 899 | Accuracy | Balanced | Macro F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Training frequencies | 300 | 33.37% | .250 | .123 | .727 | .095 |
| Persistence | 260 | 28.92% | .239 | .238 | 1.424 | .712 |
| Forest | 283 | 31.48% | .264 | .251 | .838 | .234 |
| Logistic | 318 | 35.37% | .260 | .186 | .728 | .091 |

Accuracy pools counts. Other columns average five yearly metrics. The prior assigns class frequencies and predicts the majority. Hard majority has the same labels but a worse Brier score (1.338). Persistence is one-hot. Brier sums squared class errors, ECE uses ten equal-width confidence bins. Lower is better for both. Labels are local to a fit. Never pool component indices as though stable across folds. The JSON records each fit's centers, class support, precision, recall, F1 and confusion matrices (actual rows, predicted columns). Zero division scores zero. The prior's low macro F1 reflects neglected minority classes.

## Geographic transfer and unsuccessful experiments

Repeat the same dates withholding every fourth alphabetically sorted eligible country starting at index zero from all fitting. Held countries supply their own trailing observations only at scoring. Across 239 cases, persistence got 89, logistic 88, majority 80 and forest 72. Forest balanced accuracy was .263 and macro F1 .234. Logistic scored .262 and .161. Its Brier (.729) was worse than the prior (.724). This is a sensitivity check on overlapping dates, not independent confirmation.

The fixed default logistic comparison improved temporal accuracy but lost class coverage relative to the forest and did not beat persistence on transfer. The forest beat majority in only two years. No hyperparameter search, probability calibration fit or test-driven feature selection. The monthly exercise changes inputs, dates, labels and sample eligibility. It is not a corrected estimate of the exact same quantity. Country and temporal dependence limit inference.

## Reproduce

From the project root with authorized inputs, run:

~~~sh
python src/model.py
python src/fill_deficit.py
python src/train_model.py
python src/experiment.py
python -m unittest discover
~~~

Use an isolated copy because training writes artifacts. The diagnostic creates fold-metrics.json locally. Do not redistribute the workbook. The run used Python 3.13. Versions, SHA-256 input checksums and counts follow.

~~~
pandas, NumPy, scikit-learn 2.3.1 2.3.1 1.7.0
merged_cleaned_dataset.csv b9f8b203ed12d942996f8053aa39fdcdeba0c12017fd53724359bde84100e22d
merged_cleaned_dataset_filled.csv cf25ca7a10d53031746e4876feb67a3f56d8def5a244afee04e914f857f57032
time majority 300 899 0.25 0.1229 1.3383 0.6692
time persist 260 899 0.239 0.2375 1.424 0.712
time prior 300 899 0.25 0.1229 0.7265 0.0945
time forest 283 899 0.264 0.2512 0.8379 0.2335
time logit 318 899 0.2602 0.1864 0.7281 0.0911
transfer majority 80 239 0.25 0.119 1.3407 0.6703
transfer persist 89 239 0.2674 0.2659 1.2566 0.6283
transfer prior 80 239 0.25 0.119 0.7242 0.1294
transfer forest 72 239 0.2632 0.2344 0.8738 0.2605
transfer logit 88 239 0.2622 0.1614 0.7286 0.1366

~~~

## Decision

Retain historical trends, filters and export. Show missing years separately from low membership. For actual forecasting, define an externally dated outcome and a decision horizon, enforce release dates, reserve untouched future years and countries and compare with base rates. Evaluate calibration and false alarms before proposing alerts. Additional lag features need inner time splits and fresh evaluation data.
