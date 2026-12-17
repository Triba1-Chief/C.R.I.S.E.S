# C.R.I.S.E.S
**Crisis Risk Identification System for Economic Stability**

Explore how changes in bond yields, credit default swaps and deficits cluster across countries. Our team built this Streamlit tool to help an analyst select periods for further investigation. A high score alone cannot establish that a financial crisis is imminent.

## What did the benchmark show?

In a separate monthly experiment the random forest matched the following month's market cluster on **283 of 899** country-months. Always choosing the most frequent training cluster did better (300 of 899). This comparison uses two market indicators and cannot establish crisis prediction accuracy. [Method, annual results and reproduction steps](VALIDATION.md).

[Read the reproduction and calibration report](MODEL-EVALUATION.md). Run `python src/experiment.py` after training for per-class results.

## Data flow

```mermaid
flowchart TD
  A[Country worksheets] --> B[Normalize and join observations]
  B --> C[Fill missing values]
  C --> D[Compute deviations over 12 rows per country]
  D --> E[Scale and fit four Gaussian components]
  E --> F[Dashboard scores and bands]
  E --> G[Shift labels within country]
  G --> H[Random forest diagnostic]
```

## Reproduce

Use Python 3.13 in an activated virtual environment. Start in the repository root. Keep a backup of data before refreshing because the scripts overwrite outputs.

```sh
python -m pip install -r requirements.txt
python src/train_model.py
python test_dashboard.py
python -m streamlit run src/dashboard_app.py
```

Training expects `data/merged_cleaned_dataset_filled.csv` with date, country, bond_yield_change, cds_change and deficit_change. To rebuild from an authorized copy of `data/Final Greek Crisis Data.xlsx`, run `python src/pipeline.py` instead of the training command. It runs model.py, fill_deficit.py, train_model.py and visualize_predictions.py. The dashboard can also start from existing dashboard CSVs. Workbook provenance and redistribution rights need confirmation.

## Reading a result

A local run on the prepared course data produced 1,942 rows for 17 countries. Ten rows lacked dates. Latest dated observations in the Streamlit table included the following examples, rounded here. The countries have different reporting dates.

| Country | Observation | Component 2 score | Band |
| --- | --- | ---: | --- |
| India | 2024-01-01 | 0.498915 | Yellow |
| Canada | 2025-01-01 | 0.150038 | Green |

Green is below 0.20, yellow is 0.20 to below 0.50, and red starts at 0.50. These cutoffs are heuristic. Component numbers can change after refitting. Inspect the component profiles before giving them economic meaning.

## Validation limits

- The legacy crisis_prob column is membership in component 2. The crisis_alert field uses the **next observed** regime label. End-of-series zeros can represent missing targets. Exclude this field from prospective decisions.
- Bidirectional interpolation, full-sample medians, scaling and mixture fitting can use future information. Country-first ordering also lets row-based splits cross calendar periods. Twelve rows need not span twelve months.
- The classifier targets model-generated labels. To evaluate actual warning performance, define independent dated events, split all countries at common dates, exclude targets crossing the cutoff and fit every transformation inside each training window. Compare calibration and false alarms with a simple baseline.

The contract test checks score ranges and color mapping. It does not validate forecasts.
