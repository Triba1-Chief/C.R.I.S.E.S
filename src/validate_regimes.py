"""Expanding-window diagnostic for next-month market regimes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

MARKET = ["bond_yield_change", "cds_change"]


def features(raw):
    """Require 12 consecutive observed months per country. Never interpolate."""
    panel = raw[["country", "date", *MARKET]].copy()
    panel["month"] = pd.to_datetime(panel.date, errors="coerce").dt.to_period("M")
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
    panel = panel.sort_values(["country", "month"]).reset_index(drop=True)
    if panel.duplicated(["country", "month"]).any():
        raise ValueError("Multiple paired observations in a country-month")
    groups = panel.groupby("country")
    consecutive = groups.month.shift(11) == panel.month - 11
    for column in MARKET:
        series = groups[column]
        mean = series.transform(lambda x: x.rolling(12).mean())
        sd = series.transform(lambda x: x.rolling(12).std())
        panel[column] = (panel[column] - mean) / sd.where(sd > 0)
    return panel.loc[consecutive, ["country", "month", *MARKET]].dropna().copy()


def pairs(panel):
    """Match only adjacent calendar months in the same country."""
    following = panel.copy()
    following["month"] -= 1
    return panel.merge(following, on=["country", "month"], suffixes=("", "_next"),
                       validate="one_to_one")


def fold(panel, year):
    cutoff = pd.Period(f"{year}-01", freq="M")
    history = panel.loc[panel.month < cutoff, MARKET]
    data = pairs(panel)
    target_month = data.month + 1
    train = data.loc[target_month < cutoff]
    test = data.loc[(target_month >= cutoff) & (target_month < cutoff + 12)]
    if len(history) < 4 or train.empty or test.empty:
        raise ValueError(f"Insufficient history or test pairs for {year}")

    scale = StandardScaler().fit(history.to_numpy())
    mixture = GaussianMixture(n_components=4, random_state=42, reg_covar=1e-4)
    mixture.fit(scale.transform(history.to_numpy()))

    def values(frame, suffix=""):
        return scale.transform(frame[[c + suffix for c in MARKET]].to_numpy())

    labels = mixture.predict(values(train, "_next"))
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    forest.fit(values(train), labels)
    current = values(test)
    truth = mixture.predict(values(test, "_next"))
    scores = {
        "forest": forest.predict(current),
        "persist": mixture.predict(current),
        "majority": np.full(len(test), np.bincount(labels).argmax()),
    }
    return dict(year=year, train=len(train), countries=test.country.nunique(),
                n=len(test), **{k: int((v == truth).sum()) for k, v in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] /
                        "data" / "merged_cleaned_dataset.csv")
    args = parser.parse_args()
    if args.csv.stem.endswith("_filled"):
        parser.error("Use the pre-imputation CSV from model.py")
    raw = pd.read_csv(args.csv)
    panel = features(raw)
    print(f"Input rows: {len(raw)}, eligible country-months: {len(panel)}")
    results = pd.DataFrame(fold(panel, year) for year in range(2014, 2019))
    print("Model columns count correct assignments to fold-specific clusters.")
    print(results.to_string(index=False))
    for model in ("forest", "persist", "majority"):
        print(f"{model}: {results[model].sum()}/{results.n.sum()} "
              f"({results[model].sum() / results.n.sum():.2%})")


if __name__ == "__main__":
    main()
