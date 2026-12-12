"""Run the frozen directional evaluation or reproduce the 2025 comparison."""

import argparse

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_spot_direction import (
    BAR, BASELINE, MONTHS, ROOT, SPOT, futures_month, make_features, spot_month, spot_path,
)

HOLDOUT = pd.period_range("2026-01", "2026-11", freq="M")
START = pd.Timestamp("2026-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
TRAIN_END = pd.Timestamp("2025-01-01", tz="UTC")
EXPECTED_TRAIN_ROWS = 34_926


def features_for_months(months, spot_months):
    grid = pd.date_range(
        months[0].start_time.tz_localize("UTC") + BAR,
        (months[-1] + 1).start_time.tz_localize("UTC"), freq=BAR,
    )
    futures = pd.concat([futures_month(month) for month in months]).reindex(grid)
    if len(spot_months):
        spot = pd.concat([spot_month(month) for month in spot_months]).reindex(grid)
    else:
        spot = pd.DataFrame(np.nan, index=grid, columns=["close", "volume", "taker_buy_volume"])
    features = make_features(futures, spot)
    # Subtract one tick from the target's exclusive end boundary for UTC dates.
    features.index = features.index + BAR - pd.Timedelta(milliseconds=1)
    return features.rename_axis("target_close_utc")


def fit_models(include_spot):
    months = MONTHS[MONTHS.year < 2025]
    features = features_for_months(months, months)
    train = features.loc[features.index < TRAIN_END].dropna()
    train = train.loc[train["future_return"].ne(0)]
    if len(train) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"Expected {EXPECTED_TRAIN_ROWS} training rows, found {len(train)}")
    specs = {"futures_only": BASELINE}
    if include_spot:
        specs["futures_plus_spot"] = BASELINE + SPOT
    labels = train["future_return"].gt(0)
    return {
        name: (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
               .fit(train[columns], labels), columns)
        for name, columns in specs.items()
    }


def select_rows(features, start, end):
    window = features.loc[(features.index >= start) & (features.index < end)]
    labeled = window.dropna(subset=["future_return"])
    nonflat = labeled.loc[labeled["future_return"].ne(0)]
    futures = nonflat.dropna(subset=BASELINE)
    paired = futures.dropna(subset=SPOT)
    coverage = {
        "grid_rows": len(window),
        "unavailable_target": len(window) - len(labeled),
        "flat_target": len(labeled) - len(nonflat),
        "unavailable_futures_features": len(nonflat) - len(futures),
        "primary_rows": len(futures),
        "unavailable_spot_features_on_primary": len(futures) - len(paired),
        "paired_rows": len(paired),
    }
    return futures, paired, coverage


def metrics(y, probability, weights=None):
    return np.array([
        roc_auc_score(y, probability, sample_weight=weights),
        brier_score_loss(y, probability, sample_weight=weights),
        log_loss(y, probability, sample_weight=weights, labels=[False, True]),
    ])


METRIC_NAMES = ["roc_auc", "brier_score", "log_loss"]


def paired_intervals(y, baseline, spot, start, end, replicates=10_000, seed=42):
    days = (end - start).days
    day_index = (y.index.normalize() - start).days.to_numpy()
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(replicates):
        starts = rng.integers(days, size=(days + 6) // 7)
        sampled_days = ((starts[:, None] + np.arange(7)) % days).ravel()[:days]
        weights = np.bincount(sampled_days, minlength=days)[day_index]
        observed = weights > 0
        labels = y.to_numpy()[observed]
        if len(np.unique(labels)) < 2:
            continue
        w = weights[observed]
        differences.append(metrics(labels, spot[observed], w)
                           - metrics(labels, baseline[observed], w))
    if not differences:
        raise ValueError("No bootstrap replicate contained both target classes")
    low, high = np.percentile(differences, [2.5, 97.5], axis=0)
    return low, high, len(differences)


def score(models, futures, paired):
    rows = []
    comparisons = {}
    cohorts = [("primary", futures, ["futures_only"])]
    if "futures_plus_spot" in models and not paired.empty:
        cohorts.append(("paired", paired, list(models)))
    for cohort, frame, names in cohorts:
        labels = frame["future_return"].gt(0)
        large = frame["future_return"].abs().ge(1).to_numpy()
        for name in names:
            model, columns = models[name]
            probabilities = model.predict_proba(frame[columns])[:, 1]
            if cohort == "paired":
                comparisons[name] = probabilities
            for diagnostic, mask in (("all_nonflat", np.ones(len(frame), dtype=bool)),
                                     ("realized_move_ge_1pct", large)):
                y = labels[mask]
                values = (metrics(y, probabilities[mask]) if y.nunique() == 2
                          else [np.nan] * len(METRIC_NAMES))
                rows.append({
                    "cohort": cohort, "subset": diagnostic, "model": name,
                    "train_rows": EXPECTED_TRAIN_ROWS, "rows": len(y), "up_rows": int(y.sum()),
                    **dict(zip(METRIC_NAMES, values)),
                })
    return pd.DataFrame(rows), comparisons


def run(months, start, end, destination, bootstrap):
    available_months = [month for month in months if spot_path(month).is_file()]
    spot_available = len(available_months) == len(months)
    models = fit_models(spot_available)
    context = pd.Period(start, freq="M") - 1
    test_months = pd.PeriodIndex([context]).append(months)
    spot_months = [context, *available_months]
    features = features_for_months(test_months, spot_months)
    futures, paired, coverage = select_rows(features, start, end)
    if futures["future_return"].gt(0).nunique() < 2:
        raise ValueError("Primary cohort requires both target classes")
    coverage["spot_archives_available"] = len(available_months)
    coverage["spot_archives_expected"] = len(months)
    report, comparisons = score(models, futures, paired)
    print(pd.Series(coverage).to_string())
    if not comparisons:
        print("Secondary spot comparison pending.")
    print(report.to_string(index=False))
    if destination is None:
        # Validation-only run should recover the two published paired scores.
        published = pd.read_csv(ROOT / "reports/spot_direction_comparison.csv")
        paired_scores = report.loc[report["cohort"].eq("paired")]
        actual = paired_scores.set_index(["model", "subset"]).sort_index()
        expected = published.set_index(["model", "cohort"]).sort_index()
        np.testing.assert_array_equal(actual["rows"], expected["validation_rows"])
        np.testing.assert_allclose(actual[METRIC_NAMES], expected[METRIC_NAMES], atol=1e-12)
        print("Published 2025 paired results reproduced.")
        return

    if comparisons:
        y = paired["future_return"].gt(0)
        if y.nunique() == 2:
            baseline, spot = comparisons["futures_only"], comparisons["futures_plus_spot"]
            delta = metrics(y, spot) - metrics(y, baseline)
            low, high, valid = paired_intervals(y, baseline, spot, start, end, bootstrap)
            intervals = pd.DataFrame({
                "metric": METRIC_NAMES, "spot_minus_futures": delta,
                "lower_95": low, "upper_95": high, "valid_replicates": valid,
            })
            intervals.to_csv(destination / "direction_2026_paired_intervals.csv", index=False)
    report.to_csv(destination / "direction_2026_scores.csv", index=False)
    pd.DataFrame([coverage]).to_csv(destination / "direction_2026_coverage.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-2025", action="store_true", help="Use only 2023-2025 data")
    mode.add_argument("--open-2026-holdout", action="store_true", help="Run frozen 2026 scoring")
    args = parser.parse_args()
    if args.verify_2025:
        run(MONTHS[MONTHS.year == 2025], TRAIN_END, START, None, bootstrap=0)
    else:
        run(HOLDOUT, START, END, ROOT / "reports", bootstrap=10_000)


if __name__ == "__main__":
    main()
