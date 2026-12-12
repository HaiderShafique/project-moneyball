"""Evaluate the frozen futures-only movement-size and large-move models."""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_spot_direction import BAR, BASELINE, MONTHS, ROOT, TICK
from evaluate_direction_holdout import END, HOLDOUT, START, TRAIN_END, features_for_months

SIZE_METRICS = ["mae_pp", "rmse_pp"]
EVENT_METRICS = ["roc_auc", "brier_score", "log_loss"]
METRICS = SIZE_METRICS + EVENT_METRICS


def select_rows(features, start, end):
    target_grid = pd.date_range(start + BAR - TICK, end - TICK, freq=BAR)
    grid = features.reindex(target_grid)
    labeled = grid.dropna(subset=["future_return"])
    eligible = labeled.dropna(subset=BASELINE)
    size = eligible["future_return"].abs()
    count = int(size.ge(1).sum())
    coverage = {
        "grid_rows": len(grid),
        "missing_targets": len(grid) - len(labeled),
        "missing_features_after_target_filter": len(labeled) - len(eligible),
        "eligible_rows": len(eligible),
        "large_moves": count,
        "large_move_rate": count / len(eligible),
    }
    return eligible[BASELINE], size, coverage


def fit_models(features, size):
    regression = make_pipeline(StandardScaler(), LinearRegression())
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    regression.fit(features, size)
    classifier.fit(features, size.ge(1))
    return regression, classifier, float(size.median()), float(size.ge(1).mean())


def point_losses(size, predicted_size, probability):
    event = size >= 1
    error = predicted_size - size
    eps = np.finfo(float).eps
    p = np.clip(probability, eps, 1 - eps)
    return np.column_stack([
        np.abs(error), error ** 2, (probability - event) ** 2,
        -np.where(event, np.log(p), np.log1p(-p)),
    ])


def metrics_from_losses(losses, auc):
    mae, mse, brier, log_loss = losses
    return np.array([mae, np.sqrt(mse), auc, brier, log_loss])


def evaluate(models, features, size):
    regression, classifier, median, prevalence = models
    prediction = np.maximum(regression.predict(features), 0)
    probability = classifier.predict_proba(features)[:, 1]
    actual = size.to_numpy()
    event = actual >= 1
    model_losses = point_losses(actual, prediction, probability)
    reference_losses = point_losses(actual, median, prevalence)
    model = metrics_from_losses(model_losses.mean(axis=0), roc_auc_score(event, probability))
    reference = metrics_from_losses(reference_losses.mean(axis=0), 0.5)
    scores = pd.DataFrame({
        "metric": METRICS, "model": model, "reference": reference,
        "model_minus_reference": model - reference,
    })
    return scores, probability, model_losses, reference_losses


def daily_sums(losses, day_index, day_count):
    sums = np.zeros((day_count, losses.shape[1]))
    np.add.at(sums, day_index, losses)
    return sums


def bootstrap(size, probability, model_losses, reference_losses, start, end, replicates=10_000):
    day_count = (end - start).days
    day_index = (size.index.normalize() - start).days.to_numpy()
    event = size.ge(1).to_numpy()
    counts = np.bincount(day_index, minlength=day_count)
    positives = np.bincount(day_index[event], minlength=day_count)
    model_by_day = daily_sums(model_losses, day_index, day_count)
    reference_by_day = daily_sums(reference_losses, day_index, day_count)
    rng = np.random.default_rng(42)
    results = np.full((replicates, len(METRICS)), np.nan)
    for row in results:
        starts = rng.integers(day_count, size=(day_count + 6) // 7)
        sampled = ((starts[:, None] + np.arange(7)) % day_count).ravel()[:day_count]
        weights = np.bincount(sampled, minlength=day_count)
        total = weights @ counts
        if total == 0:
            continue
        up = weights @ positives
        auc_difference = np.nan
        if 0 < up < total:
            auc_difference = roc_auc_score(event, probability, sample_weight=weights[day_index]) - 0.5
        model = metrics_from_losses(weights @ model_by_day / total, auc_difference)
        reference = metrics_from_losses(weights @ reference_by_day / total, 0)
        row[:] = model - reference
    low, high = np.nanpercentile(results, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "metric": METRICS, "lower_95": low, "upper_95": high,
        "valid_replicates": np.isfinite(results).sum(axis=0),
    })


def run(holdout):
    # Include December 2025 as causal context for a holdout-only run.
    months = MONTHS.append(HOLDOUT) if holdout else MONTHS
    features = features_for_months(months, [])
    start = MONTHS[0].start_time.tz_localize("UTC")
    train, train_size, train_coverage = select_rows(features, start, TRAIN_END)
    models = fit_models(train, train_size)
    split, eval_start, eval_end = ("2026", START, END) if holdout else ("2025", TRAIN_END, START)
    test, test_size, test_coverage = select_rows(features, eval_start, eval_end)
    scores, *details = evaluate(models, test, test_size)
    scores["train_rows"] = len(train)
    scores["evaluation_rows"] = len(test)
    coverage = pd.DataFrame([
        {"split": "2023-2024", **train_coverage}, {"split": split, **test_coverage},
    ])
    print(coverage.to_string(index=False), flush=True)
    print(scores.to_string(index=False), flush=True)
    if holdout:
        intervals = bootstrap(test_size, *details, eval_start, eval_end)
        scores = scores.merge(intervals, on="metric", validate="one_to_one")
        print(intervals.to_string(index=False), flush=True)
    report = ROOT / "reports"
    scores.to_csv(report / f"movement_{split}_scores.csv", index=False)
    coverage.to_csv(report / f"movement_{split}_coverage.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-2025", action="store_true", help="Use only 2023-2025 data")
    mode.add_argument("--open-2026-holdout", action="store_true", help="Run frozen 2026 scoring")
    run(parser.parse_args().open_2026_holdout)


if __name__ == "__main__":
    main()
