"""Validation selection and label-join statistics for the frozen benchmark."""

import csv
import io
import math
import statistics

import numpy as np


def choose(candidates):
    return min(candidates, key=lambda candidate: statistics.mean(candidate["scores"]))


def tsv_rows(data, header):
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), delimiter="\t", strict=True)
    if next(reader, None) != list(header):
        raise ValueError(f"Expected TSV header {header}")
    for row in reader:
        if len(row) != len(header):
            raise ValueError("Unexpected TSV field count")
        yield row


def tsv_bytes(header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def keyed(pairs, expected=None, *, complete=False):
    result = {}
    for key, value in pairs:
        if not key or key in result:
            raise ValueError(f"Empty or duplicate ID {key!r}")
        if expected is not None and key not in expected:
            raise ValueError(f"Unexpected or unknown ID {key}")
        result[key] = value
    if complete and result.keys() != set(expected):
        raise ValueError("Incomplete ID join")
    return result


def common_ids(expected, predictions):
    cohort = set(expected)
    for values in predictions:
        cohort.intersection_update(key for key, value in values.items() if math.isfinite(value))
    if not cohort:
        raise ValueError("No common successful predictions")
    return sorted(cohort)


def score_vectors(labels, predictions):
    expected, actual = np.asarray(labels, dtype=float), np.asarray(predictions, dtype=float)
    if expected.shape != actual.shape or expected.ndim != 1 or not len(expected):
        raise ValueError("Expected two nonempty aligned vectors")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Scores require finite labels and predictions")
    residuals = actual - expected
    mse = float(np.mean(residuals ** 2))
    return {"mae": float(np.mean(np.abs(residuals))), "rmse": math.sqrt(mse),
            "r2": 1 - mse / float(np.var(expected)) if np.ptp(expected) else None}


def independent_scores(labels, predictions):
    n = len(labels)
    mean = math.fsum(labels) / n
    errors = [p - y for y, p in zip(labels, predictions, strict=True)]
    sse = math.fsum(e * e for e in errors)
    sst = math.fsum((y - mean) ** 2 for y in labels)
    return {"mae": math.fsum(abs(e) for e in errors) / n, "rmse": math.sqrt(sse / n),
            "r2": 1 - sse / sst if min(labels) != max(labels) else None}


def bootstrap(differences, components, settings):
    grouped = {}
    for molecule_id, value in sorted(differences.items()):
        grouped.setdefault(components[molecule_id], []).append(value)
    groups = [grouped[key] for key in sorted(grouped)]
    totals = np.array([math.fsum(group) for group in groups])
    counts = np.array([len(group) for group in groups])
    generator = np.random.Generator(np.random.PCG64(settings["seed"]))
    draws = generator.integers(0, len(groups), size=(settings["replicates"], len(groups)))
    estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.quantile(estimates, settings["quantiles"])
    return {"point": float(totals.sum() / counts.sum()), "lower": float(lower), "upper": float(upper),
            "molecules": len(differences), "components": len(groups), "settings": settings}
