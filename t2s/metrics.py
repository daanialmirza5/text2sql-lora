"""Exact match, query categories and bootstrap confidence intervals."""
from __future__ import annotations

import random
import re

_SPACE_AROUND = re.compile(r"\s*([(),=<>!*+\-/])\s*")


def normalize_sql(sql: str) -> str:
    s = (sql or "").strip().rstrip(";").replace('"', "'")
    s = " ".join(s.split()).lower()
    return _SPACE_AROUND.sub(r"\1", s)


def exact_match(gold: str, pred: str) -> bool:
    return normalize_sql(gold) == normalize_sql(pred)


def category(gold_sql: str) -> str:
    """A coarse difficulty bucket from the gold query (first match wins)."""
    s = gold_sql.upper()
    if s.count("SELECT") > 1:
        return "nested"
    if " JOIN " in s:
        return "join"
    if "GROUP BY" in s or "ORDER BY" in s:
        return "group/order"
    if any(f in s for f in ("COUNT(", "MAX(", "MIN(", "AVG(", "SUM(")):
        return "aggregate"
    return "filter only"


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap_ci(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for mean(a) - mean(b) over the same examples."""
    assert len(a) == len(b)
    return bootstrap_ci([x - y for x, y in zip(a, b, strict=True)], n=n, seed=seed)
