"""Score every system's predictions and write results/metrics.json and results/report.md.

    python -m t2s.score --preds preds --systems base-0.6b lora-0.6b base-1.7b --compare lora-0.6b:base-0.6b
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import bootstrap_ci, category, exact_match, paired_bootstrap_ci
from .sqlexec import execution_match


def load_preds(preds: Path, name: str) -> dict[str, dict]:
    out = {}
    for p in sorted(preds.glob(f"{name}-shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def load_meta(preds: Path, name: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(preds.glob(f"{name}-shard*.meta.json"))]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--preds", type=Path, default=Path("preds"))
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="pairs a:b, reports exec(a) - exec(b)")
    ap.add_argument("--train-log", type=Path, default=None)
    ap.add_argument("--split", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=None, help="score only the first N test examples (smoke runs)")
    args = ap.parse_args()

    test = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    test = test[: args.limit] if args.limit else test
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions").mkdir(exist_ok=True)

    per_system: dict[str, dict] = {}
    per_example: dict[str, list[float]] = {}
    statuses: dict[str, dict[str, str]] = {}
    power = None
    for name in args.systems:
        preds = load_preds(args.preds, name)
        missing = [r["id"] for r in test if r["id"] not in preds]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} test examples have no prediction (first: {missing[0]})")
        exec_hits, em_hits, status_count = [], [], Counter()
        by_cat: dict[str, list[float]] = defaultdict(list)
        nonempty_hits, nonempty_n = [], 0
        statuses[name] = {}
        with (args.out / "predictions" / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in test:
                p = preds[r["id"]]
                res = execution_match(r["context"], r["answer"], p["sql"])
                hit = 1.0 if res.correct else 0.0
                exec_hits.append(hit)
                em_hits.append(1.0 if exact_match(r["answer"], p["sql"]) else 0.0)
                status_count[res.status] += 1
                by_cat[category(r["answer"])].append(hit)
                statuses[name][r["id"]] = res.status
                if res.gold_nonempty_dbs:
                    nonempty_n += 1
                    nonempty_hits.append(hit)
                f.write(json.dumps({"id": r["id"], "sql": p["sql"], "status": res.status}, ensure_ascii=False) + "\n")
        power = nonempty_n / len(test)
        n = len(test)
        lo, hi = bootstrap_ci(exec_hits)
        meta = load_meta(args.preds, name)
        per_example[name] = exec_hits
        per_system[name] = {
            "execution_accuracy": sum(exec_hits) / n,
            "execution_accuracy_ci95": [lo, hi],
            "exact_match": sum(em_hits) / n,
            "execution_accuracy_when_gold_returns_rows": sum(nonempty_hits) / max(1, len(nonempty_hits)),
            "status_counts": dict(status_count),
            "by_category": {c: {"n": len(v), "execution_accuracy": sum(v) / len(v)} for c, v in sorted(by_cat.items())},
            "generation_seconds": round(sum(m["seconds"] for m in meta), 1),
            "model": meta[0]["model"] if meta else None,
            "adapter": meta[0]["adapter"] if meta else None,
        }

    comparisons = {}
    for pair in args.compare:
        a, b = pair.split(":")
        lo, hi = paired_bootstrap_ci(per_example[a], per_example[b])
        fixed = sum(1 for x, y in zip(per_example[a], per_example[b], strict=True) if x > y)
        broken = sum(1 for x, y in zip(per_example[a], per_example[b], strict=True) if x < y)
        comparisons[pair] = {
            "difference": per_system[a]["execution_accuracy"] - per_system[b]["execution_accuracy"],
            "difference_ci95": [lo, hi], f"right_only_in_{a}": fixed, f"right_only_in_{b}": broken,
        }

    train_log = json.loads(args.train_log.read_text()) if args.train_log and args.train_log.exists() else None
    split = json.loads(args.split.read_text()) if args.split and args.split.exists() else None
    metrics = {"test_examples": len(test), "gold_returns_rows_on_some_db": power, "systems": per_system,
               "comparisons": comparisons, "split": split,
               "training": {k: v for k, v in train_log.items() if k != "log"} if train_log else None}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if train_log:
        (args.out / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")

    lines = ["# Results", "", f"Test set: {len(test)} examples whose schemas never appear in training.", "",
             "| System | Execution accuracy (95% CI) | Exact match | Invalid or failing SQL |", "|---|---|---|---|"]
    for name, m in per_system.items():
        bad = m["status_counts"].get("pred_invalid", 0) + m["status_counts"].get("pred_error", 0)
        lo, hi = m["execution_accuracy_ci95"]
        lines.append(f"| {name} | {pct(m['execution_accuracy'])} ({pct(lo)} to {pct(hi)}) | {pct(m['exact_match'])} | "
                     f"{pct(bad / len(test))} |")
    for pair, c in comparisons.items():
        a, b = pair.split(":")
        lo, hi = c["difference_ci95"]
        lines += ["", f"**{a} vs {b}:** {100 * c['difference']:+.1f} points "
                  f"(95% CI {100 * lo:+.1f} to {100 * hi:+.1f}); "
                  f"{c[f'right_only_in_{a}']} examples right only in {a}, {c[f'right_only_in_{b}']} right only in {b}."]
    cats = sorted({c for m in per_system.values() for c in m["by_category"]})
    lines += ["", "## By query type (execution accuracy)", "",
              "| Query type | n | " + " | ".join(per_system) + " |", "|---|---|" + "---|" * len(per_system)]
    for c in cats:
        n = next(m["by_category"][c]["n"] for m in per_system.values() if c in m["by_category"])
        cells = " | ".join(pct(m["by_category"].get(c, {}).get("execution_accuracy", 0)) for m in per_system.values())
        lines.append(f"| {c} | {n} | {cells} |")
    lines += ["", f"The gold query returns rows on at least one generated database for {pct(power)} of the test set.",
              "On the rest, every query that runs and returns nothing counts as a match, so the table below "
              "repeats the main metric on the examples where the test has power.", "",
              "| System | Execution accuracy where gold returns rows |", "|---|---|"]
    for name, m in per_system.items():
        lines.append(f"| {name} | {pct(m['execution_accuracy_when_gold_returns_rows'])} |")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
