"""Download the pinned dataset and split it by schema.

    python -m t2s.data --out data

b-mc2/sql-create-context (CC BY 4.0) has 78,577 question / CREATE TABLE / SQL triples
built from WikiSQL and Spider. It has one split, so this script makes three. Examples
are grouped by their schema text and the groups are ordered by a hash, so no schema in
the test or validation set appears in training. All three splits keep only examples
whose gold query runs on its own schema (about 2% do not: invalid SQL in the labels).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from .sqlexec import execution_match

REPO = "b-mc2/sql-create-context"
REVISION = "9d80a6a118b838d9defc3798d659a54a2ac2ff37"
FILE = "sql_create_context_v4.json"
SHA256 = "280961458ccb74731104ae9af715797a0332327a33a210120a6884085a5c03f0"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILE}"
USER_AGENT = "text2sql-lora/0.1"


def download(cache: Path) -> list[dict]:
    path = cache / FILE
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        part = path.with_suffix(".part")
        part.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        part.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{path} sha256 {digest} != pinned {SHA256}")
    return json.loads(path.read_text(encoding="utf-8"))


def schema_key(context: str) -> str:
    return hashlib.sha256(" ".join(context.split()).lower().encode()).hexdigest()


def split(rows: list[dict], n_test: int, n_val: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    seen, unique = set(), []
    for r in rows:
        k = (r["question"].strip(), r["context"].strip())
        if k not in seen:
            seen.add(k)
            unique.append(r)
    groups: dict[str, list[dict]] = {}
    for r in unique:
        groups.setdefault(schema_key(r["context"]), []).append(r)
    test, val, train = [], [], []
    dropped = {"duplicates": len(rows) - len(unique), "gold_does_not_run": 0}
    for key in sorted(groups):
        for r in groups[key]:
            target = test if len(test) < n_test else val if len(val) < n_val else None
            if target is None:
                train.append(r)
                continue
            if not execution_match(r["context"], r["answer"], r["answer"]).correct:
                dropped["gold_does_not_run"] += 1
                continue
            target.append(r)
    # A group that straddles a boundary must not leak: move such groups to the earlier split.
    test_keys = {schema_key(r["context"]) for r in test}
    val_keys = {schema_key(r["context"]) for r in val}
    val = [r for r in val if schema_key(r["context"]) not in test_keys]
    train = [r for r in train if schema_key(r["context"]) not in test_keys | val_keys]
    # Training examples whose gold query does not run on its schema are label noise.
    clean = [r for r in train if execution_match(r["context"], r["answer"], r["answer"]).correct]
    dropped["train_gold_does_not_run"] = len(train) - len(clean)
    return clean, val, test, dropped


def write_jsonl(path: Path, rows: list[dict], prefix: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows):
            rec = {"id": f"{prefix}-{i:05d}", "question": r["question"], "context": r["context"], "answer": r["answer"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = download(args.cache)
    train, val, test, dropped = split(rows, args.n_test, args.n_val)
    random.Random(args.seed).shuffle(train)  # training order; the trainer reads a prefix
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", train, "train")
    write_jsonl(args.out / "val.jsonl", val, "val")
    write_jsonl(args.out / "test.jsonl", test, "test")
    stats = {"source": f"{REPO}@{REVISION}", "rows": len(rows), "train": len(train), "val": len(val),
             "test": len(test), "dropped": dropped}
    (args.out / "split.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
