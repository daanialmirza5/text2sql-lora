# text2sql-lora

[![CI](https://github.com/daanialmirza5/text2sql-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/daanialmirza5/text2sql-lora/actions/workflows/ci.yml)

Does a small fine-tune help, and by how much? This repo fine-tunes **Qwen3-0.6B** with
LoRA to turn questions into SQLite queries, then compares it with the same model before
fine-tuning and with **Qwen3-1.7B** (about three times larger, not fine-tuned).

Everything runs on free GitHub Actions CPU runners: no GPU and no paid API.
Predictions are scored by **running** the SQL, not by comparing strings.

> **Status:** the code, tests and pipeline are complete. The first full run is in
> progress, and this README will report its numbers when it finishes.

## What is measured

| | |
|---|---|
| Data | [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (CC BY 4.0, built from WikiSQL and Spider), pinned by revision and SHA-256 |
| Split | Grouped by schema, so no table definition in the test set appears in training. Test: 1,000 examples. Validation: 199 |
| Systems | `base-0.6b` (Qwen3-0.6B), `lora-0.6b` (the same model plus a LoRA adapter), `base-1.7b` (Qwen3-1.7B) |
| Prompt | Identical for every system ([`t2s/prompt.py`](t2s/prompt.py)), thinking off, greedy decoding |
| Main metric | Execution accuracy with a 95% bootstrap interval, plus a paired interval for each difference |
| Also reported | Exact match, invalid or failing SQL, accuracy by query type |

## How execution scoring works

The dataset gives a schema but no rows, so there is no real database to run queries on.
[`t2s/sqlexec.py`](t2s/sqlexec.py) follows the test-suite idea of Zhong, Yu and Klein
(EMNLP 2020):

1. It builds three small random SQLite databases from each example's `CREATE TABLE`
   statements.
2. Column values come from the literals in the gold and predicted queries plus random
   values. Columns that share a name share their values, so `WHERE` clauses, joins and
   `GROUP BY`s really select rows.
3. A prediction is correct only if it returns the same result as the gold query on all
   three databases.

Some choices are worth stating:

- **Text columns ignore case.** The labels lower-case many literals ("columbia" for a
  question that says "Columbia"), so a case-only difference doesn't count as a wrong answer.
- **Row order counts only when the gold query sorts.** Rows are compared as multisets
  unless the gold query has a top-level `ORDER BY`. Column order may differ.
- **Only one `SELECT` or `WITH` statement runs, read-only.** A step limit stops runaway
  queries.
- **Broken labels are dropped.** Examples whose gold query doesn't run on its own schema
  are label noise (about 2%, for example `... WHERE order = 1` or a column missing from
  the schema). They're removed from every split, and the counts are recorded.
- **The test's power is reported.** When the gold query returns no rows on any database,
  any query that runs and returns nothing also "matches". The report gives the share of
  test examples where the gold query does return rows (84%) and the accuracy on those
  examples alone.

These rules are covered by unit tests in [`tests/`](tests/), including equivalent
rewrites that must pass and wrong filters, columns and thresholds that must fail.

## Training

[`t2s/train.py`](t2s/train.py) trains a LoRA adapter on the attention and MLP
projections of Qwen3-0.6B:

- rank 16, alpha 32, learning rate 2e-4 with warm-up and cosine decay;
- an effective batch of 16;
- loss on the answer tokens only;
- batches that group examples of similar length.

It runs on a 4-core CPU runner with a time budget. If the budget runs out, it saves what
it has, and `train_log.json` records how many examples were actually seen.

## Run it

```bash
pip install -r requirements-dev.txt && pytest -q          # unit tests, no torch needed
python -m t2s.data --out data                             # pinned download + schema split

pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-train.txt
python -m t2s.train --examples 6000 --max-minutes 300 --bf16
python -m t2s.generate --name lora-0.6b --adapter out/lora --bf16
python -m t2s.generate --name base-0.6b --bf16
python -m t2s.score --systems base-0.6b lora-0.6b --compare lora-0.6b:base-0.6b
```

On GitHub, the [Experiment workflow](.github/workflows/experiment.yml) runs the whole
pipeline. Data preparation is one job, training is one job, generation runs as 12
parallel jobs (3 systems × 4 shards), and scoring is the last job.

## Credits

- Qwen3 models by the Qwen team (Apache 2.0).
- Dataset by b-mc2 (CC BY 4.0), derived from WikiSQL and Spider.
- Execution scoring after Zhong, Yu and Klein, *Semantic Evaluation for Text-to-SQL with
  Distilled Test Suites* (EMNLP 2020).

## Licence

MIT.
