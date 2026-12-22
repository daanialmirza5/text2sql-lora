# text2sql-lora

[![CI](https://github.com/daanialmirza5/text2sql-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/daanialmirza5/text2sql-lora/actions/workflows/ci.yml)

Does a small fine-tune help, and by how much? This repo fine-tunes **Qwen3-0.6B** with
LoRA to turn questions into SQLite queries, then compares it with the same model before
fine-tuning and with **Qwen3-1.7B** (about three times larger, not fine-tuned).

Everything runs on free GitHub Actions CPU runners: no GPU and no paid API.
Predictions are scored by **running** the SQL, not by comparing strings.

## Result

**After LoRA training on 4,000 examples (2.6 hours on a 4-core CPU), Qwen3-0.6B goes from
55.9% to 85.6% execution accuracy on 1,000 test questions about tables it never saw in
training, and beats the untuned Qwen3-1.7B (65.6%).**

| System | Execution accuracy (95% CI) | Exact match | Invalid or failing SQL |
|---|---|---|---|
| base-0.6b | 55.9% (52.8 to 59.0) | 37.4% | 4.4% |
| **lora-0.6b** | **85.6% (83.4 to 87.7)** | 74.0% | 1.5% |
| base-1.7b | 65.6% (62.6 to 68.6) | 45.9% | 2.7% |

Paired differences (same questions): LoRA vs base 0.6B **+29.7 points** (95% CI +26.5 to
+32.9; 324 questions right only with LoRA, 27 only without); LoRA vs base 1.7B **+20.0
points** (+16.9 to +23.1).

| Query type | n | base-0.6b | lora-0.6b | base-1.7b |
|---|---|---|---|---|
| aggregate | 275 | 40.7% | 80.4% | 44.7% |
| filter only | 689 | 63.7% | 90.6% | 75.2% |
| join | 22 | 0.0% | 18.2% | 27.3% |
| group/order | 4 | 50.0% | 50.0% | 75.0% |
| nested | 10 | 60.0% | 50.0% | 60.0% |

What the adapter learned, judging from the predictions it fixes:

- **The dataset's conventions more than SQL itself.** The base models often write valid SQL
  that answers a slightly different question: a reformatted value (`'2023-05-26'` for
  "may 26"), a shortened one (`'Texas'` for "texas stadium"), a missing aggregate (`total`
  where the label says `MAX(total)`), or the two columns of a "team 1 / team 2" table
  swapped. The adapter learns how this dataset's labels are written.
- **Joins stay weak.** Most test questions are single-table (WikiSQL-style); on the 22 join
  questions the tuned model gets 18%, below the larger untuned model. Group/order and
  nested queries are too few (4 and 10) to read anything into.
- **Not measured:** how much of the gain carries over to other text-to-SQL benchmarks
  (Spider, BIRD) or to real databases.

Training: 250 optimizer steps, validation loss on the answers 0.964 → 0.056, peak memory
5.9 GB. Files: [results/report.md](results/report.md),
[results/metrics.json](results/metrics.json),
[results/train_log.json](results/train_log.json), every prediction in
[results/predictions/](results/predictions/), the run:
[Experiment #50950665770](https://github.com/daanialmirza5/text2sql-lora/actions/runs/50950665770).
The adapter is attached to the [v1.0 release](https://github.com/daanialmirza5/text2sql-lora/releases/tag/v1.0).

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
  test examples where the gold query does return rows (87%) and the accuracy on those
  examples alone (base 0.6B 56.2%, LoRA 85.0%, base 1.7B 65.4%).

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

Three things it took to make that work on free runners:

- **float32, not bfloat16.** Runners are assigned different CPUs. On an AMD EPYC 7763, which
  has no hardware bfloat16, PyTorch emulates it: one 5-hour run got through 96 examples.
  In float32 the same machine trains at 0.41 examples/s (0.42 on the AMD EPYC 9V45 that ran
  the final run), so `--bf16` now falls back to float32 unless the CPU has AVX-512 BF16 or AMX.
- **Output layer only where there is a label.** Qwen3's vocabulary is 151,936 tokens wide;
  computing it only at answer positions (checked against the model's own loss on the first
  batch) cut peak memory in a short test from 11.7 GB to 8.4 GB. An earlier 5-hour run had
  lost its runner, most likely to memory.
- **Gradient checkpointing.** In float32 a long batch held 13.5 GB of a 16 GB runner; with
  checkpointing the full run peaked at 5.9 GB.

## Run it

```bash
pip install -r requirements-dev.txt && pytest -q          # unit tests, no torch needed
python -m t2s.data --out data                             # pinned download + schema split

pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-train.txt
python -m t2s.train --examples 4000 --max-minutes 270 --grad-checkpointing
python -m t2s.generate --name lora-0.6b --adapter out/lora
python -m t2s.generate --name base-0.6b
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
