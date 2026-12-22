# Results

Test set: 1000 examples whose schemas never appear in training.

| System | Execution accuracy (95% CI) | Exact match | Invalid or failing SQL |
|---|---|---|---|
| base-0.6b | 55.9% (52.8% to 59.0%) | 37.4% | 4.4% |
| lora-0.6b | 85.6% (83.4% to 87.7%) | 74.0% | 1.5% |
| base-1.7b | 65.6% (62.6% to 68.6%) | 45.9% | 2.7% |

**lora-0.6b vs base-0.6b:** +29.7 points (95% CI +26.5 to +32.9); right only in lora-0.6b: 324, right only in base-0.6b: 27.

**lora-0.6b vs base-1.7b:** +20.0 points (95% CI +16.9 to +23.1); right only in lora-0.6b: 244, right only in base-1.7b: 44.

## By query type (execution accuracy)

| Query type | n | base-0.6b | lora-0.6b | base-1.7b |
|---|---|---|---|---|
| aggregate | 275 | 40.7% | 80.4% | 44.7% |
| filter only | 689 | 63.7% | 90.6% | 75.2% |
| group/order | 4 | 50.0% | 50.0% | 75.0% |
| join | 22 | 0.0% | 18.2% | 27.3% |
| nested | 10 | 60.0% | 50.0% | 60.0% |

The gold query returns rows on at least one generated database for 87.3% of the test set.
On the rest, every query that runs and returns nothing counts as a match, so the table below repeats the main metric on the examples where the test has power.

| System | Execution accuracy where gold returns rows |
|---|---|
| base-0.6b | 56.2% |
| lora-0.6b | 85.0% |
| base-1.7b | 65.4% |
