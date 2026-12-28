# Decision policy

Every field gets one status, decided in this order. The first match wins.

| Order | Condition | Status |
|---:|---|---|
| 1 | Patram could not read it | **abstain** |
| 2 | The page contains text that gives instructions | **review**, every field |
| 3 | GST amounts do not add up to the total | **review**, the amounts |
| 4 | The first reading left it out, or a recovered value is not confirmed twice | **review** |
| 5 | A GSTIN fails its checks, or readings give two different valid GSTINs | **review** |
| 6 | An invoice number is not confirmed by both the second reading and a crop | **review** |
| 7 | No other reading confirms an amount | **review** |
| 8 | The score is below the frozen threshold | **review** |
| 9 | Otherwise | **accept** |

On GST pages, unusually pale printing also moves every accepted field to review. That catches near-invisible text without having to read it. The full code is `decide()` in [`zse/gate.py`](../zse/gate.py) and `hold_reason()` in [`zse/reconcile.py`](../zse/reconcile.py).

## Two policies

| | Balanced | Precision |
|---|---|---|
| Scorer | The best of logistic regression, extra trees and gradient boosting | A blend of 12 models |
| Threshold | The most coverage whose 90% upper bound on error is at most 2% on calibration data | Only scores above the highest-scoring calibration mistake |
| 183 unseen receipts | 965 accepted, 7 wrong (99.27%) | 739 accepted, 1 wrong (99.86%) |
| Use it when | Reviewers' time matters most | A wrong value costs more than a check |

The website uses the balanced policy.

## How the threshold is chosen

Scorers are trained on training pages. The threshold is then chosen on separate calibration pages. For each possible cutoff we count accepted and wrong fields and compute a one-sided Clopper-Pearson upper bound on the error rate. The bound is a selection rule, not a promise: fields on one page are related, and several scans come from the same invoice.

## Recovering a value

A value may change only to something Patram actually read:

- **GSTIN:** the first reading fails its check, and exactly one other reading passes.
- **Invoice number or date:** the second reading and every crop that shows the field agree with each other and differ from the first reading.

Across five folds of GST data, recovery fixed 52 readings and spoiled 2. A recovered value still goes to a person unless two readings support it.
