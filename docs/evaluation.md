# How the results were measured

## The question

A silent error is a wrong field marked **accept**. We report two numbers together, because either one alone is easy to make look good:

- **Accuracy on accepted:** how many accepted fields are right.
- **Coverage:** how many of all fields were accepted.

Correctly saying that a field is absent counts as a correct answer. Fields that are held for review are never counted as errors or as successes.

## Three levels of evidence

| Evidence | What it can show | Read it as |
|---|---|---|
| 183 unseen receipts | Rules frozen first, then scored once | The strongest result here |
| Five folds on GST invoices | Rules tested on invoices not used to fit them, but designed after we saw errors on the test set | Good evidence, not independent |
| The GST and CORD test sets | We looked at mistakes here while improving the rules | Shows the behaviour, not a forecast |

## Baselines

1. **Accept everything** Patram answers.
2. **Trust Patram's own "high" confidence.**
3. **Accept only when the readings agree.**
4. **One signal at a time:** abstention, stated confidence, token probabilities, agreement or rules, each with its own trained scorer in `evaluate.py`.

## Reproduce it

All of this runs on a CPU from saved Patram replies.

```bash
python -m pip install -r requirements-replay.txt
python -m scripts.reproduce_fresh   # the 183 unseen receipts
python -m scripts.reproduce         # GST and CORD test sets
python -m scripts.build_figures     # the charts in the technical report
```

The first two stop with an error if any released count differs.

| File | Contents |
|---|---|
| `submission/fresh-cord-summary.json` | Counts for the 183 unseen receipts |
| `submission/gst_synth.json`, `submission/cord.json` | Counts for the two test sets, by condition and field |
| `submission/gst_synth_test.jsonl`, `submission/cord_test.jsonl` | Every test decision, with the label |
| `submission/Patram-Replay.zip`, `submission/Fresh-CORD-Replies.zip` | Patram's saved replies |

## What we would not claim

The rate on accepted answers is an observation on these documents. It is not a guarantee for other layouts, and it says nothing yet about real Indian invoices.
