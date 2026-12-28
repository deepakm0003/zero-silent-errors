# Architecture

![A document is read six times by Patram, the readings are compared and checked by code, and a scorer marks each field accept, review or abstain](images/system-design.svg)

Patram does all of the document reading. Everything after that is ordinary code and a small scorer that never sees the page.

## One page, step by step

1. **Open the file.** `live.py` turns a photo, scan, multi-page TIFF or PDF into upright RGB pages.
2. **Resize.** `zse/client.py` limits the longest side to 1,754 pixels. It also makes two enlarged crops: the top 55% and the bottom 60% of the page, overlapping, at 1.6 times the size.
3. **Ask Patram six times.** The [six prompts](prompts.md) are sent separately. If any call fails, the page fails. A missing signal is never treated as a good one.
4. **Parse the replies.** `zse/parsing.py` reads JSON and `key: value` lines and normalises amounts, dates, GSTINs and text.
5. **Recover a misread value, if Patram read a better one.** `zse/reconcile.py` may take a GSTIN, invoice number or date from another reading. It never makes a value up.
6. **Check with rules.** `zse/validators.py` applies the [field checks](fields-and-rules.md).
7. **Score each field.** `zse/features.py` turns the evidence into numbers and the frozen scorer estimates how likely the value is to be right.
8. **Decide.** `zse/gate.py` applies the hard holds first and the threshold last. See the [decision policy](decision-policy.md).

`zse/pipeline.py` ties these together: `read_document()` for a new page, `judge()` for replies that were already collected.

## Main parts

| Part | Files | Job |
|---|---|---|
| Reading | `zse/client.py`, `zse/prompts.py` | Talk to Patram through Transformers or vLLM |
| Evidence | `zse/parsing.py`, `zse/features.py`, `zse/reconcile.py`, `zse/validators.py`, `zse/gst.py`, `zse/scan.py` | Compare readings, apply rules, find faint print |
| Decision | `zse/gate.py`, `zse/precision.py` | Score, threshold and hard holds |
| Website | `app.py`, `live.py`, `report.py`, `web/` | Pages, upload queue and PDF report |
| Evaluation | `evaluate.py`, `scripts/`, `benchmarks/`, `data_gen/` | Collect replies, fit, score and reproduce |

## Why replies are cached

Reading is slow and needs a GPU. Scoring is fast and does not. Every Patram reply is saved with its token probabilities, so all published tables can be rebuilt on a laptop from the same replies. `scripts/reproduce.py` and `scripts/reproduce_fresh.py` do that and stop if any decision differs from the release.
