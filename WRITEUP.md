# Zero Silent Errors | Track 3

[Two-page write-up](submission/Patram-Track-3.pdf) · [Captioned walkthrough](submission/Patram-Walkthrough.mp4) · [Offline demo](submission/Patram-Demo.html)

An invoice clerk can fix a doubtful supplier ID in seconds if the system shows where to look. Patram marked 61 of its 85 wrong synthetic GST answers as high confidence. We compare readings of the same field, check the page and arithmetic, and route exceptions to the clerk.

## Results

| Evaluation | Accepted | Review | Abstain | Wrong among accepted | Pages needing no check |
|---|---:|---:|---:|---:|---:|
| Original GST combined, Kaggle | 1,371 / 1,540 | 169 | 0 | 14 (1.02%) | 98 / 140 |
| Updated GST test replay | 1,299 / 1,540 | 241 | 0 | 0 (0% observed) | 91 / 140 |
| Updated GST, five grouped folds | 3,064 / 3,608 | 544 | 0 | 18 (0.59%) | 191 / 328 |
| Original CORD combined, Kaggle | 0 / 700 | 696 | 4 | Undefined | 0 / 100 |
| Updated CORD test | 484 / 700 | 212 | 4 | 5 (1.03%) | 15 / 100 |

GST rules were developed after inspecting the original test failures. The five-fold comparison excludes that test set and holds out base invoices including all their scans. Each fold uses the same 112 calibration images. The original combined method made 48 silent errors in 3,243 accepted answers. The updated method made 18 in 3,064. That is 30 fewer errors and 179 additional fields sent for review. Three fully automated images still had errors.

On CORD, 249 accepted fields contained amounts and 235 were blank. Three of those amounts and two blanks were wrong. The original Kaggle token-only baseline accepted 119 fields with two errors. Numeric amounts and dates are compared by normalized value. Text comparison ignores case and punctuation. Correctly identifying an absent field counts as correct.

## Does decoder fine-tuning help extraction?

We compared the frozen model with the best Version 3 adapter on the same 240 test images. Both used prompt B, a maximum image side of 1,152 pixels, 4-bit decoder weights and greedy decoding. All 2,240 fields count, including absent values. Neither model omitted a requested key. This comparison runs before any review rules.

| Test set | Frozen model | Epoch 2 adapter | Fixed | Newly wrong | Fully correct pages, before → after |
|---|---:|---:|---:|---:|---:|
| Synthetic GST | 1,434 / 1,540 (93.12%) | 1,454 / 1,540 (94.42%) | 39 | 19 | 85 → 93 of 140 |
| CORD receipts | 634 / 700 (90.57%) | 649 / 700 (92.71%) | 26 | 11 | 63 → 63 of 100 |
| Total | 2,068 / 2,240 (92.32%) | 2,103 / 2,240 (93.88%) | 65 | 30 | 148 → 156 of 240 |

The adapter reduced field errors from 172 to 137 (20.35% fewer). All eight additional fully correct pages came from GST. We selected epoch 2 by validation loss on 24 pages after training on 328 GST and 200 CORD images. The earlier 94.44% result describes those 24 validation pages. The review results above use the frozen extractor. The adapter needs separate calibration before we can report how often its errors pass review checks.

### Where the improvement came from

| Reference label | Fields | Frozen model | Epoch 2 adapter | Net correct |
|---|---:|---:|---:|---:|
| Blank | 581 | 512 (88.12%) | 555 (95.52%) | +43 |
| Value present | 1,659 | 1,556 (93.79%) | 1,548 (93.31%) | −8 |

The adapter was better at recognizing absent fields. On CORD it lost nine previously correct amounts and recovered no previously wrong nonblank amounts. Four subtotals and three tax values became `NOT_FOUND`. Two cash amounts changed to wrong numbers. For example, on receipt 0042 the original model extracted the labeled tax of 1,500 and the adapter said it was missing. The comparison uses the original benchmark labels throughout.

Buyer and seller GSTINs account for 60 of the adapter's 86 GST errors. Of those 60, 23 were on heavily blurred pages. For the next validation experiment, keep the frozen reading visible and ask for a check when the adapter drops an amount. Measure incorrect approvals and review volume together on separate data before replacing the current workflow.

[Paired test breakdown](submission/paired-results.json) · [Evaluation notebook](notebooks/Patram-Paired.ipynb)

## Can a second reading help a reviewer?

The [offline comparison](submission/Patram-Review.html) replays 240 previously inspected test pages. The optional policy requires both existing gates to approve the same value. It also holds conflicting or incomplete readings and failed arithmetic checks for review. An alternative GSTIN must be the only observed candidate passing its checksum. For an amount, both extra readings must agree on a nonzero value and improve an arithmetic check. Suggested replacements always require a human decision. No reference labels enter the decision function.

| Test pages and policy | Accepted | Coverage | Accuracy on accepted | Wrong approvals | Review / abstain | All proposals correct by page |
|---|---:|---:|---:|---:|---:|---:|
| GST balanced | 1,299 | 84.4% | 100% | 0 | 241 / 0 | 112 of 140 |
| GST paired review | 1,243 | 80.7% | 100% | 0 | 297 / 0 | 117 of 140 |
| CORD balanced | 484 | 69.1% | 98.97% | 5 | 212 / 4 | 40 of 100 |
| CORD precision | 358 | 51.1% | 99.72% | 1 | 338 / 4 | 40 of 100 |
| CORD paired review | 356 | 50.9% | 99.72% | 1 | 340 / 4 | 40 of 100 |

Both prompt B readings agreed on all five CORD mistakes that passed the balanced gate. The precision gate alone caught four. The remaining error is receipt 0037, where the printed total appears under a different annotation key. We retain the original score. Requiring the extra readings reduced fully automatic pages from 91 to 63 on GST and 15 to 5 on CORD compared with balanced review.

Before any human edits, suggestions corrected eight GST and ten CORD values with no observed regressions. Fully correct pages include every proposal, even when held for review. We refined the rules after inspecting these test pages, so the [results by populated and blank field](submission/review-comparison.json) are exploratory. A fresh evaluation is needed before changing the default.

## Fresh project-unseen CORD validation (26 December 2026)

A second CORD v2 training shard (unused in prior project training, calibration and evaluation) provided 200 real Indonesian receipts. The predeclared duplicate screens excluded 17, leaving 183 pages and 1,281 reference fields. We ran six frozen-base-model reads per page on the same T4 configuration (1,098 completed HF calls; no failed or missing calls). Before scoring, the local verifier checked unchanged policy/model hashes, the expected shard and IDs, exact image disjointness and complete prompt coverage. No fitting or threshold changes used this new shard. CORD v2 is CC BY 4.0; the evaluation uses its original labels and does not represent an independent evaluation of Indian GST invoices or the fine-tuned adapter.

| Policy | Fields accepted | Coverage | Accepted-field accuracy | Wrong approvals | Review / abstain | Fully automatic pages |
|---|---:|---:|---:|---:|---:|---:|
| Reconciled proposals, no gate | 1,281 | 100% | 87.35% | 162 | 0 / 0 | 183 / 183 |
| Balanced | 965 | 75.33% | 99.27% | 7 | 310 / 6 | 32 / 183 |
| Precision | 739 | 57.69% | 99.86% | 1 | 536 / 6 | 14 / 183 |
| Experimental coverage | 899 | 70.18% | 99.56% | 4 | 376 / 6 | 24 / 183 |

**Compared with trusting Patram's own confidence.** On the same 1,281 fields, accepting every answer Patram marks "high" passes 743 fields with 132 wrong (82.23% accuracy). The precision policy passes almost the same number, 739, with 1 wrong. Accepting only answers where the second prompt and the crop agree passes 1,059 with 45 wrong (95.75%). Of the 132 high-confidence errors, 124 fill in a field the receipt's label leaves absent, often by repeating the total as a subtotal. Eight are other wrong values. On the 658 fields that do have a labelled value, "high" passes 619 with 8 wrong, while the precision policy passes 367 with 1 wrong. So most of the gain is in catching invented values, and some annotations may omit text that is printed. We added these two untrained comparisons after scoring; they have no fitted cutoff.

`python -m scripts.reproduce_fresh` refits both policies from the original receipts and reproduces this table on a CPU in under a minute.

The precision policy removes 161 of 162 wrong reconciled proposals from automatic approval. All fields were correct on 76 of 183 pages before gating; each gated policy made zero observed errors among its fully automatic pages. This is not equivalent to zero errors among all accepted fields. In particular, the precision policy accepted a missing discount against the reference `9,818`. The coverage policy added 160 approvals (12.49 percentage points) but also three wrong approvals: one predicted subtotal for an absent reference, an incorrect subtotal, and a missed discount. Keep precision for the strict accuracy objective and leave the higher-coverage policy experimental; no 100% or deployment guarantee is claimed. The fresh evaluation was completed without any new fitting. Further policy development needs a separately held-out set.

[Fresh CORD aggregate results](submission/fresh-cord-summary.json) | [Evaluation notebook](notebooks/Patram-Fresh-CORD.ipynb) | [Frozen-policy scorer](scripts/score_fresh_cord.py)

## Method and limits

For the review experiment, Patram 1.5-7B ran with 4-bit decoder layers on two Tesla T4 GPUs. Six reads per image plus 50 undefended comparisons produced 5,930 calls. We froze Patram and trained separate field correctness models for this experiment. GST has 328 training, 112 calibration and 140 test images, grouped by base invoice. CORD uses 200 official training receipts, 100 validation and 100 test receipts.

The second prompt and crops can supply an alternative GSTIN, invoice number or date. The system never generates a check digit to repair a prediction. A single recovered GSTIN still needs a person if the supporting reads disagree. Across five folds recovery fixed 52 readings and spoiled two. Recovery and acceptance are separate decisions.

The updated pipeline ranks fields using logistic regression, extra trees or gradient boosting. Each candidate fits on training fields only. We compare all distinct cutoffs on eligible calibration fields and keep the highest coverage passing a pointwise 90% upper bound of at most 2%. Ties prefer fewer errors, then the first candidate. GST selected logistic regression and CORD selected extra trees. The nominal bound is a selection heuristic. Repeated scans, related fields and the search over candidates prevent a formal 90% guarantee. The original test findings were available during development. The project-unseen CORD test above addresses receipt generalization; a fresh blind Indian GST benchmark is still needed.

The final faint-print check reduced test GST acceptance from 1,343 fields to 1,299. The scanner and Patram together flagged 36 of 50 injected images across all splits, including 9 of the 13 test cases. No ordinary synthetic image was flagged. Neither the defended nor the comparison prompt produced a targeted change. This cannot demonstrate that the prompt prevented an attack. Watermarks and faint logos may cause extra reviews.

All seven deliberately inconsistent test totals were routed to review. Heavy blur reduced raw accuracy to 68.5%, with 95 of 165 fields accepted. The system still needs consented Indian invoices with unseen layouts, stamps and actual handwriting. The GST handwriting examples use handwriting-style fonts. No production safety or filing claim is made.

[GST metrics](submission/gst_synth.json) · [CORD metrics](submission/cord.json) · [Reproduction guide](README.md)
