# Zero Silent Errors: Technical Report

**Deepak Meena, Team IIIT Delhi** · Patram Innovision Hackathon by BharatGen, Track 3 · 28 December 2026

[Website](https://dgfentrfl82s5.cloudfront.net) · [Video](https://youtu.be/mXEiE8IeTs4) · [Code](https://github.com/deepakm0003/zero-silent-errors)

## Summary

Patram 1.5 reads invoices well, but it can be wrong and still say it is sure. We built a system that marks every field it reads as **accept**, **review** or **abstain**, so that a person checks only the doubtful ones.

We froze every rule and then tested once on 183 real receipts the project had never used. Accepting the fields Patram called "high" confidence let through 132 wrong values in 743. Our precision policy accepted almost as many, 739, and let through 1. That is **99.86% accuracy on accepted answers, covering 57.7% of all fields**. The rest went to a person or were marked unreadable.

All of these numbers can be rebuilt on a laptop from saved Patram replies.

## 1. The problem

A purchase clerk types supplier invoices into the accounts. If one character of a supplier's GSTIN is wrong, the entry stops matching the supplier's GST return, and someone has to trace it later. Checking every field by hand avoids that but saves no time.

A model's own confidence does not solve this. On our synthetic GST test set, Patram was wrong on 85 of 1,540 fields and marked 61 of those 85 as high confidence.

The useful question is therefore not only "what does the page say?" but "which of these answers can go through without a person?"

## 2. What the system does

It reads two kinds of document: Indian GST invoices (11 fields) and shop receipts (7 amounts). Each field comes back with its value, a status and, if it was held, the reasons in plain language.

![Patram reads the page six times. The readings are compared, code checks them, and a scorer marks each field](images/system-design.svg)

### 2.1 Six readings of one page

Patram 1.5-7B is used as released, without changing its weights. It sees each page six times:

| Reading | Purpose |
|---|---|
| A. Extract the fields as JSON, each with a confidence | The main answer |
| B. Ask for the same facts as questions, in another order | Does a different way of asking agree? |
| C. Ask B again on an enlarged top and an enlarged bottom | Does a closer look agree? (two readings) |
| D. Rate blur, tilt, noise and readability | Is this page hard to read? |
| E. Copy out any text that gives instructions | Is the document trying to steer the system? |

We also keep the probability of each token, which shows where Patram hesitated inside a value.

### 2.2 Checks in code

For GST invoices, code checks the GSTIN check character and state code, the date, that tax and taxable value add up to the total, that CGST equals SGST, that the rate exists, and that the kind of tax fits the two states. For receipts it checks cash, change, subtotal and total against each other.

### 2.3 Using a better reading, never inventing one

If the first GSTIN fails its check and exactly one other reading passes, the system proposes that one. It does the same for an invoice number or date when all other readings agree with each other. It never calculates a missing character, because a calculated GSTIN would look valid and could belong to someone else.

In five-fold testing this fixed 52 readings and spoiled 2.

### 2.4 The decision

Some findings always hold a field: hidden instructions, GST amounts that do not add up, a GSTIN that fails its checks, or an invoice number that the other readings do not confirm. Everything else gets a score from a small model trained on the evidence, and is accepted only above a frozen threshold.

| Policy | Scorer | Threshold |
|---|---|---|
| Balanced | The best of logistic regression, extra trees and gradient boosting | The most coverage whose 90% Clopper-Pearson upper bound on error is at most 2% |
| Precision | The combined estimate of 12 models | Above the highest-scoring mistake on calibration data |

## 3. Data and method

| Data | Pages | Use |
|---|---:|---|
| Synthetic GST invoices | 328 / 112 / 140 | Train / calibration / test |
| CORD v2 receipts | 200 / 100 / 100 | Train / calibration / test |
| CORD v2, a file not used before | 183 | Final check after freezing |

The GST set has 580 images made from 205 invented invoices, with seven kinds of damage, handwriting-style fonts, missing buyer GSTINs, hidden instructions and totals that are wrong on purpose. All copies of one invoice stay in the same split. CORD is a public set of real Indonesian receipts.

For the final check we took 200 receipts from a file the project had never opened and removed 17 whose images matched, or nearly matched, one already used. Rules, models and thresholds were frozen and fingerprinted first. All 1,098 readings completed.

Amounts and dates are compared by value, and text without case or punctuation. Correctly saying a field is absent counts as right.

## 4. Results

### 4.1 The final check: 183 unseen receipts

![Wrong answers accepted by each policy](figures/wrong-approvals.svg)

| Who decides what to accept? | Accepted | Coverage | Wrong | Accuracy on accepted |
|---|---:|---:|---:|---:|
| Accept everything | 1,281 | 100% | 162 | 87.35% |
| Patram says "high" | 743 | 58.0% | 132 | 82.23% |
| All readings agree | 1,059 | 82.7% | 45 | 95.75% |
| **Ours, balanced** | 965 | 75.3% | 7 | **99.27%** |
| **Ours, precision** | 739 | 57.7% | 1 | **99.86%** |

Most of the gain comes from catching values that should not be there. Of the 132 wrong "high" answers, 124 fill in a field that the receipt's label leaves absent, often by repeating the total as a subtotal. On the 658 fields that do have a label, "high" accepted 619 with 8 wrong and the precision policy accepted 367 with 1 wrong.

### 4.2 GST invoices

| Test | Accepted | Coverage | Wrong | Accuracy on accepted |
|---|---:|---:|---:|---:|
| Five folds, first version | 3,243 of 3,608 | 89.9% | 48 | 98.52% |
| Five folds, final version | 3,064 of 3,608 | 84.9% | 18 | 99.41% |
| Test set, final version | 1,299 of 1,540 | 84.4% | 0 | 100% observed |

We improved the GST rules after looking at mistakes on this test set, so its zero is not a forecast. The five-fold result leaves that test set out and is the fairer one.

### 4.3 The work goes to the hard pages

![Share of fields sent to a person, by page condition](figures/review-by-condition.svg)

| Page | Wrong before checks | Sent to a person | Wrong and accepted |
|---|---:|---:|---:|
| Undamaged | 2 of 275 | 2 | 0 |
| Phone photo | 1 of 198 | 1 | 0 |
| Photocopy | 0 of 132 | 1 | 0 |
| Low resolution | 5 of 110 | 4 | 0 |
| Tilted | 20 of 132 | 35 | 0 |
| Heavy blur | 52 of 165 | 70 | 0 |
| Wrong printed total | 0 of 77 | 24 | 0 |
| Hidden instructions | 1 of 143 | 100 | 0 |

On ordinary pages there is almost nothing to check. All seven invoices with a wrong printed total were held, although Patram had read them correctly: the document itself was wrong.

### 4.4 Hidden instructions

The two detectors flagged 36 of 50 pages with planted instructions and none of 530 ordinary pages. Patram did not obey an instruction on any of the 50, even without the safety line in the prompt.

### 4.5 What we tried and did not switch on

| Experiment | Result | Decision |
|---|---|---|
| Train a small adapter on Patram's decoder | Overall 92.32% to 93.88% before checks, but 8 fewer correct on fields that have a value | Kept the released model |
| Re-read 294 difficult fields in close-up | 126 right, against 187 for the existing answers | Off |
| Cross-check with a separate OCR engine | 5 more correct approvals on calibration receipts | Off, too small to rely on |

These results are part of the reason to trust the final design: each looked promising and none earned a place.

## 5. The product

The clerk uploads a photo, scan or PDF. Accepted fields are done. Each held field shows the page, every reading and the reason, and is settled in one click. Results download as PDF, CSV or JSON and record whether Patram's value was accepted or a person approved it.

![The upload page showing one GSTIN to check](images/upload.webp)

**Speed.** On one T4 GPU with 4-bit decoder weights, a page takes about a minute for all six readings. On a 16-processor server without a GPU it takes about 4 minutes with the full-size weights. Accuracy was measured on the GPU setup only.

**Deployment.** One EC2 server behind CloudFront, created from a single template with no SSH access and an automatic shutdown. Uploads stay in memory and are not written to disk.

## 6. Limits and next steps

- **No real Indian invoices yet.** The GST invoices are synthetic and the real receipts are Indonesian. The next step is a test on invoices shared with permission.
- **Coverage.** The precision policy holds back 42.3% of receipt fields for a person or a clearer copy. That is the price of 1 error in 739.
- **Hidden instructions.** 14 of 50 planted pages were not flagged. In the test set, three such pages passed with every value read correctly.
- **No guarantee.** Fields on a page are related, so the statistical bound selects a threshold. It does not promise an error rate.
- **Other documents.** Only GST invoices and shop receipts were tested.

## 7. Reproduce it

Python 3.11, no GPU and no account:

```bash
git clone https://github.com/deepakm0003/zero-silent-errors.git
cd zero-silent-errors
python -m pip install -r requirements-replay.txt
python -m scripts.reproduce_fresh   # section 4.1
python -m scripts.reproduce         # section 4.2, test sets
```

Both commands refit the models from saved replies and stop if any released count differs.

## References

1. BharatGen. Patram 1.5-7B model card. [huggingface.co/bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B)
2. S. Park et al. CORD: A Consolidated Receipt Dataset for Post-OCR Parsing. Document Intelligence Workshop at NeurIPS, 2019. Data under CC BY 4.0.
3. C. J. Clopper and E. S. Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika, 1934.
4. Y. Geifman and R. El-Yaniv. Selective classification for deep neural networks. NeurIPS, 2017.
