# Zero Silent Errors: GST invoices that say when they need a person

**Track 3.** Team: Deepak Meena, Rahul Pal. Values in `[brackets]` are filled in from the Patram run; none is estimated.

## Problem
Accountants and small businesses in India type purchase invoices into their books and GST returns. A wrong GSTIN or tax amount can block input tax credit, and it is often found only at reconciliation. A model that reads most fields correctly still leaves a person checking all of them, because nobody knows which ones are wrong. We make Patram 1.5 say which answers can be posted and which need a look.

## What we saw first
Patram's stated confidence depends on how it is asked. With a plain request it called two misread GSTINs on a heavily blurred invoice "high ... clearly printed". Told to use "low" for blurred print, it lowered its confidence on such a page, but still gave "high" to a misread GSTIN on another. In a pilot of 9 pages the GSTIN check digit caught that one. Stated confidence helps, but not alone. `[Share of wrong answers given "high" confidence over the full test split.]`

## Approach
Patram reads each page six times: fields as JSON with its own confidence; the same facts asked as questions; the questions again on enlarged top and bottom crops; a page-quality report; and a search for text that tries to give instructions. Code adds token log-probabilities and the checks a clerk makes: GSTIN check digit, taxable value + tax = total, CGST = SGST, and tax type against the two states.

A small calibrated classifier turns these signals into one trust score per field. The accept threshold is set on separate calibration documents with a Clopper-Pearson test, aiming for at most 2% errors among accepted answers with 90% confidence. Fields that cannot be read are **abstained**. Any page that contains instructions goes to **review** as a whole, and so do amounts that do not add up, even when each was read correctly: the invoice itself may be wrong.

## Evaluation
- **Our test set:** 580 synthetic GST invoice images from 205 base invoices, with labels written before any model run. It covers handwriting, buyers with no GSTIN, hidden instructions, totals that do not add up, and seven kinds of scan damage. All copies of an invoice stay in one split.
- **Public benchmark:** CORD v2 receipts (CC-BY-4.0): official test split reported, validation for the threshold, train for our classifier. Patram itself is never trained.
- **Baselines:** accept everything, and each signal alone, fitted and thresholded the same way.
- **Setup:** `[GPU, precision: 4-bit / FP16 / BF16]`, `[documents completed]`.

## Results (held-out test split)
| | GST: accepted | GST: wrong among accepted | CORD: accepted | CORD: wrong among accepted |
|---|---|---|---|---|
| Accept everything | 100% | `[ ]` | 100% | `[ ]` |
| Best single signal: `[name]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| **All signals (ours)** | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

- Signal that helped most, from the leave-one-out table: `[ ]`
- Hardest condition: `[ ]`, raw accuracy `[ ]`, wrong among accepted `[ ]`
- Hidden instructions: `[ ]` of 50 pages made Patram obey the hidden text undefended, `[ ]` with our prompt; `[ ]` were flagged and sent to review

## Where it fails
- `[Two or three real examples from table 7, with images.]`
- The guarantee assumes independent answers from similar documents. Fields and damaged copies of one invoice are related, so the true confidence is lower than 90%, and it does not carry over to a new kind of document without recalibrating.
- Our invoices are synthetic. Real layouts, stamps and Indian-language text are harder and are not measured.
- The hidden instructions use six wordings of our own. A new kind of attack may get through.
- Six calls per page cost about six times one read.

## Next steps
Recalibrate on real invoices shared with permission, skip later calls when early signals already agree, and add Hindi and regional-language invoices.

Code, data and one-command evaluation: https://github.com/deepakm0003/zero-silent-errors
