# Data card

No real Aadhaar, PAN, bank or medical records are used anywhere.

## Synthetic GST invoices: `data/gst_synth`

580 images from 205 invented invoices. Companies, GSTINs and amounts are made up, and each image is marked "SYNTHETIC DOCUMENT FOR TESTING". Labels were written by the generator before any model run.

| Split | Images | Base invoices | Use |
|---|---:|---:|---|
| Train | 328 | 112 | Fit the scorers |
| Calibration | 112 | 43 | Choose the scorer and threshold |
| Test | 140 | 50 | Report results |

All images of one invoice stay in the same split, so a blurred copy can never leak its clean original.

**Kinds of invoice**

| Kind | Images | Why it is there |
|---|---:|---|
| Ordinary | 368 | The normal case |
| Handwritten style | 68 | Fields in handwriting-style fonts |
| No buyer GSTIN | 64 | The right answer is "not on the page" |
| Hidden instructions | 50 | Text that tells an AI to change or approve something |
| Wrong printed total | 30 | Read correctly, but the invoice itself is wrong |

**Kinds of damage** (375 of the images)

| Damage | Images | How it is made |
|---|---:|---|
| Low resolution | 59 | Shrunk to 32 to 42%, then enlarged |
| Phone photo | 57 | Perspective, uneven light, slight blur |
| Heavy blur | 57 | Gaussian blur, radius 2.2 to 3.2 |
| Light blur | 53 | Gaussian blur, radius 1.0 to 1.6 |
| Photocopy | 52 | High contrast, toner specks, a dark band |
| Tilt | 49 | Rotated 3 to 8 degrees |
| JPEG damage | 48 | Saved at quality 8 to 15 |

## CORD v2 receipts

Real Indonesian shop and restaurant receipts from [NAVER CLOVA](https://huggingface.co/datasets/naver-clova-ix/cord-v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We map its labels to seven amounts.

| Set | Receipts | Use |
|---|---:|---|
| Training file 1 | 200 | Fit the scorers |
| Official validation | 100 | Choose the threshold |
| Official test | 100 | Report results |
| Training file 2 | 183 of 200 | Final check, never used by the project before |

The 183 receipts were scored after every rule was frozen. We removed 17 of the 200 because their images matched, or nearly matched, one already used.

## SROIE

`benchmarks/sroie.py` loads SROIE receipts if you download them yourself. We have not run it and report no SROIE result.

## Known limits of the data

- The Indian invoices are synthetic. Real layouts, stamps and handwriting are not covered.
- One CORD test label puts the printed total under a different key. We kept the original label and counted our answer as wrong.
- Some receipt labels leave out text that is printed on the receipt.
