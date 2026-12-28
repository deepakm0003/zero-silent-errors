# Zero Silent Errors: trust-gated GST invoice extraction with Patram 1.5

**Patram 1.5 reads the invoice, code checks every field, and a person sees only the doubtful ones.** Patram Innovision Hackathon by BharatGen, Track 3: Zero silent errors. Live on AWS: **https://dgfentrfl82s5.cloudfront.net**

**Deepak Meena · IIIT Delhi**

| | |
|---|---|
| **Live demo** | **https://dgfentrfl82s5.cloudfront.net** (hosted on AWS; sample invoices open right away) · [API docs](docs/api.md) |
| **Demo video** | https://youtu.be/mXEiE8IeTs4 |
| **Presentation (12 slides, PDF)** | [submission/Patram-Presentation.pdf](submission/Patram-Presentation.pdf) |
| **Two-page write-up (PDF)** | [submission/Patram-Track-3.pdf](submission/Patram-Track-3.pdf) |
| **Technical report (6 pages, PDF)** | [submission/Patram-Technical-Report.pdf](submission/Patram-Technical-Report.pdf) · [read it on GitHub](docs/technical-report.md) |
| **All results** | [WRITEUP.md](WRITEUP.md) |
| **Documentation** | [docs/](docs/README.md): architecture, prompts, rules, data, deployment and more |
| **Try your own documents** | [notebooks/Try-Your-Documents.ipynb](notebooks/Try-Your-Documents.ipynb) (Kaggle, free GPU) |
| **Source code** | https://github.com/deepakm0003/zero-silent-errors |

# 99.86% accuracy on accepted answers

## 1 wrong out of 739, on 183 real receipts the project had never used

Accepted answers cover **57.7%** of all fields. The other 42.3% go to a person or are marked unreadable, instead of being guessed. All rules were frozen before this test.

| Who decides what to accept? | Accepted | Coverage | Wrong | Accuracy on accepted |
|---|---:|---:|---:|---:|
| Accept everything Patram says | 1,281 | 100% | 162 | 87.35% |
| Trust Patram's own "high" confidence | 743 | 58.0% | **132** | 82.23% |
| **Ours, balanced** | 965 | 75.3% | 7 | **99.27%** |
| **Ours, precision** | 739 | 57.7% | **1** | **99.86%** |

### At the same coverage, wrong approvals drop from 132 to 1

<a href="docs/images/132-against-1.webp"><img src="docs/images/132-against-1.webp" width="640" alt="Accepted answers as dots: 132 wrong among 743 when trusting Patram's high confidence, 1 wrong among 739 with the precision policy"></a>

Of those 132, 124 fill in a field the receipt's label leaves absent, often by repeating the total as a subtotal. The receipts are public CORD v2 receipts from Indonesia, so this is not a measurement on real Indian invoices. One test cannot promise the same rate everywhere. [Full results and failures](WRITEUP.md#fresh-project-unseen-cord-validation-26-december-2026)

**Check it yourself** on a CPU, with no GPU or API key: `python -m pip install -r requirements-replay.txt`, then `python -m scripts.reproduce_fresh`. It refits both policies and prints this table from Patram's saved replies.

---

## System design

![A document is read six times by Patram 1.5. The readings are compared and checked by code, and a scorer marks each field accept, review or abstain](docs/images/system-design.svg)

Patram does all the reading. Code compares its answers and checks them, and a frozen scorer decides which fields can go through. [How each step works](docs/architecture.md) · [When a field is accepted](docs/decision-policy.md)

## Screens

<table>
<tr>
<td align="center"><a href="docs/images/home.webp"><img src="docs/images/home.webp" width="380" alt="Landing page with an invoice being checked field by field"></a><br>Home</td>
<td align="center"><a href="docs/images/upload.webp"><img src="docs/images/upload.webp" width="380" alt="Upload page: ten fields accepted and one GSTIN to check"></a><br>Upload: one field to check, not eleven</td>
</tr>
<tr>
<td align="center"><a href="docs/images/dashboard.webp"><img src="docs/images/dashboard.webp" width="380" alt="Dashboard with the main results and a chart of fields to check"></a><br>Dashboard</td>
<td align="center"><a href="docs/images/pdf-report.webp"><img src="docs/images/pdf-report.webp" height="238" alt="PDF report with each field's value and status"></a><br>PDF report</td>
</tr>
</table>

## For judges

| To | Do this | Needs |
|---|---|---|
| Check the 99.86% | `python -m scripts.reproduce_fresh` | Any computer |
| Check the GST and CORD test sets | `python -m scripts.reproduce` | Any computer |
| **Read your own documents** | Import [Try-Your-Documents.ipynb](notebooks/Try-Your-Documents.ipynb) into Kaggle, or run `python -m scripts.read_files my_folder --model ./Patram1.5-7B` | 16 GB NVIDIA GPU |
| Use the website | `python app.py --saved`, then open the address it prints | Any computer, sample invoices only |
| See where it fails | [What still slips through](submission/Patram-Track-3.pdf), page 2, and the [full write-up](WRITEUP.md) | |

The system extracts 11 fields from Indian GST invoices or 7 amounts from shop receipts. Other document types are outside what we tested.

## Who this is for

A purchase clerk typing supplier invoices into the accounts. If a GSTIN or amount goes in wrong, the entry stops matching the supplier's GST return and someone has to trace it later. Checking every field by hand avoids that but saves no time. Here the clerk checks only the fields the system could not confirm, and sees why each one was held.

On our synthetic GST invoices, grouped cross-validation cut silent errors from 48 to 18, while coverage fell from 89.9% to 84.9%.

Patram 1.5 reads Indian GST tax invoices and CORD receipts. Every field comes back with a status:

| Status | Meaning |
|---|---|
| **accept** | Passed the selected threshold and review checks. Errors are still possible. |
| **review** | A person checks it. We show why, e.g. "GSTIN check digit is wrong; a second way of asking gave a different answer" |
| **abstain** | The page cannot be read as asked. We ask for a better copy |

## Compare original and tuned readings offline

Open [Patram-Review.html](submission/Patram-Review.html) in a browser. The eight examples include an omitted tax amount, a doubtful GSTIN and a receipt whose printed total conflicts with the benchmark mapping. The first receipt shows 1,500 in the tax row. Choose **Original B**, check the print and confirm the value. Click **Next pending** to continue. Export each completed page before closing the tab. Images are compressed for the portable viewer.

The [policy comparison](submission/review-comparison.json) separates automatic approvals from proposals awaiting review. This optional replay leaves the original demo and its scores intact. To rebuild locally, run `python -m scripts.review_pairs --build`. This needs the original PNGs, the two saved test decision files, and private paired and precision caches under `runs/kaggle_v1/`. The command also generates `runs/kaggle_v1/Patram-Review-All.html` for all 240 pages with relative links to the full-resolution originals. The portable file needs none of those caches.

## How it decides

Six Patram calls per page provide related signals.

| Prompt | Signal | Track 3 question it answers |
|---|---|---|
| A | Fields as JSON, each with Patram's own `confidence`; any uncertainty tags such as `<heavy_blur>` | Patram's own abstention |
| B | The same facts asked a different way (questions, `key: value`) | Agreement between two ways of asking |
| C_top / C_bottom | B re-asked on enlarged crops of the page | Re-reading a cropped region |
| D | OCR 3.0 image-quality report (blur, skew, noise, handwriting) | Holding up on bad scans |
| E | Scan for text that gives instructions to an AI | Hidden instructions in documents |
| (code) | GSTIN check digit, state codes, CGST = SGST, IGST vs CGST/SGST by state, taxable + tax = total, valid GST-era date | Rule checks across fields |
| (vLLM) | Token log-probabilities over each value's tokens | Token probabilities |

For each gated method, flagged pages and GST amounts that fail the sum check cannot be accepted. The scanner can miss instructions.

The original baseline uses a calibrated gradient-boosted scorer. On separate calibration documents, the search tests score thresholds from strict to loose using a one-sided Clopper-Pearson upper bound. It stops at the first failed test after a minimum sample size. The bound is nominal because fields and repeated scans are correlated. See [results and failures](WRITEUP.md).

## Reproduce the submitted results on CPU

Download the repository and run these commands from its root in a Python 3.11 virtual environment. The included replay contains saved replies, original test decisions and derived CORD labels. This check fits both policies and compares every test decision to the release. No API keys, model download or GPU are needed for this step.

```bash
python -m pip install -r requirements-replay.txt
python -m pytest -q tests
python -m scripts.reproduce         # GST and CORD test sets
python -m scripts.reproduce_fresh   # the 183 unseen receipts
```

Run `python -m scripts.audit_run submission/Patram-Replay.zip` for the original Kaggle decisions and earlier exploratory policies. The fixed 0.98 cutoff and the early strict rules in that audit are historical comparisons. The submitted policy uses `scripts.validate`, including field-specific features, recovery and the faint-print screen. See [the results and caveats](WRITEUP.md).

### Inspect decisions locally

Extract the replay into `runs/kaggle_v1`. For a full local demo using all GST test images and a model you fit yourself, run the following commands. Add `--live http://localhost:8000` to the last command for uploads with a running Patram server.

```bash
python -m zipfile -e submission/Patram-Replay.zip runs/kaggle_v1
python -m scripts.validate --folds --cord-labels runs/kaggle_v1/cord/labels.jsonl
python app.py --runs runs/kaggle_v1/runs/gst_synth_0of2.jsonl runs/kaggle_v1/runs/gst_synth_1of2.jsonl --gate runs/kaggle_v1/validated/gst_synth.joblib
```

For the full CORD image viewer, run `python -m benchmarks.cord --out data/cord --train-files 1`, then `python app.py --data data/cord --runs runs/kaggle_v1/runs/cord_0of2.jsonl runs/kaggle_v1/runs/cord_1of2.jsonl --gate runs/kaggle_v1/validated/cord.joblib`. With both datasets present, `python -m scripts.showcase` rebuilds the dashboard's nine examples. Only load model files you built yourself.

**Website.** Three pages: the landing page, a dashboard of nine saved Patram readings, and an upload page. Upload photos (including iPhone HEIC), scans or PDFs, check only the held fields, and download everything as PDF, CSV or JSON.

```
python -m scripts.reproduce --save models/frozen   # rebuild the frozen gates, only kept if every released decision matches
python app.py --saved                              # no GPU: reads three sample invoices from saved Patram replies
python app.py --model ./Patram1.5-7B               # GPU: reads any upload with the same 4-bit setup as the results
python app.py --model ./Patram1.5-7B --cpu         # no GPU: full-size weights, minutes a page, 32 GB of memory or more
```

Before `--model`, install `deploy/requirements-gpu.txt` as well. `python -m scripts.build_site` writes a static copy to `site/` for any static host; uploads need `app.py`. `deploy/aws.yaml` sets up one T4 server on AWS with HTTPS and an automatic shutdown. Its `m7i` sizes have no GPU and use `--cpu`: the page says that new files are slow. We measured accuracy with the 4-bit GPU setup, not with this one.

The replay includes derived labels, and the dashboard displays selected original receipt images from [CORD v2, NAVER CLOVA](https://huggingface.co/datasets/naver-clova-ix/cord-v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected seven fields and mapped splits for scoring. The invoice images are synthetic. Model weights and credentials are excluded.

## Collect new replies and compare the original baselines

```bash
pip install -r requirements.txt
python -m pytest -q tests                                   # unit tests

# 1. data (synthetic, labels written before any model run)
python -m data_gen.make_invoices --n 150 --out data/gst_synth --seed 7
python -m data_gen.stress --src data/gst_synth --per-doc 3 --seed 11
python -m data_gen.make_invoices --add injection:36 doc_error:19 --seed 101   # more hidden instructions and wrong totals

# 2. run Patram 1.5 (GPU machine, 24 GB+)
hf download bharatgenai/Patram1.5-7B --local-dir ./Patram1.5-7B --token $HF_TOKEN
bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B
python -m scripts.run_patram --data data/gst_synth --out runs/gst_synth.jsonl --backend vllm --workers 16

# 3. score: every table, from the cached replies, no GPU needed
python evaluate.py --data data/gst_synth --runs runs/gst_synth.jsonl --alpha 0.02
```

No GPU of your own? [notebooks/run_on_kaggle.ipynb](notebooks/run_on_kaggle.ipynb) does step 2 on Kaggle's free GPUs with Transformers.

## Run the original baseline on an invoice

```bash
# score and keep the fitted gate
python evaluate.py --runs runs/gst_synth.jsonl --alpha 0.02 --save-gate models/gate_gst.joblib

# any image, with the vLLM server running
python -m scripts.read_invoice my_invoice.png --gate models/gate_gst.joblib

# demo in the browser: replays held-out invoices; add --live http://localhost:8000 to read uploads
python app.py --runs runs/gst_synth.jsonl --gate models/gate_gst.joblib
```

`--runs` takes several files, so replies collected on different machines can be scored together.

Testing without a GPU: `--backend mock` writes **fake** replies. `evaluate.py` then prints a warning banner. Those numbers test the code only and say nothing about Patram.

## Data

- `data/gst_synth`: synthetic GST invoices. Every company, GSTIN and amount is invented; GSTINs carry valid check digits. The images are marked "SYNTHETIC DOCUMENT FOR TESTING".
  - **Variants:** clean, B2C (no buyer GSTIN: the right answer is "not on the page"), handwritten fields, hidden instructions (visible or near-invisible), and totals that do not add up.
  - **Stresses:** light/heavy blur, skew, photocopy, low resolution, heavy JPEG, phone photo.
- Public benchmarks. Patram is never trained on them; our small scorer learns only from each benchmark's official training split:
  - **CORD v2** (Indonesian receipts, CC-BY-4.0, from Hugging Face). Official test → reported, validation → calibration, train → scorer.
    `python -m benchmarks.cord --out data/cord` (test + validation + 1 of 4 train files, about 930 MB)
  - **SROIE** (ICDAR 2019 task 3, research use). Download it yourself, e.g. the Kaggle "SROIE v2" copy with 626 train + 347 test receipts.
    `python -m benchmarks.sroie --root path/to/SROIE2019 --out data/sroie`. Official test → reported; train is split 70/30 into scorer and calibration.
  - Then run and score them exactly like the GST set: `scripts.run_patram --data data/cord ...` and `evaluate.py --data data/cord ...`.
  - Note: we compare text fields after lower-casing and removing punctuation, and amounts and dates by value. This is more lenient than SROIE's official exact-match scoring, so our numbers are not directly comparable to its leaderboard.
- No real Aadhaar, PAN, bank or medical records are used anywhere.

## Layout

```
zse/          prompts, Patram clients, parsing, GST rules, evidence, scorers, pipeline
app.py        website server; live.py reads uploads, report.py builds the PDF
web/          landing page, dashboard and upload page
scripts/      collect replies, fit, score, reproduce, build the figures and report
benchmarks/   CORD v2 and SROIE loaders
data_gen/     synthetic invoice generator and page damage
data/         the synthetic GST invoices and their labels
notebooks/    Kaggle notebooks, including one for your own documents
deploy/       AWS template
docs/         technical report and reference pages
submission/   PDFs, video, saved replies and released results
tests/        unit tests, including checks that published numbers match the results
```


### Optional independent OCR and targeted re-reading

The existing frozen Patram/precision workflow remains unchanged. Install Tesseract from its official distribution, or set `TESSERACT_CMD` to the installed executable. Use the optional CLI with an already-running Patram vLLM server:

```powershell
python -m scripts.ocr_assist invoice.png --schema gst --gate runs/kaggle_v1/precision/gst_synth_precision.joblib --extra-calls 0 --out review.json
```

New readings are suggestions requiring human review; this command never enables the experimental OCR promotion policy. It can hold a prior approval when a high-confidence labeled OCR reading disagrees. The output contains OCR bounding boxes in the enhanced image coordinate system, review status and reasons. To rerun the original calibration-only CPU experiments:

```powershell
python -m scripts.evaluate_ocr_recovery
python -m scripts.evaluate_amount_recovery
python -m scripts.build_targeted_reread
```

The last command prepares a **private** Kaggle input archive and the targeted re-read notebook (no reference labels in the model input). Development results are not independent test results.

**Targeted re-read outcome:** Version 1 completed all 294 difficult calibration-field calls. Strict re-reads were correct on 126/294 versus 187/294 for the existing proposals, with four newly correct candidates and 15 newly wrong candidates. No added automatic approval policy is enabled. Use extra calls only as optional human-review evidence.
