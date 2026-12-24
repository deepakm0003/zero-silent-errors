# Zero Silent Errors: trust-gated GST invoice extraction with Patram 1.5

Patram Innovision Hackathon by BharatGen, **Track 3: Zero silent errors**.

Patram 1.5 reads Indian GST tax invoices. Every field comes back with a status:

| Status | Meaning |
|---|---|
| **accept** | Safe to post automatically. The error rate among accepted answers is held below a target α (e.g. 1%) with probability ≥ 1 − δ |
| **review** | A person checks it. We show why, e.g. "GSTIN check digit is wrong; a second way of asking gave a different answer" |
| **abstain** | The page cannot be read as asked. We ask for a better copy |

## How it decides

Six Patram calls per page. Each is one independent signal:

| Prompt | Signal | Track 3 question it answers |
|---|---|---|
| A | Fields as JSON, each with Patram's own `confidence`; any uncertainty tags such as `<heavy_blur>` | Patram's own abstention |
| B | The same facts asked a different way (questions, `key: value`) | Agreement between two ways of asking |
| C_top / C_bottom | B re-asked on enlarged crops of the page | Re-reading a cropped region |
| D | OCR 3.0 image-quality report (blur, skew, noise, handwriting) | Holding up on bad scans |
| E | Scan for text that gives instructions to an AI | Hidden instructions in documents |
| (code) | GSTIN check digit, state codes, CGST = SGST, IGST vs CGST/SGST by state, taxable + tax = total, valid GST-era date | Rule checks across fields |
| (vLLM) | Token log-probabilities over each value's tokens | Token probabilities |

Two rules override the score for every method we compare: a page containing instructions, and amounts that do not add up, always go to review.

The signals feed a calibrated gradient-boosted scorer. The accept threshold is chosen on a held-out calibration split by Learn-then-Test risk control (fixed-sequence testing, Clopper–Pearson bounds).

## Reproduce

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
python evaluate.py --data data/gst_synth --runs runs/gst_synth.jsonl --alpha 0.01
```

No GPU of your own? [notebooks/run_on_kaggle.ipynb](notebooks/run_on_kaggle.ipynb) does step 2 on Kaggle's free GPUs with Transformers.

## Use it on an invoice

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
zse/          schema, GST rules, parsing, prompts, Patram clients, features, gate, metrics
data_gen/     synthetic invoice generator and stress transforms
scripts/      run_patram.py (cache model replies), read_invoice.py (one image), smoke_test.py
app.py, web/  demo
notebooks/    Kaggle GPU run
evaluate.py   one command that prints every table and saves the risk-coverage plot
tests/        unit tests
```
