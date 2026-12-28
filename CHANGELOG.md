# Changelog

All work was done during the hackathon, 18 to 28 December 2026.

## 28 December
- Read uploads on a server without a GPU, with a note about the wait. The website went live on AWS.
- New narrated walkthrough, 12-slide presentation and technical report.
- Reference documents for the design, prompts, rules, data, API, deployment and privacy.
- Removed the single-file offline demo. The website and its dashboard replace it.

## 27 December
- **Final check:** 183 unseen receipts scored with frozen rules. 1 wrong in 739 accepted.
- One command to reproduce that result from saved replies.
- Stricter precision policy, recovery from other readings and a check for faint print.
- Paired test of a small trained adapter. Kept the released model.
- Tested OCR cross-checks and close-up re-reading. Both stay off by default.
- Landing page, dashboard and upload page, with PDF, CSV and JSON downloads.

## 24 December
- First version: six readings, rule checks, a scorer and three statuses.
- Synthetic GST invoices with damage, hidden instructions and wrong totals.
- Full Patram run on Kaggle's free GPUs: 5,930 calls over GST invoices and CORD receipts.
- Amounts that do not add up always go to review.
