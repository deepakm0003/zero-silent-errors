# Video transcript

[Watch the walkthrough](https://youtu.be/mXEiE8IeTs4) (2 minutes 10 seconds). The video has a voice-over and no captions, so here is what it says.

**Opening.** Hello everyone. This is Zero Silent Errors, our project for the Patram hackathon. Patram 1.5 can read an invoice and sound sure about an answer that is wrong. One wrong character in a GSTIN puts a bad entry in the books.

**The result.** We tested on 183 public receipts the project had never used. Every rule was fixed first. Trusting Patram's own high confidence accepted 743 fields, and 132 were wrong. Most were values for a field that the label leaves blank. Our precision rules accepted 739, and one was wrong. That is 99.86 percent. They accept 57.7 percent of the answers. The rest go to a person or are marked unreadable.

**How it works.** Patram reads every page six times. It extracts the fields, asks again as questions, re-reads enlarged crops, rates the scan, and looks for hidden instructions. Here, two readings dropped the letter Z. The enlarged crop found it. Only that value passes the GSTIN check digit, so it goes to a person to confirm.

**Upload.** Upload photos, scans or PDFs. This demo uses Patram replies we saved earlier, because new files need a GPU. Ten fields are accepted. The GSTIN waits for a person, who confirms it in one click.

**A hard page.** On a heavily blurred invoice, three fields are held, each with its reasons. Results download as PDF, CSV or JSON, and show who approved each value.

**Dashboard.** On 140 synthetic GST invoices, undamaged pages need almost no checking. Heavy blur needs about five fields. No accepted field was wrong, but we had refined the rules after seeing mistakes on these invoices. On other invoices, 18 of 3,064 accepted fields were wrong.

**Limits.** It still fails. Here it accepted that there was no discount, but the receipt's label shows one. We also missed 14 of 50 pages with hidden instructions, and we have not tested real Indian invoices.

**Close.** One command reproduces the 99.86 percent, with no GPU. The code, the saved replies and our failures are all in the repository.

*Since the video was recorded, the website can also read new files without a GPU, in about 4 minutes a page.*
