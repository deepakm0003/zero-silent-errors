# Website API

The upload page uses five small endpoints. Start them with `python app.py --saved` (sample invoices only) or `python app.py --model ./Patram1.5-7B` (any file). The address below is the local default.

| Method and path | What it does |
|---|---|
| `GET /api/info` | Whether the reader is ready, its page limit and how long a page takes |
| `POST /api/jobs?schema=gst&name=invoice.png` | Send one file as the request body. `schema` is `gst` or `cord` |
| `GET /api/job?id=ID` | Progress and results |
| `GET /api/page?id=ID&n=0` | The page image that was read, as JPEG |
| `POST /api/report` | Build the PDF report from finished files |

## Read a file

```bash
curl --data-binary @data/gst_synth/images/gst_0023_clean.png \
  "http://localhost:8501/api/jobs?schema=gst&name=invoice.png"
```

The reply has an `id`. Ask for the job until `state` is `done` or `failed`:

```bash
curl "http://localhost:8501/api/job?id=ID"
```

One field from the result:

```json
{
  "field": "seller_gstin",
  "label": "seller GSTIN",
  "value": "32BBWPC5140Z9ZJ",
  "readings": ["32BBWPC5140Z9J", "32BBWPC5140Z9J", "32BBWPC5140Z9ZJ", null],
  "recovered": true,
  "status": "review",
  "score": 0.9994,
  "reasons": ["Check the recovered value against the original page.",
              "a second way of asking gave a different answer"]
}
```

`readings` lists the first reading, the second prompt, the enlarged top and the enlarged bottom. `score` ranks fields and is not a probability to quote. Here it is high and the field is still held, because the value was recovered and needs a person.

## Build the report

Send a list of finished files with any answers a person gave. The key is the page number, counted from 0, and the field name.

```bash
curl -o report.pdf -d '[{"id": "ID", "answers": {"0.seller_gstin": "32BBWPC5140Z9ZJ"}}]' \
  http://localhost:8501/api/report
```

Only the person's answers come from the request. Everything else comes from the server's own record of the job.

## Limits and errors

| Limit | With a GPU | Without a GPU |
|---|---:|---:|
| File size | 20 MB | 20 MB |
| Pages in one file | 5 | 2 |
| Files waiting or being read | 20 | 6 |

Files can be PNG, JPEG, WEBP, TIFF, BMP, GIF, HEIC or PDF. A refused request returns status 400 and a sentence written for the user, for example `{"error": "Choose GST invoice or receipt."}`. A file over 20 MB returns 413, and an unknown job returns 404.
