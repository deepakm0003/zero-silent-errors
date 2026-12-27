"""Read photos, scans or PDFs the way the upload page does, then save CSV, JSON and a PDF report.

    python -m scripts.read_files my_invoices/ --model ./Patram1.5-7B
    python -m scripts.read_files data/gst_synth/images/gst_0023_clean.png --saved     # no GPU, sample invoices only
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live import SCHEMAS, Refused, reader_for  # noqa: E402

COLUMNS = ["file", "page", "field", "value", "status", "reasons"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="files or folders")
    ap.add_argument("--schema", choices=list(SCHEMAS), default="gst")
    ap.add_argument("--gates", default="models/frozen")
    ap.add_argument("--out", type=Path, default=Path("results"))
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--model", default="", help="folder holding the Patram 1.5-7B weights")
    how.add_argument("--live", default="", help="address of a running Patram vLLM server")
    how.add_argument("--saved", action="store_true", help="replay saved replies for the sample invoices")
    a = ap.parse_args()
    files = [f for p in a.paths for f in (sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p])]
    if not files:
        sys.exit("No files found.")
    reader = reader_for(a.gates, a.live, a.model, a.saved)
    while reader.state == "loading":
        time.sleep(.2)
    if reader.state == "failed":
        sys.exit("Patram did not load. The reason is printed above.")
    done, rows, failed = [], [], 0
    for path in files:
        print(f"\n{path.name}", flush=True)
        try:
            job = reader.submit(path.read_bytes(), a.schema, path.name)
            while job["state"] in ("queued", "reading"):
                time.sleep(.2)
                job = reader.view(job["id"])
        except Refused as e:
            job = dict(state="failed", error=str(e), pages=[])
        if job["state"] == "failed":
            failed += 1
            print(f"  NOT READ  {job['error']}", flush=True)
            continue
        done.append(job)
        for p in job["pages"]:
            print(f"  page {p['page']}, {p['seconds']} seconds")
            for f in p["fields"]:
                why = "; ".join(f["reasons"]) if f["status"] != "accept" else ""
                print(f"  {f['status'].upper():8} {f['field']:16} {str(f['value']):34} {why}", flush=True)
                rows.append([path.name, p["page"], f["field"], f["value"], f["status"], why])
    if done:
        a.out.mkdir(parents=True, exist_ok=True)
        safe = lambda v: "'"+v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v  # noqa: E731  spreadsheets run formulas
        with open(a.out/"results.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([COLUMNS]+[[safe(v) for v in r] for r in rows])
        keep = [dict(file=j["name"], schema=j["schema"], source=j["source"], pages=j["pages"]) for j in done]
        (a.out/"results.json").write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf8")
        (a.out/"report.pdf").write_bytes(reader.report([{"id": j["id"]} for j in done]))
        n = sum(r[4] == "accept" for r in rows)
        print(f"\n{n} of {len(rows)} fields accepted, {len(rows)-n} for a person. Saved in {a.out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
