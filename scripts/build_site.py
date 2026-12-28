"""Build the static website: landing page, replay dashboard, write-up and video. No GPU or server code.

    python -m scripts.build_site --out site
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dashboard():
    """The dashboard with its nine saved Patram readings inside it."""
    docs = json.loads((ROOT/"web/examples.json").read_text(encoding="utf8"))
    page = (ROOT/"web/index.html").read_text(encoding="utf8")
    assert page.count("/*REPLAY*/null") == 1
    return page.replace("/*REPLAY*/null", json.dumps(docs).replace("<", r"\u003c"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"site")
    out = p.parse_args().out
    for d in ("assets", "files"):
        (out/d).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT/"web/landing.html", out/"index.html")
    shutil.copy(ROOT/"web/upload.html", out/"upload.html")
    shutil.copy(ROOT/"web/assets/invoice.webp", out/"assets/invoice.webp")
    for name in ("Patram-Track-3.pdf", "Patram-Walkthrough.mp4"):
        shutil.copy(ROOT/"submission"/name, out/"files"/name)
    (out/"dashboard.html").write_text(dashboard(), encoding="utf8")
    print(f"Open {out/'index.html'}")


if __name__ == "__main__":
    main()
