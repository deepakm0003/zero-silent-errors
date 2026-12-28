"""Turn docs/technical-report.md into the PDF in submission/.

    python -m pip install markdown playwright && python -m playwright install chromium
    python -m scripts.build_report
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE, OUT = ROOT/"docs/technical-report.md", ROOT/"submission/Patram-Technical-Report.pdf"
CSS = """
@page{size:A4;margin:19mm 18mm 18mm}*{box-sizing:border-box}
body{margin:0;font:10.4pt/1.5 "Segoe UI",Inter,Arial,sans-serif;color:#1d2632}
h1{font-size:25pt;line-height:1.12;letter-spacing:-.02em;color:#003a70;margin:0 0 6pt}
h2{font-size:15pt;color:#00539f;margin:20pt 0 5pt;letter-spacing:-.01em}h3{font-size:11.6pt;margin:13pt 0 3pt}
h2,h3{break-after:avoid}p{margin:0 0 7pt;orphans:3;widows:3}a{color:#00539f}ul,ol{margin:0 0 8pt;padding-left:16pt}li{margin-bottom:3pt}
table{border-collapse:collapse;width:100%;margin:6pt 0 11pt;font-size:9.3pt;break-inside:avoid;font-variant-numeric:tabular-nums}
th{background:#eaf2fb;font-weight:600}th,td{padding:4.5pt 7pt;border-bottom:.6pt solid #cfdeed;text-align:left;vertical-align:top}
img{display:block;max-width:100%;max-height:92mm;margin:7pt auto 10pt;break-inside:avoid}
pre{background:#f2f7fd;padding:8pt 10pt;border-radius:4pt;font-size:8.8pt;break-inside:avoid}code{font-family:Consolas,monospace}
"""


def main():
    import markdown
    from playwright.sync_api import sync_playwright
    body = markdown.markdown(SOURCE.read_text(encoding="utf8"), extensions=["tables", "fenced_code"])
    page = SOURCE.with_suffix(".tmp.html")  # beside the source, so relative image paths work
    page.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Zero Silent Errors: Technical Report</title>'
                    f"<style>{CSS}</style>{body}</html>", encoding="utf8")
    foot = '<div style="font:7.5pt Segoe UI,Arial;color:#566171;width:100%;text-align:center"><span class="pageNumber"></span></div>'
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            tab = b.new_page()
            tab.goto(page.as_uri(), wait_until="load")
            broken = tab.evaluate("[...document.images].filter(i => !i.naturalWidth).map(i => i.src)")
            if broken:
                raise SystemExit(f"Missing images: {broken}")
            tab.pdf(path=str(OUT), format="A4", print_background=True, prefer_css_page_size=True, tagged=True, outline=True,
                    display_header_footer=True, header_template="<span></span>", footer_template=foot)
            b.close()
    finally:
        page.unlink()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
