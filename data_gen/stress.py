"""Degrade clean invoices the way real scans and phone photos are degraded. Labels are copied unchanged.

    python -m data_gen.stress --src data/gst_synth --per-doc 3 --seed 11

Adds images/<doc_id>__<stress>.png and appends rows to labels.jsonl (stress != "none").
"""
import argparse
import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def blur_light(img, rng):
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 1.6)))


def blur_heavy(img, rng):
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(2.2, 3.2)))


def skew(img, rng):
    angle = rng.choice([-1, 1]) * rng.uniform(3, 8)
    return img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))


def photocopy(img, rng):
    g = img.convert("L")
    g = ImageEnhance.Contrast(g).enhance(rng.uniform(1.6, 2.4))
    a = np.asarray(g).astype(np.float32)
    npr = np.random.default_rng(rng.randrange(1 << 30))
    a += npr.normal(0, rng.uniform(12, 22), a.shape)
    # toner speckle and a darker band, as on a worn copier drum
    speck = npr.random(a.shape) < 0.004
    a[speck] = 0
    band = rng.randrange(0, a.shape[1] - 60)
    a[:, band:band + 40] -= 35
    a = np.clip(a, 0, 255).astype(np.uint8)
    out = Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.6))
    return out.convert("RGB")


def low_res(img, rng):
    s = rng.uniform(0.32, 0.42)
    small = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
    return small.resize(img.size, Image.BILINEAR)


def jpeg(img, rng):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(8, 15))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def phone_photo(img, rng):
    """Perspective tilt, uneven lighting, slight blur."""
    w, h = img.size
    d = int(w * rng.uniform(0.03, 0.07))
    coeffs = _perspective_coeffs([(d, 0), (w - d // 2, d), (w, h), (0, h - d)], [(0, 0), (w, 0), (w, h), (0, h)])
    out = img.transform(img.size, Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(200, 200, 200))
    a = np.asarray(out).astype(np.float32)
    grad = np.linspace(rng.uniform(0.65, 0.8), 1.05, w)[None, :, None]
    a = np.clip(a * grad, 0, 255).astype(np.uint8)
    return Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.8))


def _perspective_coeffs(src, dst):
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    A = np.array(m, dtype=np.float64)
    B = np.array([c for p in src for c in p], dtype=np.float64)
    return np.linalg.solve(A, B).tolist()


STRESSES = {"blur_light": blur_light, "blur_heavy": blur_heavy, "skew": skew, "photocopy": photocopy,
            "low_res": low_res, "jpeg": jpeg, "phone_photo": phone_photo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gst_synth")
    ap.add_argument("--per-doc", type=int, default=3, help="stresses per clean-ish document")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    src = Path(a.src)
    rows = [json.loads(x) for x in open(src / "labels.jsonl", encoding="utf-8")]
    base = [r for r in rows if r["stress"] == "none" and r["variant"] in ("clean", "b2c", "handwritten")]
    existing = {r["doc_id"] for r in rows}
    added = 0
    with open(src / "labels.jsonl", "a", encoding="utf-8") as fh:
        for r in base:
            for name in rng.sample(list(STRESSES), a.per_doc):
                doc_id = f"{r['doc_id']}__{name}"
                if doc_id in existing:
                    continue
                img = Image.open(src / r["image"]).convert("RGB")
                out = STRESSES[name](img, rng)
                rel = f"images/{doc_id}.png"
                out.save(src / rel)
                new = dict(r, doc_id=doc_id, image=rel, stress=name)
                fh.write(json.dumps(new, ensure_ascii=False) + "\n")
                added += 1
    print(f"added {added} stressed images")


if __name__ == "__main__":
    main()
