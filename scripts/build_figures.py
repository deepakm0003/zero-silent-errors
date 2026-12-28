"""Draw the technical report's charts from the released results, so no number is typed by hand.

    python -m scripts.build_figures
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.reproduce_fresh import RELEASE, fresh_rows

OUT = Path(__file__).resolve().parents[1]/"docs/figures"
INK, MUTE, BLUE, RED = "#1d2632", "#566171", "#2f79c2", "#c8321f"
CONDITIONS = {"clean": "Undamaged", "b2c": "No buyer GSTIN", "phone_photo": "Phone photo", "photocopy": "Photocopy", "jpeg": "JPEG damage",
              "blur_light": "Light blur", "low_res": "Low resolution", "handwritten": "Handwritten style", "skew": "Tilted",
              "doc_error": "Wrong printed total", "blur_heavy": "Heavy blur", "injection": "Hidden instructions"}


def fresh_policies():
    """(name, accepted, wrong) for each way of deciding on the 183 unseen receipts."""
    rows = fresh_rows(set())
    keep = {"Accept everything": lambda f: True, "Patram says \"high\"": lambda f: f["a_conf"] == 2,
            "All readings agree": lambda f: f["agree_b"] == 1 and f["agree_crop"] == 1}
    out = []
    for name, rule in keep.items():
        kept = [r for r in rows if rule(r["feats"])]
        out.append((name, len(kept), sum(not r["correct"] for r in kept)))
    saved = json.loads((RELEASE/"fresh-cord-summary.json").read_text(encoding="utf8"))["policies"]
    return out + [(f"Ours, {k}", saved[k]["accepted"], saved[k]["silent_errors"]) for k in ("balanced", "precision")], len(rows)


def bars(names, values, labels, colours, title, path, height):
    fig, ax = plt.subplots(figsize=(8, height), facecolor="white")
    ax.barh(range(len(names)), values, height=.52, color=colours)
    for i, (v, s) in enumerate(zip(values, labels)):
        ax.text(v + max(values)*.012, i, s, va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(names)), names, color=INK, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values)*1.42)
    ax.xaxis.set_visible(False)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "zero-silent-errors"})
    got, fields = fresh_policies()
    bars([g[0] for g in got], [g[2] for g in got], [f"{w} wrong of {n:,} accepted ({n/fields:.0%} of fields)" for _, n, w in got],
         [BLUE if g[0].startswith("Ours") else RED for g in got], "Wrong answers accepted, 183 unseen receipts", OUT/"wrong-approvals.svg", 2.9)
    cond = json.loads((RELEASE/"gst_synth.json").read_text(encoding="utf8"))["conditions"]
    rows = sorted(((name, cond[k]) for k, name in CONDITIONS.items()), key=lambda r: r[1]["review"]/r[1]["fields"])
    assert set(CONDITIONS) == set(cond)
    bars([n for n, _ in rows], [100*c["review"]/c["fields"] for _, c in rows],
         [f"{100*c['review']/c['fields']:.0f}%  ({c['review']} of {c['fields']})" for _, c in rows],
         [BLUE]*len(rows), "Fields sent to a person, by page condition (synthetic GST test set)", OUT/"review-by-condition.svg", 4.6)


if __name__ == "__main__":
    main()
