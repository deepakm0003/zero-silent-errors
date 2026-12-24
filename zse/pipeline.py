"""Read one document and return every field with a status: accept, review or abstain.

    gate = Gate.load("models/gate_gst.joblib")
    result = read_document("invoice.png", VLLMClient(), gate)
"""
from pathlib import Path

from .client import crops, load_image
from .features import doc_rows
from .gate import Scorer, decide
from .prompts import MAX_TOKENS, prompts_for
from .schema import ABSTAIN, REVIEW, fields_of
from .validators import check_fields

PROMPT_IDS = ("A", "B", "C_top", "C_bottom", "D", "E")

RULE_TEXT = {
    "gstin_valid": "GSTIN check digit or format is wrong",
    "date_valid": "date is missing, impossible or out of range",
    "amount_parses": "amount is not a valid number",
    "sum_matches": "taxable value + tax does not equal the total",
    "cgst_eq_sgst": "CGST and SGST are not equal",
    "rate_plausible": "tax does not match any GST rate",
    "tax_type_matches_states": "CGST/SGST vs IGST does not match the two states",
    "change_matches": "cash minus total does not equal the change",
    "cash_covers_total": "cash paid is less than the total",
    "sum_plausible": "subtotal, tax and discount do not add up to the total",
    "two_decimals_or_whole": "amount has an odd number of decimals",
    "has_letters": "text has almost no letters",
    "has_digits": "address has no number in it",
}


class Gate:
    """A fitted scorer plus the accept threshold chosen on the calibration split."""

    def __init__(self, scorer: Scorer, tau: float, info: dict):
        self.scorer, self.tau, self.info = scorer, float(tau), info

    def save(self, path):
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scorer": self.scorer, "tau": self.tau, "info": self.info}, path)

    @classmethod
    def load(cls, path):
        """Only load gate files you built yourself: joblib files can run code when opened."""
        import joblib
        d = joblib.load(path)
        return cls(d["scorer"], d["tau"], d["info"])


def reasons(row, checks, status):
    """Plain-language reasons a reviewer can act on."""
    f, out = row["feats"], []
    if f["injection_flag"]:
        out.append("page contains text that tries to give instructions")
    if status == ABSTAIN:
        out.append("could not be read clearly: ask for a better copy")
    out += [RULE_TEXT.get(n, n) for n, ok in checks.items() if ok == 0]
    if not f["agree_b"]:
        out.append("a second way of asking gave a different answer")
    if not f["agree_crop"]:
        out.append("re-reading an enlarged crop did not confirm it")
    if f["a_conf"] in (0, 1):
        out.append("Patram said its own confidence is " + ("low" if f["a_conf"] == 0 else "medium"))
    if row["why"] and status != "accept":
        out.append(f"Patram: {row['why'][:160]}")
    if status == REVIEW and not out:
        out.append("trust score is below the accept threshold")
    return out


def judge(rec, replies, gate):
    """Score already-collected replies. rec needs doc_id and schema; labels are not used."""
    schema = rec.get("schema", "gst")
    if gate.info.get("schema", schema) != schema:
        raise ValueError(f"gate was fitted for {gate.info['schema']}, not {schema}")
    rows = doc_rows({**rec, "fields": rec.get("fields") or {}}, replies)
    checks = check_fields({r["field"]: r["pred"] for r in rows}, schema)
    out = []
    for r, s in zip(rows, gate.scorer.score(rows)):
        st = decide(r, s, gate.tau)
        out.append({"field": r["field"], "label": fields_of(schema)[r["field"]][0], "value": r["pred"],
                    "status": st, "score": round(float(s), 4), "reasons": reasons(r, checks[r["field"]], st)})
    return {"doc_id": rec["doc_id"], "schema": schema, "fields": out}


def ask_patram(img, client, schema="gst", workers=6):
    """All six Patram calls for one page. A failed call raises: a missing signal must not look like a good one."""
    from concurrent.futures import ThreadPoolExecutor
    im = load_image(img)
    views = {**crops(im)}
    prompts = prompts_for(schema)
    with ThreadPoolExecutor(workers) as pool:
        futs = {p: pool.submit(client.chat, views.get(p, im), prompts[p], MAX_TOKENS[p]) for p in PROMPT_IDS}
        return {p: f.result() for p, f in futs.items()}


def read_document(img, client, gate, schema="gst", doc_id="document", workers=6):
    return judge({"doc_id": doc_id, "schema": schema}, ask_patram(img, client, schema, workers), gate)
