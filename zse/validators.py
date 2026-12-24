"""Rule checks a careful clerk would do. Each returns per-field signals (1 = passes, 0 = fails,
None = not applicable). Rules never decide alone; they are features for the gate."""
from datetime import date

from . import gst
from .parsing import normalise
from .schema import FIELDS, fields_of


def check_fields(values: dict, schema: str = "gst") -> dict:
    """values: field -> raw value (strings or numbers, may be None). Returns field -> dict of checks."""
    if schema == "sroie":
        return _check_sroie(values)
    if schema == "cord":
        return _check_cord(values)
    return _check_gst(values)


def _valid_date(d, lo=date(1990, 1, 1), hi=date(2030, 12, 31)):
    if not d or len(d) != 10:
        return False
    try:
        return lo <= date.fromisoformat(d) <= hi
    except ValueError:
        return False


def _check_sroie(values):
    checks = {k: {} for k in fields_of("sroie")}
    if values.get("date") is not None:
        checks["date"]["date_valid"] = int(_valid_date(normalise("date", values["date"])))
    if values.get("total") is not None:
        t = normalise("total", values["total"])
        checks["total"]["amount_parses"] = int(t is not None and t > 0)
        checks["total"]["two_decimals_or_whole"] = int(t is not None and abs(round(t * 100) - t * 100) < 1e-6)
    for k in ("company", "address"):
        if values.get(k) is not None:
            s = str(values[k])
            checks[k]["has_letters"] = int(sum(ch.isalpha() for ch in s) >= 3)
    if values.get("address") is not None:
        checks["address"]["has_digits"] = int(any(ch.isdigit() for ch in str(values["address"])))
    return checks


def _check_cord(values):
    keys = fields_of("cord")
    v = {k: normalise(k, values.get(k)) for k in keys}
    checks = {k: {} for k in keys}
    for k in keys:
        if values.get(k) is not None:
            checks[k]["amount_parses"] = int(v[k] is not None)
    t, cash, change = v["total"], v["cash"], v["change"]
    if t is not None and cash is not None and change is not None:
        ok = int(abs(cash - t - change) <= max(1.0, 0.001 * cash))  # change = cash - total
        for k in ("total", "cash", "change"):
            checks[k]["change_matches"] = ok
    elif t is not None and cash is not None:
        ok = int(cash + 1e-9 >= t)
        for k in ("total", "cash"):
            checks[k]["cash_covers_total"] = ok
    if t is not None and v["subtotal"] is not None:
        # total is subtotal, plus tax and service unless already included, minus any discount
        sub, tax, svc, disc = v["subtotal"], v["tax"] or 0.0, v["service"] or 0.0, abs(v["discount"] or 0.0)
        candidates = [sub, sub + tax, sub + svc, sub + tax + svc]
        ok = int(any(abs(c - disc - t) <= max(1.0, 0.01 * t) or abs(c - t) <= max(1.0, 0.01 * t) for c in candidates))
        for k in ("total", "subtotal") + tuple(x for x in ("tax", "service", "discount") if v[x] is not None):
            checks[k]["sum_plausible"] = ok
    return checks


def _check_gst(values):
    v = {k: normalise(k, values.get(k)) for k in FIELDS}
    raw = values
    checks = {k: {} for k in FIELDS}

    # format checks
    for k in ("seller_gstin", "buyer_gstin"):
        if raw.get(k) is not None:
            checks[k]["gstin_valid"] = int(gst.is_valid_gstin(str(raw[k])))
    if raw.get("invoice_date") is not None:
        d = v["invoice_date"]
        ok = False
        if d and len(d) == 10:
            try:
                ok = date(2017, 7, 1) <= date.fromisoformat(d) <= date(2027, 12, 31)  # GST began 1 Jul 2017
            except ValueError:
                ok = False
        checks["invoice_date"]["date_valid"] = int(ok)
    for k in ("taxable_value", "cgst", "sgst", "igst", "total"):
        if raw.get(k) is not None:
            checks[k]["amount_parses"] = int(v[k] is not None and v[k] >= 0)

    # cross-field checks
    tv, c, s, i, t = (v[k] for k in ("taxable_value", "cgst", "sgst", "igst", "total"))
    c0, s0, i0 = c or 0.0, s or 0.0, i or 0.0
    if tv is not None and t is not None:
        tax = c0 + s0 + i0
        # allow round-off of up to Rs 1 (invoices often round the total)
        ok = int(abs(tv + tax - t) <= 1.0)
        for k in ("taxable_value", "total", "cgst", "sgst", "igst"):
            if raw.get(k) is not None:
                checks[k]["sum_matches"] = ok
    if c is not None or s is not None:
        ok = int(c is not None and s is not None and abs(c - s) < 0.011)
        for k in ("cgst", "sgst"):
            if raw.get(k) is not None:
                checks[k]["cgst_eq_sgst"] = ok
    if tv:
        rate = (c0 + s0 + i0) / tv
        ok = int(any(abs(rate - r) < 0.0051 for r in (0.0, 0.05, 0.12, 0.18, 0.28, 0.03, 0.0025)))
        for k in ("cgst", "sgst", "igst"):
            if raw.get(k) is not None:
                checks[k]["rate_plausible"] = ok

    # intra-state supply uses CGST+SGST; inter-state uses IGST (place of supply approximated by buyer state)
    ss, bs = gst.state_of(v["seller_gstin"]), gst.state_of(v["buyer_gstin"])
    if ss and bs and (c or s or i):
        intra = ss == bs
        ok = int((intra and not i0 and c0 > 0) or (not intra and i0 > 0 and not c0 and not s0))
        for k in ("cgst", "sgst", "igst", "seller_gstin", "buyer_gstin"):
            if raw.get(k) is not None:
                checks[k]["tax_type_matches_states"] = ok
    return checks


def summarise(field_checks: dict) -> dict:
    """Collapse one field's checks into features."""
    vals = [x for x in field_checks.values() if x is not None]
    return {
        "rules_n": len(vals),
        "rules_failed": sum(1 for x in vals if x == 0),
        "rules_all_pass": int(bool(vals) and all(vals)),
    }
