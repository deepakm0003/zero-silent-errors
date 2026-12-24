"""Field sets ("schemas") per dataset, and their types.

Each record in labels.jsonl may carry "schema"; it defaults to "gst". Field keys are unique in meaning
across schemas (a key always has the same type), so normalisation can look types up by key alone.
"""

SCHEMAS = {
    # Our synthetic Indian GST tax invoices
    "gst": {
        "doc": "Indian GST tax invoice",
        "fields": {
            "seller_name": ("seller (supplier) name", "text"),
            "seller_gstin": ("seller GSTIN", "gstin"),
            "buyer_name": ("buyer (recipient) name", "text"),
            "buyer_gstin": ("buyer GSTIN", "gstin"),
            "invoice_number": ("invoice number", "id"),
            "invoice_date": ("invoice date", "date"),
            "taxable_value": ("total taxable value before tax", "amount"),
            "cgst": ("total CGST amount", "amount"),
            "sgst": ("total SGST amount", "amount"),
            "igst": ("total IGST amount", "amount"),
            "total": ("invoice grand total", "amount"),
        },
    },
    # SROIE (ICDAR 2019) task 3: scanned receipts, mostly from Malaysia
    "sroie": {
        "doc": "scanned shop receipt",
        "fields": {
            "company": ("name of the company or shop that issued the receipt", "text"),
            "address": ("address of the company or shop", "text"),
            "date": ("date of the receipt", "date"),
            "total": ("total amount paid", "amount"),
        },
    },
    # CORD v2: Indonesian restaurant and shop receipts (amounts in rupiah, often with '.' or ',' as
    # thousands separators). Many fields are absent on many receipts: the right answer is then null.
    "cord": {
        "doc": "restaurant or shop receipt (Indonesian, amounts in rupiah)",
        "fields": {
            "subtotal": ("subtotal before tax and service", "amount"),
            "discount": ("discount amount", "amount"),
            "service": ("service charge amount", "amount"),
            "tax": ("tax amount", "amount"),
            "total": ("total amount to pay", "amount"),
            "cash": ("cash amount paid by the customer", "amount"),
            "change": ("change given back to the customer", "amount"),
        },
    },
}

FIELD_TYPE = {}
for _s in SCHEMAS.values():
    for _k, (_, _t) in _s["fields"].items():
        assert FIELD_TYPE.get(_k, _t) == _t, f"field {_k} has two types"
        FIELD_TYPE[_k] = _t


def fields_of(schema: str = "gst") -> dict:
    return SCHEMAS[schema]["fields"]


# Backwards-compatible names for the GST schema
FIELDS = fields_of("gst")
FIELD_KEYS = list(FIELDS)
AMOUNT_FIELDS = [k for k, (_, t) in FIELDS.items() if t == "amount"]

# Statuses the system returns for every field
ACCEPT, REVIEW, ABSTAIN = "accept", "review", "abstain"
