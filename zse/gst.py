"""GSTIN format and check digit, and state codes.

GSTIN = 2-digit state code + 10-char PAN + entity number + 'Z' (default) + check char.
The check char is Luhn mod 36 over the first 14 characters (same scheme as python-stdnum).
"""
import re

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z][A-Z][0-9A-Z]$")

STATE_CODES = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh",
    "24": "Gujarat", "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra",
    "29": "Karnataka", "30": "Goa", "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu",
    "34": "Puducherry", "35": "Andaman and Nicobar Islands", "36": "Telangana",
    "37": "Andhra Pradesh", "38": "Ladakh",
}


def check_char(first14: str) -> str:
    """Luhn mod 36 check character for the first 14 GSTIN characters."""
    total = 0
    for i, ch in enumerate(first14.upper()):
        v = ALPHABET.index(ch) * (2 if i % 2 else 1)
        total += v // 36 + v % 36
    return ALPHABET[(36 - total % 36) % 36]


def is_valid_gstin(value) -> bool:
    if not isinstance(value, str):
        return False
    g = re.sub(r"\s", "", value).upper()
    return bool(GSTIN_RE.match(g)) and g[2:4] != "" and g[:2] in STATE_CODES and check_char(g[:14]) == g[14]


def state_of(gstin) -> str | None:
    if isinstance(gstin, str) and len(gstin) >= 2:
        return STATE_CODES.get(gstin[:2])
    return None
