"""Loaders that convert public benchmarks into our labels.jsonl format (evaluation only, never training Patram)."""
import hashlib


def train_or_cal(key: str, cal_share: int = 30) -> str:
    """Deterministically split a benchmark's official training set into our train / calibration parts."""
    return "cal" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100 < cal_share else "train"
