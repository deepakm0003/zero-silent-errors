"""One-command CPU reproduction from the release archive. No model weights required."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT/"submission"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", type=Path, help="keep the two verified gates in this folder, for the upload page")
    save = p.parse_args().save
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        with ZipFile(RELEASE/"Patram-Replay.zip") as z:
            for name in ("gst_synth", "cord"):
                for shard in (0, 1):
                    z.extract(f"runs/{name}_{shard}of2.jsonl", temp)
            z.extract("cord/labels.jsonl", temp)
        subprocess.run([sys.executable, "-m", "scripts.validate", "--folds", "--runs", str(temp/"runs"),
                        "--out", str(temp/"results"), "--cord-labels", str(temp/"cord/labels.jsonl")],
                       cwd=ROOT, check=True)
        for name in ("gst_synth", "cord"):
            src = name+".json"
            expected = json.loads((RELEASE/src).read_text(encoding="utf8"))
            observed = json.loads((temp/"results"/src).read_text(encoding="utf8"))
            for group in ("test", "conditions", "folds", "scan_all", "without_scan"):
                if expected.get(group) != observed.get(group):
                    raise ValueError(f"{name} {group} changed. Check dependency versions and data.")
            def decisions(path):
                return [(r["doc_id"], r["field"], r["pred"], r["status"], r["correct"]) for r in
                        map(json.loads, (path/(name+"_test.jsonl")).read_text(encoding="utf8").splitlines())]
            if decisions(RELEASE) != decisions(temp/"results"):
                raise ValueError(f"{name}: per-field replay differs")
            print(name, "matched all released test decisions and summary counts.")
        if save:  # reached only when every released decision matched
            save.mkdir(parents=True, exist_ok=True)
            for name in ("gst_synth", "cord"):
                shutil.copy(temp/"results"/(name+".joblib"), save)
            print("Verified gates saved to", save)


if __name__ == "__main__":
    main()
