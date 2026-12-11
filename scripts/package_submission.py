"""Package the recorded dashboard inputs and checkpoints from the reference checkout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def collect():
    art = ROOT / "artifacts"
    library = art / "saved_experiments"
    with (art / "deadline/verified_history.csv").open(newline="") as stream:
        ids = {r["artifact"] for r in csv.DictReader(stream)}
    ids.update(["98c68865e2b9578fa884d4336437abc5", "d6985b933e075d3a8c9135baaba39b29"])
    prefs = library / "presentation.json"
    if prefs.exists() and (default := json.loads(prefs.read_bytes()).get("default")):
        ids.add(default)
    roots = [
        ROOT / "data/raw/AAU",
        art / "deadline",
        art / "phase_6b_1",
        art / "phase_6b_2",
        art / "phase_6b_2r",
        art / "balanced_experiments",
        art / "presentation_packages",
        art / "ui_redesign/20261208",
        art / "duration_studies/2026-12-07-ea947699244b4691a6ffff05d6185875",
    ]
    roots.extend(library / identifier for identifier in sorted(ids))
    files = set((art / "duration_studies").glob("*/run_summary.csv"))
    if prefs.exists():
        files.add(prefs)
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        files.update(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted(files)


def main(output):
    files = collect()
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        hashes = {}
        for p in files:
            name = p.relative_to(ROOT).as_posix()
            contents = p.read_bytes()
            hashes[name] = hashlib.sha256(contents).hexdigest()
            archive.writestr(name, contents)
        archive.writestr("artifacts/submission_sha256.json", json.dumps(hashes, indent=2))
    print(f"{len(files)} files, {output.stat().st_size:,} bytes: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="New ZIP path outside the input directories")
    main(parser.parse_args().output)
