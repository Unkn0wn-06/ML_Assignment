"""Register existing balanced reports without running any models."""

import argparse
from pathlib import Path

from data_centre_rl.experiment_store import ROOT, import_balanced, import_validation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=ROOT / "artifacts/balanced_experiments"
    )
    directory = parser.parse_args().directory
    if (directory / "validation/historical.csv").is_file():
        print("Cooling action validation", import_validation(directory / "validation").name)
    for manifest in sorted(directory.glob("*/manifest.json")):
        print(manifest.parent.name, import_balanced(manifest.parent).name)
