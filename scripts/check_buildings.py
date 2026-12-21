r"""Check a converted ``buildings`` dataset; exits with 1 if any check fails.

Usage::

    python scripts/check_buildings.py data/buildings [--csv-root DIR]

With ``--csv-root`` (the folder that holds the extracted CSVs), one randomly chosen CSV per set is
compared with the arrays value by value, including its ``time`` column.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SOURCES, TARGETS, EXCITATIONS = 450, 144, 3
ROWS = {"sources": 35_039, "octdec": 8_832, "year2": 35_040}
START = {"sources": 1, "octdec": 26_208, "year2": 35_040}
COLUMNS = ["weaBusHDifHor", "weaBusHDirNor", "weaBusTDryBul", "thermalZoneTAir", "u"]
CSV_DIRS = {
    "sources": ["sources_PI/_internal", "sources_PRBS/PRBS", "sources_Ramp/Ramp"],
    "targets_PI": ["targets_PI/_internal"],
    "targets_RW": ["targets_RW/StepwiseRandom"],
}


def main() -> int:
    """Run all checks and print one line for each."""
    parser = argparse.ArgumentParser(description="Check a converted buildings dataset")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--csv-root", type=Path)
    args = parser.parse_args()
    failures = 0

    def check(ok: bool, text: str) -> None:
        nonlocal failures
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)

    config = yaml.safe_load((args.dataset / "buildings.yaml").read_text())
    shapes, starts = config["metadata"]["matrix_shapes"], config["metadata"]["matrix_start_index"]
    ids: dict[str, list[str]] = {}
    for line in (args.dataset / "building_ids.txt").read_text().splitlines()[1:]:
        set_name, column, building = line.split("\t")
        ids.setdefault(set_name, []).append(building)
        if int(column) != len(ids[set_name]) - 1:
            check(False, f"building_ids.txt: columns out of order at {line!r}")
    check(len(ids["sources"]) == SOURCES * EXCITATIONS, f"{len(ids['sources'])} source series")
    check(len(set(ids["sources"])) == SOURCES, f"{len(set(ids['sources']))} distinct source buildings")
    check(ids["sources"] == ids["sources"][:SOURCES] * EXCITATIONS, "same building order in every source excitation")
    check(len(ids["targets_PI"]) == TARGETS and len(ids["targets_RW"]) == TARGETS, f"{len(ids['targets_PI'])} targets")
    check(ids["targets_PI"] == ids["targets_RW"], "PI and RW targets have the same building order")
    check("stride" not in str(config["pairs"]) and len(config["pairs"]) == 12, "12 pairs, no per-pair stride")

    arrays = {}
    for path in sorted(args.dataset.glob("*/*.npz")):
        with np.load(path) as f:
            array = f["data"]
        kind = next(k for k in ROWS if k in path.name)
        n = SOURCES * EXCITATIONS if kind == "sources" else TARGETS
        channels = 3 if "noisy" in path.name else 5
        name = path.name
        check(array.shape == (ROWS[kind], n, channels) == tuple(shapes[name]), f"{name}: shape {array.shape}")
        check(array.dtype == np.float32 and bool(np.isfinite(array).all()), f"{name}: float32, no NaN or inf")
        check(starts[name] == START[kind], f"{name}: first step {starts[name]}")
        low, high = array.min(axis=(0, 1)), array.max(axis=(0, 1))
        print(f"     range per channel: {[f'{a:.4g}..{b:.4g}' for a, b in zip(low, high)]}")
        check(low[0] >= 0 and low[1] >= 0 and 230 < low[2] and high[2] < 330, f"{name}: plausible weather")
        if channels == 5:
            check(low[4] >= 0 and high[4] <= 1, f"{name}: u in [0, 1]")
            check(250 < low[3] and high[3] < 350, f"{name}: plausible indoor temperature")
            arrays[path.stem] = array
    check(len(shapes) == 10, "10 data files")
    for kind in ("octdec", "year2"):
        pi, rw = arrays[f"targets_PI_{kind}"], arrays[f"targets_RW_{kind}"]
        check(np.array_equal(pi[..., :3], rw[..., :3]), f"{kind}: PI and RW columns have identical weather")

    subset = yaml.safe_load((args.dataset / "tuning_subset.yaml").read_text())
    train, val, targets = subset["source_train_ids"], subset["source_validation_ids"], subset["target_ids"]
    check((len(train), len(val), len(targets)) == (48, 16, 64), "tuning subset has 48 / 16 / 64 buildings")
    check(not set(train) & set(val) and set(train + val) <= set(ids["sources"]), "source subsets are disjoint")
    check(set(targets) <= set(ids["targets_PI"]), "target subset exists")
    for name, chosen in (("train", train), ("validation", val), ("targets", targets)):
        for i, key in enumerate(chosen[0].split("_")[::2]):
            counts = Counter(b.split("_")[2 * i + 1] for b in chosen)
            print(f"     {name} {key}: {dict(sorted(counts.items()))}")

    if args.csv_root is not None:
        rng = np.random.default_rng(1)
        for set_name, folders in CSV_DIRS.items():
            for e, folder in enumerate(folders):
                n = SOURCES if set_name == "sources" else TARGETS
                column = e * n + int(rng.integers(n))
                frame = pd.read_csv(args.csv_root / folder / f"_{ids[set_name][column]}.csv", index_col=0)
                values = frame[COLUMNS].to_numpy(np.float32)
                time = frame["time"].to_numpy()
                for stem in [s for s in arrays if s.startswith(set_name)]:
                    kind = next(k for k in ROWS if k in stem)
                    rows = slice(START[kind] - 1, START[kind] - 1 + ROWS[kind])
                    same = np.array_equal(arrays[stem][:, column], values[rows])
                    grid = np.array_equal(time[rows], 900 * (START[kind] + np.arange(ROWS[kind])))
                    check(same and grid, f"{stem} column {column} equals {folder} CSV, times match")
    print(f"{failures} checks failed" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
