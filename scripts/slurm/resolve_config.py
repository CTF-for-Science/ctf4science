"""Apply completed tuning settings to a queued full evaluation's config."""

import sys
from pathlib import Path

import yaml
from submit import apply_tuned


def resolve_config(base: Path, best: Path, keep: list[str], output: Path) -> None:
    config = yaml.safe_load(base.read_text())
    tuned = yaml.safe_load(best.read_text())
    if config["model"]["name"] != tuned["model"]["name"]:
        raise ValueError(f"{best} belongs to a different model from {base}")
    if config["dataset"]["name"] != tuned["dataset"]["name"] or not (
        set(tuned["dataset"]["pair_id"]) <= set(config["dataset"]["pair_id"])
    ):
        raise ValueError(f"{best} belongs to different tasks from {base}")
    config["model"] = apply_tuned(config["model"], tuned["model"], keep)
    output.write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    base_file, best_file, keep_keys, output_file = sys.argv[1:]
    resolve_config(Path(base_file), Path(best_file), keep_keys.split(",") if keep_keys else [], Path(output_file))
