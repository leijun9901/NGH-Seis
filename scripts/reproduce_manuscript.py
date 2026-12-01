"""Evaluate the revised IID U-Nets against Tables 4–6."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from reproduce_reported_results import download, extract_bundle

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=ROOT / "outputs/manuscript")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--task",
        choices=["1", "2", "both"],
        default="both",
        help="Manuscript numbering: 1 saturation, 2 acoustic properties",
    )
    args = parser.parse_args()
    archive = json.loads((ROOT / "metadata/benchmark_assets.json").read_text())
    revision = json.loads((ROOT / "metadata/manuscript_benchmarks.json").read_text())
    assets = args.workdir / "downloads"
    assets.mkdir(exist_ok=True, parents=True)
    bundle = archive["bundle"]
    download(archive["base_url"] + bundle, assets / bundle, archive["assets"][bundle])
    release, integrity = extract_bundle(assets / bundle, args.workdir / "data")
    report = {"integrity": integrity, "tasks": {}}
    for task, spec in revision["tasks"].items():
        if args.task not in ("both", task):
            continue
        name = spec["checkpoint"]
        download(revision["checkpoint_base_url"] + name, assets / name, spec["asset"])
        metrics_file = args.workdir / f"task{task}_{spec['property']}.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_checkpoint.py"),
                "--release",
                str(release / "metadata"),
                "--checkpoint",
                str(assets / name),
                "--task",
                str(spec["archive_task"]),
                "--device",
                args.device,
                "--output",
                str(metrics_file),
            ],
            check=True,
        )
        evaluation = json.loads(metrics_file.read_text())
        values = evaluation["metrics"]
        comparisons = {}
        for key, digits in spec["decimal_places"].items():
            observed = round(values[key], digits)
            expected = spec["reported"][key]
            comparisons[key] = dict(
                expected=expected, observed=observed, matches=expected == observed
            )
        report["tasks"][task] = dict(
            property=spec["property"],
            device=evaluation["device"],
            amp=evaluation["evaluation_amp"],
            comparison=comparisons,
        )
    result = json.dumps(report, indent=2)
    (args.workdir / "comparison.json").write_text(result + "\n")
    print(result)
    if not all(
        row["matches"]
        for t in report["tasks"].values()
        for row in t["comparison"].values()
    ):
        raise SystemExit(
            "A rounded value differs; see comparison.json and the unrounded metrics."
        )


if __name__ == "__main__":
    main()
