"""Run the archived QC0 analyses using explicit input and output roots."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "baseline": ("run_pmost_batch_pipeline.py",),
    "core": (
        "run_measured_h_qc0_strict_reanalysis.py",
        "run_fast_supplemental_experiments.py",
        "run_strict_reliability_ablation_and_nested_weights.py",
    ),
    "wave2": ("wave2/physics.py", "wave2/ablation.py",
              "wave2/energy_closure.py", "wave2/screening.py"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    data = args.data_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    if not data.is_dir() or output.is_relative_to(data) or data.is_relative_to(output):
        parser.error("Use a data directory and a separate output directory.")
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PMOST_DATA_DIR=str(data), PMOST_OUTPUT_DIR=str(output),
               PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    scripts = STAGES["core"] + STAGES["wave2"] if args.stage == "all" else STAGES[args.stage]
    for script in scripts:
        subprocess.run([sys.executable, str(ROOT / "src" / script)], env=env, check=True)


if __name__ == "__main__":
    main()
