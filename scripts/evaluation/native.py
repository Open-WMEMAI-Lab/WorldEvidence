"""Run the native planning evaluations and compare their saved summaries."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/pla"
REFERENCE = ROOT / "results/pla"

SHARED = ("base_native.py", "protocol.json", "closed_loop.py",
          "closed_loop_protocol.json", "menu_experiment.py", "menu_protocol.json")
STUDIES = {
    "PLA05H": ("pla05h", ("run_native.py", "protocol.json"),
               "native_receipt.json", "pla05h/results/native_receipt.json"),
    "PLA05I": ("pla05i/remedy", ("run_observer.py", "base_native.py",
               "protocol.json", "observer_protocol.json"),
               "summary.json", "pla05i/remedy/results/summary.json"),
    "PLA05J": ("pla05j-k", ("closed_loop.py", *SHARED),
               "closed_loop.json", "pla05j/results/closed_loop.json"),
    "PLA05K": ("pla05j-k", ("menu_experiment.py", *SHARED),
               "menu.json", "pla05k/summary.json"),
    **{f"PLA05{letter}": (f"pla05{letter.lower()}", ("run.py", "protocol.json"),
                         "summary.json", f"pla05{letter.lower()}/results/summary.json")
       for letter in "MOP"},
}


def copy_inputs(source, destination, filenames):
    destination.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(filenames):
        shutil.copy2(source / name, destination / name)
    (destination / "results").mkdir()


def run(study, output):
    group, files, summary, reference = STUDIES[study]
    output.mkdir(parents=True, exist_ok=False)
    directory = output / group
    copy_inputs(SOURCE / group, directory, files)
    if study in ("PLA05M", "PLA05O", "PLA05P"):
        shared = output / "repro_ijk/WorldEvidence_PLA05IJK/pla05j"
        copy_inputs(SOURCE / "pla05j-k", shared, SHARED)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MUJOCO_GL="egl")
    subprocess.run([sys.executable, str(directory / files[0])],
                   cwd=directory, env=env, check=True)
    actual = directory / "results" / summary
    expected = REFERENCE / reference
    if json.loads(actual.read_text()) != json.loads(expected.read_text()):
        raise ValueError(f"{study}: summary differs from {reference}")
    print(f"{study}: summary matches {reference}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *STUDIES])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import numpy
    import mujoco

    if numpy.__version__ != "2.5.5" or mujoco.__version__ != "3.3.0":
        parser.error("Install NumPy 2.5.5 and MuJoCo 3.3.0.")
    selected = STUDIES if args.study == "all" else [args.study]
    root = args.output.resolve()
    for study in selected:
        run(study, root / study.lower())


if __name__ == "__main__":
    main()
