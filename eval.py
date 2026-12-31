"""Reproduce WorldEvidence studies and verify their recorded inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def catalog():
    return read_json(ROOT / "config/eval/studies.json")["studies"]


def supporting_studies():
    return read_json(ROOT / "config/eval/studies.json").get("supporting_studies", [])


def inventory(study_id=None, *, include_presentation=False):
    document = read_json(ROOT / "data/archive_inventory.json")
    if study_id is None:
        rows = document["archives"]
        return {**document, "archives": [row for row in rows if include_presentation or row.get("role") not in {"presentation", "checkpoint_copy", "publisher_backup", "verification_record"}]}
    if study_id.upper() == "PUSHT_TABLE":
        study = next(s for s in catalog() if s["id"] == "PLA05R")
        receipt = read_json(ROOT / "results/evaluations/pusht/table.json")
        wanted = set(study["table_archives"])
        if len(wanted) != 5 or wanted != {row["archive_sha256"] for row in receipt["verified_cohorts"]}:
            raise ValueError("PushT table archive identities differ")
    else:
        record = next((s for s in catalog() + supporting_studies()
                       if s["id"] == study_id.upper()), None)
        if record is None:
            raise ValueError(f"Unknown study: {study_id}")
        wanted = set(record["archives"])
    selected = [row for row in document["archives"] if row["sha256"] in wanted]
    if {row["sha256"] for row in selected} != wanted:
        raise ValueError(f"Archive index mismatch: {study_id}")
    return {**document, "archives": [row for row in selected if include_presentation or row.get("role") not in {"presentation", "checkpoint_copy", "publisher_backup", "verification_record"}]}


def validate_catalog():
    studies = catalog()
    required = {f"V{i}" for i in range(1, 16)} | {"PLA01", "PLA02"}
    required |= {f"PLA03{c}" for c in "ABCDE"}
    required |= {f"PLA04{c}" for c in "ABCDE"}
    required |= {f"PLA05{c}" for c in "ABCDEFGHIJKLMNOPQRS"}
    ids = [s["id"] for s in studies]
    if len(ids) != len(set(ids)) or set(ids) != required:
        raise ValueError("Study coverage is incomplete or ambiguous")
    known = {row["sha256"] for row in inventory(include_presentation=True)["archives"]}
    for study in studies + supporting_studies():
        for path in study["sources"] + study["records"] + study.get("environment_files", []) + study.get("protocol_files", []) + study.get("results", []):
            if not (ROOT / path).exists():
                raise FileNotFoundError(path)
        for path, expected in study.get("source_file_hashes", {}).items():
            if file_sha256(ROOT / path) != expected:
                raise ValueError(f"Source checksum mismatch: {path}")
        if not study["archives"]:
            raise ValueError(f"No archive records for {study['id']}")
        for digest in study["archives"]:
            if digest not in known:
                raise ValueError(f"Archive index mismatch: {digest}")
        plan = reader_plan(study["id"], ROOT / "runs/reproduction")
        if not (plan["execution_stages"] or plan["available_routes"] or plan["manual_workflows"]):
            raise ValueError(f"No evaluation procedure: {study['id']}")
    return studies


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_data():
    data = ROOT / "data"
    datasets = read_json(data / "manifest.json")["datasets"]
    for dataset in datasets:
        for key in ("source", "local_manifest", "suite_hashes", "fetch",
                    "prepare", "environment", "study_catalog"):
            value = dataset.get(key)
            if value and not value.startswith(("https://", "http://")):
                if not (data / value).exists():
                    raise FileNotFoundError(value)
        subset = dataset.get("source_subset", {})
        for key in ("selection", "recovery", "download", "range_manifest"):
            value = subset.get(key)
            if value and not (data / value).is_file():
                raise FileNotFoundError(value)
        expected = subset.get("range_manifest_sha256")
        if expected:
            value = subset.get("range_manifest")
            if not value or file_sha256(data / value) != expected:
                raise ValueError(f"Dataset range manifest checksum mismatch: {value}")

    preplay = next(d for d in datasets if d["name"] == "PreplayWM-OOD")
    manifest = read_json(data / preplay["local_manifest"])
    checksums = read_json(data / preplay["suite_hashes"])
    for row in checksums:
        # The upstream archive used dataset/ as its directory name.
        path = data / Path(row["path"]).relative_to("dataset")
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {path}")
    tasks = 0
    for suite in manifest["suites"]:
        spec = read_json(data / "preplaywm" / suite["file"])
        if len(spec["tasks"]) != suite["num_tasks"]:
            raise ValueError(f"Task count mismatch: {suite['file']}")
        tasks += len(spec["tasks"])
    if len(manifest["suites"]) != preplay["suites"] or tasks != preplay["tasks"]:
        raise ValueError("OOD suite coverage mismatch")
    return len(manifest["suites"]), tasks


def command_list(args):
    python = sys.executable
    if args.study == "fetch":
        return [
            [python, "-m", "worldevidence.collect", "--out", str(args.output),
             "--contexts", str(args.contexts)],
            [python, "-m", "worldevidence.analyze", "--out", str(args.output)],
        ]
    return [[python, str(ROOT / "scripts/evaluation/pla05bc.py"), args.study[-1],
             str(args.archive), "--output", str(args.output), "--workspace", str(args.workspace.resolve())]]


def reader_plan(study_id, workspace):
    """Describe the registered protocol without running any command."""
    rows = catalog() + supporting_studies()
    row = next((item for item in rows if item["id"] == study_id.upper()), None)
    if row is None:
        raise ValueError(f"Unknown study: {study_id}")
    workflow = row.get("reader_workflow", {})
    stages = row.get("execution_stages", [])
    locations = workflow.get("stage_cwd", ["workspace"] * len(stages))
    if len(locations) != len(stages):
        raise ValueError(f"Stage directory count mismatch: {row['id']}")
    directories = {"repository": ROOT, "workspace": workspace}

    def command(cwd, argv):
        if cwd not in directories or not isinstance(argv, list) or not argv or not all(
                isinstance(arg, str) and arg for arg in argv):
            raise ValueError(f"Invalid command metadata: {row['id']}")
        # Translate the one documented source-export path if the reader chooses
        # a different --workspace. The experiment-relative paths stay unchanged.
        default = "runs/reproduction"
        expanded = [
            str(ROOT / arg.removeprefix("{repository}/"))
            if arg.startswith("{repository}/") else
            str(workspace / arg[len(default):].lstrip("/"))
            if arg == default or arg.startswith(default + "/") else arg
            for arg in argv
        ]
        return {"cwd": str(directories[cwd]), "argv": expanded}

    manual = workflow.get("manual_workflows", [])
    for item in manual:
        if not item.get("title") or not item.get("working_directory"):
            raise ValueError(f"Incomplete original procedure: {row['id']}")
        if not (item.get("protocol") or item.get("notebook") or item.get("commands")):
            raise ValueError(f"Missing original evaluation procedure: {row['id']}")
        for key in ("protocol", "notebook"):
            if item.get(key):
                relative = Path(item[key].split("#", 1)[0])
                if relative.is_absolute() or ".." in relative.parts or not (ROOT / relative).is_file():
                    raise ValueError(f"Missing procedure file: {relative}")
        for argv in item.get("commands", []):
            if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) and arg for arg in argv):
                raise ValueError(f"Invalid original command: {row['id']}")

    plan = {
        "id": row["id"],
        "title": row["title"],
        "scope": "Inspect commands and prerequisites without execution.",
        "environment_files": row.get("environment_files", []),
        "protocol_files": row.get("protocol_files", []),
        "sources": row["sources"],
        "results": row["results"],
        "archive_identities": len(inventory(row["id"])["archives"]),
        "optional_archive_identities": len(row["archives"]) - len(inventory(row["id"])["archives"]),
        "runtime": {key: row[key] for key in ("training_runtime", "evaluation_runtime",
                                             "runtime_requirements", "pusht_runtime")
                    if key in row},
        "prerequisites": workflow.get("prerequisites", []),
        "depends_on": workflow.get("depends_on", []),
        "environment_variables": workflow.get("environment_variables", {}),
        "setup": [command("repository", ["python", "prepare.py", "--output", str(workspace)])]
                 if stages else [],
        "execution_stages": [],
        "available_routes": [],
        "manual_workflows": manual,
    }
    plan["setup"] += [command(item["cwd"], item["argv"]) for item in workflow.get("setup", [])]
    plan["execution_stages"] = [command(cwd, argv) for cwd, argv in zip(locations, stages)]
    plan["available_routes"] += [
        {"scope": item["scope"], **command(item["cwd"], item["argv"])}
        for item in workflow.get("alternative_stages", [])
    ]
    if row["id"] in {"PLA05H", "PLA05I", "PLA05J", "PLA05K", "PLA05M", "PLA05O", "PLA05P"}:
        plan["available_routes"].append({
            "scope": "Native planning evaluation through the existing runner.",
            **command("repository", ["python", "eval.py", "native", row["id"],
                                      "--output", f"runs/native/{row['id'].lower()}"]),
        })
    if row["id"] in {"V12", "V13", "V14", "V15"}:
        plan["available_routes"].append({
            "scope": "Reaggregate saved measurements; does not rerun native/model execution.",
            **command("repository", ["python", "eval.py", "reaggregate", row["id"],
                                      "--output", f"runs/results/{row['id'].lower()}"]),
        })
    if row["id"] in {"PLA05B", "PLA05C"}:
        plan["available_routes"].append({
            "scope": "Archive-based runner; replace ARCHIVE_PATH with the checksum-verified input.",
            **command("repository", ["python", "eval.py", row["id"].lower(), "--archive",
                                      "ARCHIVE_PATH", "--output", f"runs/{row['id'].lower()}"]),
        })
    if row["id"] == "PLA05R":
        for scope, argv in (
                ("List the five checksum-pinned inputs for the PushT table.",
                 ["python", "eval.py", "list", "PUSHT_TABLE"]),
                ("Download the study package.",
                 ["python", "scripts/data/study_archives.py", "--id", "PUSHT_TABLE", "--output", "runs/downloads"]),
                ("Collect the five source archives.",
                 ["python", "eval.py", "collect-archives", "runs/downloads", "--id", "PUSHT_TABLE", "--output", "runs/archives"]),
                ("Verify the five source archives.",
                 ["python", "eval.py", "archives", "runs/archives", "--id", "PUSHT_TABLE"]),
                ("Recompute the saved six-model PushT table; no fresh model inference.",
                 ["python", "eval.py", "checkpoint-table", "runs/archives",
                  "--output", "runs/pusht_checkpoint_table.json"])):
            plan["available_routes"].append({"scope": scope, **command("repository", argv)})
    return plan


def print_reader_plan(plan):
    print(f"{plan['id']}: {plan['title']}")
    print(plan["scope"])
    for key, label in (("environment_files", "Environment"),
                       ("protocol_files", "Protocols"), ("sources", "Source"),
                       ("results", "Saved results"), ("depends_on", "Required studies")):
        items = plan[key]
        if items:
            print(f"{label}: " + ", ".join(items))
    print(f"Numerical archive identities: {plan['archive_identities']} (see eval.py list {plan['id']})")
    if plan["optional_archive_identities"]:
        print(f"Optional media/checkpoint copies: {plan['optional_archive_identities']}")
    for item in plan["prerequisites"]:
        print(f"Prerequisite: {item}")
    if plan["environment_variables"]:
        print("Set before execution: " +
              " ".join(f"{key}={value}" for key, value in plan["environment_variables"].items()))
    for key, label in (("setup", "Setup"), ("execution_stages", "Registered stages"),
                       ("available_routes", "Existing runner routes")):
        if not plan[key]:
            continue
        print(label + ":")
        for item in plan[key]:
            if item.get("scope"):
                print("  " + item["scope"])
            print("  cwd: " + item["cwd"])
            print("  " + shlex.join(item["argv"]))
    for item in plan["manual_workflows"]:
        print(f"Original protocol: {item['title']}")
        print(f"  Working directory: {item['working_directory']}")
        for key, label in (("inputs", "Inputs"), ("protocol", "Protocol"), ("notebook", "Notebook")):
            if item.get(key):
                print(f"  {label}: {item[key]}")
        for argv in item.get("commands", []):
            print("  " + shlex.join(argv))
    if not plan["execution_stages"] and not plan["available_routes"] and not plan["manual_workflows"]:
        print("Follow the listed source/protocol and README; no command sequence is registered here.")
    if plan["runtime"]:
        print("Runtime details: see --json or the study catalog.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT / "runs/reproduction")
    studies = parser.add_subparsers(dest="study", required=True)
    ls = studies.add_parser("list", help="List the V1–V15 and PLA study catalog")
    ls.add_argument("id", nargs="?", help="Show a study's source and archive records")
    plan = studies.add_parser("plan", help="Inspect the registered study commands and prerequisites")
    plan.add_argument("id")
    plan.add_argument("--json", action="store_true", help="Print a structured command plan")
    studies.add_parser("verify", help="Verify the study catalog and experiment sources")
    studies.add_parser("verify-results", help="Verify saved measurement files")
    studies.add_parser("verify-data", help="Verify dataset references and OOD task files")
    for name, help_text in (("results", "List or export saved measurements"),
                            ("reaggregate", "Recompute supported tables from saved measurements")):
        result = studies.add_parser(name, help=help_text)
        result.add_argument("id")
        result.add_argument("--output", type=Path, required=name == "reaggregate")

    native = studies.add_parser("native", help="Run native planning evaluations")
    native.add_argument("id", choices=["all", "PLA05H", "PLA05I", "PLA05J",
                                       "PLA05K", "PLA05M", "PLA05O", "PLA05P"])
    native.add_argument("--output", type=Path, required=True)

    table = studies.add_parser("checkpoint-table", help="Recompute the PushT checkpoint comparison")
    table.add_argument("archives", type=Path)
    table.add_argument("--output", type=Path)
    table.add_argument("--allow-partial", action="store_true")

    archives = studies.add_parser("archives", help="Verify locally acquired archives")
    archives.add_argument("archives", type=Path)
    archives.add_argument("--id", help="Verify archives for one study")
    archives.add_argument("--allow-partial", action="store_true")
    archives.add_argument("--include-auxiliary", "--include-presentation", dest="include_presentation", action="store_true", help="Also check presentation, duplicate checkpoint, publisher cache and verification records")

    collect = studies.add_parser("collect-archives", help="Collect archive files by SHA-256")
    collect.add_argument("sources", type=Path, nargs="+")
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--id", help="Collect archives for one study")
    collect.add_argument("--allow-partial", action="store_true")
    collect.add_argument("--include-auxiliary", "--include-presentation", dest="include_presentation", action="store_true", help="Also collect presentation, duplicate checkpoint, publisher cache and verification records")

    fetch = studies.add_parser("fetch", help="Run the historical FetchPush experiment")
    fetch.add_argument("--contexts", type=int, default=2)
    fetch.add_argument("--output", type=Path, required=True)

    for name in ("pla05b", "pla05c"):
        study = studies.add_parser(name, help=f"Reproduce {name.upper()} from its archive")
        study.add_argument("--archive", type=Path, required=True)
        study.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.study in {"archives", "collect-archives"}:
        try:
            selected_inventory = inventory(args.id, include_presentation=args.include_presentation)
        except ValueError as error:
            parser.error(str(error))
    if args.study == "plan":
        try:
            item = reader_plan(args.id, args.workspace.resolve())
        except ValueError as error:
            parser.error(str(error))
        if args.json:
            print(json.dumps(item, indent=2))
        else:
            print_reader_plan(item)
        return
    if args.study == "list":
        records = catalog() + supporting_studies()
        if args.id:
            if args.id.upper() == "PUSHT_TABLE":
                print(json.dumps(inventory(args.id), indent=2))
                return
            row = next((s for s in records if s["id"] == args.id.upper()), None)
            if row is None:
                parser.error(f"Unknown study: {args.id}")
            print(json.dumps(row, indent=2))
        else:
            for row in records:
                print(f"{row['id']:<8} {row['title']}")
        return
    if args.study in {"verify", "verify-data"}:
        suites, tasks = validate_data()
        print(f"Verified dataset references and {suites} OOD suites ({tasks} tasks).")
        if args.study == "verify-data":
            return
        records = validate_catalog()
        subprocess.run([sys.executable, str(ROOT / "prepare.py"), "--check"], check=True)
        print(f"Verified source and archive references for {len(records)} main studies and {len(supporting_studies())} supporting studies.")
        return
    if args.study in {"results", "reaggregate"}:
        command = [sys.executable, str(ROOT / "scripts/evaluation/measurements.py"), args.id,
                   "--root", str(ROOT)]
        if args.output:
            command += ["--output", str(args.output.resolve())]
        if args.study == "reaggregate":
            command.append("--reaggregate")
        subprocess.run(command, check=True)
        return
    if args.study == "native":
        subprocess.run([sys.executable, str(ROOT / "scripts/evaluation/native.py"),
                        args.id, "--output", str(args.output.resolve())], check=True)
        return
    if args.study == "checkpoint-table":
        command = [sys.executable, str(ROOT / "scripts/evaluation/pusht.py"), str(args.archives.resolve())]
        if args.output:
            command += ["--output", str(args.output.resolve())]
        if args.allow_partial:
            command.append("--allow-partial")
        raise SystemExit(subprocess.run(command).returncode)
    if args.study == "verify-results":
        subprocess.run([sys.executable, str(ROOT / "scripts/verification/results.py"), "--results", str(ROOT / "results")], check=True)
        return
    if args.study == "collect-archives":
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "archives.json"
            manifest.write_text(json.dumps(selected_inventory), encoding="utf-8")
            command = [sys.executable, str(ROOT / "scripts/data/collect_archives.py"),
                       *(str(path.resolve()) for path in args.sources),
                       "--inventory", str(manifest), "--output", str(args.output.resolve())]
            if args.allow_partial:
                command.append("--allow-partial")
            raise SystemExit(subprocess.run(command).returncode)
    if args.study == "archives":
        if not args.archives.is_dir():
            parser.error(f"Archive directory not found: {args.archives}")
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "archives.json"
            manifest.write_text(json.dumps(selected_inventory), encoding="utf-8")
            command = [sys.executable, str(ROOT / "scripts/verification/archives.py"),
                       str(args.archives.resolve()), "--inventory", str(manifest)]
            if args.allow_partial:
                command.append("--allow-partial")
            raise SystemExit(subprocess.run(command).returncode)

    workspace = args.workspace.resolve()
    if not (workspace / "worldevidence").is_dir() or not (workspace / "scripts").is_dir():
        parser.error("Prepare a reproduction workspace with prepare.py first.")
    for name in ("output", "archive"):
        if hasattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    if hasattr(args, "archive") and not args.archive.is_file():
        parser.error(f"Archive not found: {args.archive}")
    if args.study == "fetch" and args.contexts < 1:
        parser.error("--contexts must be positive")
    for command in command_list(args):
        subprocess.run(command, cwd=workspace, check=True)


if __name__ == "__main__":
    main()
