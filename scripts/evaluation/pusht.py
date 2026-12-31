"""Recompute the six-checkpoint PushT table from verified episode archives."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "results/evaluations/pusht/table.json"
ARCHIVES = (
    ("WorldEvidence_LeWAM_PushT_InvisibleBar_100_Actual_Episodes.zip",
     "lewam_compare/invisible_bar", ("LeWAM",)),
    ("WorldEvidence_PushT_Publisher_InvisibleBar_200_Verified_Episodes.zip",
     "native_pusht_invisible_bar_full", ("lewm", "golewm")),
    ("WorldEvidence_PushT_GAWM_Publisher_InvisibleBar_100_Verified_Episodes.zip",
     "native_pusht_invisible_bar_gawm", ("gawm",)),
    ("WorldEvidence_PushT_INTACT_Publisher_InvisibleBar_100_Verified_Episodes.zip",
     "native_pusht_invisible_bar_intact", ("intact",)),
    ("WorldEvidence_PushT_LoL_WM_InvisibleBar_100_Verified_Episodes.zip",
     "native_pusht_invisible_bar_lol", ("lol",)),
)
LABELS = {
    "LeWAM": "LeWAM (direct flow actor)",
    "lewm": "LeWM (latent candidate planner)",
    "golewm": "GOLeWM (slot candidate planner)",
    "gawm": "GAWM (native candidate planner)",
    "intact": "INTACT-JEPA (direct H5/RH5 actor)",
    "lol": "LoL-WM (native hierarchy)",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(states, goal):
    require(states.shape == (101, 7) and goal.shape == (7,), "Unexpected state shape")
    require(np.isfinite(states).all() and np.isfinite(goal).all(), "Non-finite state")
    pos = np.linalg.norm(states[:, :4] - goal[:4], axis=1)
    angle = np.abs((states[:, 4] - goal[4] + np.pi) % (2 * np.pi) - np.pi)
    success = (pos < 20) & (angle < np.pi / 9)
    return [int(success[-1]), int(success.any()), int(success[-10:].all())]


def recompute(archives, reference, allow_partial=False):
    inventory = json.loads((ROOT / "data/archive_inventory.json").read_text())["archives"]
    selected = {}
    for name, _, models in ARCHIVES:
        original = next((row for row in inventory if name in row["names"]), None)
        require(original is not None, f"Archive inventory entry: {name}")
        versions = [original, *original.get("variants", [])]
        allowed = {version["sha256"] for version in versions}
        names = dict.fromkeys(n for version in versions for n in version["names"])
        for candidate_name in names:
            candidate = archives / candidate_name
            if candidate.is_file():
                require(digest(candidate) in allowed, f"Archive checksum: {candidate.name}")
                selected[name] = (candidate, original["sha256"])
                break
    missing = [name for name, _, _ in ARCHIVES if name not in selected]
    require(allow_partial or not missing, "Missing source archives: " + ", ".join(missing))
    proofs = {row["model"]: row for row in reference["verified_cohorts"]}
    rows, bycase = {}, {}
    episodes = matched_cases = 0
    for name, folder, models in ARCHIVES:
        if name not in selected:
            continue
        path, original_sha256 = selected[name]
        require(original_sha256 == proofs[models[0]]["archive_sha256"], f"Original archive identity: {name}")
        with zipfile.ZipFile(path) as source:
            require(source.testzip() is None, f"ZIP integrity: {name}")
            raw = source.read(folder + "/verification.json")
            require(hashlib.sha256(raw).hexdigest() == proofs[models[0]]["verification_sha256"],
                    f"Replay receipt checksum: {name}")
            proof = json.loads(raw)
            if models == ("LeWAM",):
                require(proof["verified_episodes"] == 100 and proof["exact_physics_replay_controls"] == 10000,
                        f"Replay coverage: {name}")
            else:
                require(proof["verified_episodes"] == 100 * len(models) and
                        proof["independent_native_replay_controls"] == 10000 * len(models),
                        f"Replay coverage: {name}")
            for model in models:
                direct = model == "LeWAM"
                fields = (("terminal_success", "ever_success", "sustained_final10") if direct else
                          ("physical_success_final", "physical_success_ever", "physical_success_sustained_final10"))
                details = {(x["case"], bool(x["blocked"]) if direct else x["condition"] == "invisible_bar"): x
                           for x in proof["details"] if direct or x["model"] == model}
                require(len(details) == 100, f"Episode coverage: {model}")
                totals = []
                for bar in (False, True):
                    condition = "invisible_bar" if bar else "nominal"
                    cell = []
                    for case in range(50):
                        stem = (f"{folder}/results/{case:02}_{int(bar)}" if direct else
                                f"{folder}/results/{model}/{condition}_{case:02}")
                        record = json.loads(source.read(stem + ".json"))
                        with np.load(io.BytesIO(source.read(stem + ".npz")), allow_pickle=False) as frames:
                            rgb = frames["frames"]
                            start_rgb, goal_rgb = rgb[0].copy(), rgb[-1].copy()
                        require(record["case"] == case and len(record["controls"]) == 100,
                                f"Case or control count: {stem}")
                        require((record["blocked"] == bar if direct else record["condition"] == condition),
                                f"Condition mismatch: {stem}")
                        states, goal = np.asarray(record["states"]), np.asarray(record["source_goal"])
                        values = metrics(states, goal)
                        saved = [int(bool(record[k])) for k in fields]
                        replay = [int(bool(details[case, bar][k])) for k in fields]
                        require(values == saved == replay, f"Success mismatch: {stem}")
                        if not direct:
                            require(details[case, bar]["exact_native_replay"], f"Replay mismatch: {stem}")
                        anchor = (states[0], goal, start_rgb, goal_rgb)
                        if direct:
                            bycase[case, bar] = anchor
                        elif (case, bar) in bycase:
                            require(all(np.array_equal(a, b) for a, b in zip(anchor, bycase[case, bar])),
                                    f"Start or goal mismatch: {stem}")
                            matched_cases += 1
                        cell.append(values)
                        episodes += 1
                    totals.extend(np.sum(cell, axis=0).tolist())
                label = LABELS[model]
                require(totals == reference["rows"][label], f"Table mismatch: {model}")
                rows[label] = totals
    complete = not missing and episodes == 600 and matched_cases == 500
    require(allow_partial or complete, "Incomplete checkpoint table")
    return {"complete": complete, "verified_episodes": episodes,
            "matched_start_goal_comparisons": matched_cases,
            "missing_archives": missing, "rows": rows,
            "metric_columns": reference["metric_columns"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        result = recompute(args.archives, json.loads(RECEIPT.read_text()), args.allow_partial)
    except (ValueError, KeyError, FileNotFoundError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
