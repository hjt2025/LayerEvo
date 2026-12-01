"""Install the fixed 39/18/134 ALFWorld games without an account or a model.

    python -m benchmarks.alfworld.prepare_data
    python -m benchmarks.alfworld.prepare_data --check
Uses the official TextWorld/PDDL archive; no rendering assets are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

SPLIT_PATH = Path(__file__).with_name("split.json")
DEFAULT_DATA = Path(os.environ.get("ALFWORLD_DATA", Path(__file__).resolve().parents[2] / "data" / "alfworld"))
ARCHIVE_URL = "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip"
ARCHIVE_SHA256 = "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf"
TASK_TYPES = (
    "pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
)


def load_split(path: Path = SPLIT_PATH) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest["counts"] != {"train": 39, "val": 18, "test": 134}:
        raise ValueError("ALFWorld requires train=39, val=18 and test=134")
    paths = {}
    for split, count in manifest["counts"].items():
        rows = manifest[split]
        paths[split] = [row["gamefile"] for row in rows]
        if len(rows) != count or len(set(paths[split])) != count:
            raise ValueError(f"{split} requires {count} unique game paths")
        if len({row["id"] for row in rows}) != count:
            raise ValueError(f"Duplicate IDs in {split}")
        for row in rows:
            path = PurePosixPath(row["gamefile"])
            source_splits = ("train",) if split == "train" else ("valid_seen",) if split == "val" else ("valid_unseen",)
            if (path.is_absolute() or ".." in path.parts or len(path.parts) != 5
                    or path.parts[0] != "json_2.1.1" or path.parts[1] not in source_splits
                    or path.name != "game.tw-pddl" or row["task_type"] not in TASK_TYPES
                    or path.parts[2].split("-", 1)[0] != row["task_type"]):
                raise ValueError(f"Invalid {split} game path/type: {row['gamefile']}")
    if any(set(paths[a]) & set(paths[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("ALFWorld train/val/test overlap")
    return manifest


def check_data(data_dir: Path = DEFAULT_DATA) -> dict:
    root = Path(data_dir).resolve()
    manifest = load_split()
    receipt_path = root / "data_manifest.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    expected_hashes = receipt.get("game_sha256", {})
    missing, invalid, mismatched = [], [], []
    for split in ("train", "val", "test"):
        for row in manifest[split]:
            name = row["gamefile"]
            path = root / name
            if not path.is_file() or not path.resolve().is_relative_to(root):
                missing.append(name)
                continue
            raw = path.read_bytes()
            if name in expected_hashes and hashlib.sha256(raw).hexdigest() != expected_hashes[name]:
                mismatched.append(name)
            try:
                game = json.loads(raw)
                if not game.get("solvable") or not all(game.get(key) for key in ("pddl_domain", "pddl_problem", "grammar")):
                    invalid.append(name)
            except (ValueError, TypeError):
                invalid.append(name)
    return {"ready": not missing and not invalid and not mismatched,
            "counts": manifest["counts"], "overlap": 0, "data_dir": str(root),
            "verified_hashes": len(expected_hashes), "missing": missing, "invalid": invalid,
            "hash_mismatches": mismatched,
            "task_types": {split: dict(Counter(row["task_type"] for row in manifest[split]))
                           for split in ("train", "val", "test")}}


def install_archive(archive: Path, data_dir: Path = DEFAULT_DATA) -> dict:
    root = Path(data_dir).resolve()
    manifest = load_split()
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("Official ALFWorld archive checksum mismatch")
    hashes = {}
    with zipfile.ZipFile(archive) as bundle:
        payloads = {}
        for split in ("train", "val", "test"):
            for row in manifest[split]:
                name = row["gamefile"]
                raw = bundle.read(name)
                game = json.loads(raw)
                if not game.get("solvable") or not all(game.get(key) for key in ("pddl_domain", "pddl_problem", "grammar")):
                    raise ValueError(f"Invalid or unsolvable game in archive: {name}")
                payloads[name] = raw
                hashes[name] = hashlib.sha256(raw).hexdigest()
        for name, raw in payloads.items():
            path = root / name
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"Game path escapes data directory: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(path)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data_manifest.json").write_text(json.dumps({
        "source": ARCHIVE_URL, "archive_sha256": digest, "game_sha256": hashes,
        "split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        "counts": manifest["counts"],
    }, indent=2) + "\n")
    return check_data(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        result = check_data(args.data_dir)
    else:
        archive = args.archive or args.data_dir / "downloads" / "json_2.1.3_tw-pddl.zip"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            temp = archive.with_suffix(".part")
            with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, temp.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            temp.replace(archive)
        result = install_archive(archive, args.data_dir)
    print(json.dumps(result, indent=2))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
