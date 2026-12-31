"""Prepare OfficeQA: 74 train questions (50 + 24), 172 held-out test questions.

Check the pinned IDs without downloading data:
    python -m benchmarks.officeqa.prepare_data --check
Materialize an authorized local CSV or download the pinned official CSV:
    python -m benchmarks.officeqa.prepare_data --data /path/to/officeqa_full.csv
    python -m benchmarks.officeqa.prepare_data --download
The download requires huggingface_hub and authorized Hugging Face credentials.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path

SPLIT_PATH = Path(__file__).with_name("split.json")
DEFAULT_OUTDIR = Path(__file__).resolve().parents[2] / "data" / "officeqa"
MIRROR_REVISION = "43c23e600713e4c31574aa9f027e98f799322f06"
MIRROR_URL = (
    f"https://huggingface.co/datasets/NEAR-AI/officeqa/resolve/{MIRROR_REVISION}/"
    "data/full-00000-of-00001.parquet"
)
MIRROR_SHA256 = "0dec7b5b8bb99ad79b240f7070212a96ac79d48f469a4264f2426fbe7552f1cc"


def load_split(path: Path = SPLIT_PATH) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["counts"] != {"train": 74, "test": 172}:
        raise ValueError("OfficeQA requires train=74 and test=172")
    for name, count in manifest["counts"].items():
        ids = manifest[name]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"{name} must contain {count} unique question UIDs")
        if any(not isinstance(uid, str) or not uid.strip() for uid in ids):
            raise ValueError(f"{name} contains an invalid UID")
    if set(manifest["train"]) & set(manifest["test"]):
        raise ValueError("Train and test question UIDs overlap")
    return manifest


def split_questions(rows: list[dict], manifest: dict | None = None) -> tuple[list[dict], list[dict]]:
    manifest = load_split() if manifest is None else manifest
    by_uid = {}
    for row in rows:
        uid = row.get("uid", "").strip()
        if not uid or uid in by_uid:
            raise ValueError(f"Missing or duplicate question UID: {uid!r}")
        by_uid[uid] = row
    expected = set(manifest["train"]) | set(manifest["test"])
    if set(by_uid) != expected:
        raise ValueError(
            "CSV must match all 246 pinned OfficeQA Full UIDs; "
            f"missing={sorted(expected - set(by_uid))}, extra={sorted(set(by_uid) - expected)}"
        )
    return (
        [by_uid[uid] for uid in manifest["train"]],
        [by_uid[uid] for uid in manifest["test"]],
    )


def prepare_data(data: Path, outdir: Path, materialized_source: dict | None = None) -> dict:
    manifest = load_split()
    raw = data.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    train, test = split_questions(rows, manifest)
    manifest["source_sha256"] = hashlib.sha256(raw).hexdigest()
    if materialized_source is not None:
        manifest["materialized_source"] = materialized_source
    outdir.mkdir(parents=True, exist_ok=True)
    for name, value in (("train.json", train), ("test.json", test), ("split.json", manifest)):
        (outdir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"counts": manifest["counts"], "overlap": 0, "outdir": str(outdir)}


def download_public_mirror(outdir: Path) -> tuple[Path, dict]:
    import pyarrow.parquet as parquet

    with urllib.request.urlopen(MIRROR_URL, timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != MIRROR_SHA256:
        raise ValueError("Public mirror checksum mismatch")
    rows = parquet.read_table(io.BytesIO(raw)).to_pylist()
    # Validate against the pinned partition before writing anything.
    split_questions(rows)
    outdir.mkdir(parents=True, exist_ok=True)
    data = outdir / "officeqa_full_mirror.csv"
    with data.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return data, {
        "repo": "NEAR-AI/officeqa",
        "url": MIRROR_URL,
        "revision": MIRROR_REVISION,
        "parquet_sha256": MIRROR_SHA256,
        "license": "CC-BY-SA-4.0",
        "upstream": "https://github.com/databricks/officeqa",
        "notes": "Public third-party QA mirror; document corpus is not included. "
                 "source_files and source_file_sha256 columns contain JSON-encoded values.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--check", action="store_true", help="Validate pinned counts and disjointness only")
    source.add_argument("--data", type=Path, help="Authorized officeqa_full.csv")
    source.add_argument("--download", action="store_true", help="Download the pinned official CSV using HF credentials")
    source.add_argument("--public-mirror", action="store_true", help="Download NEAR AI's public QA mirror without an account (requires pyarrow)")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    manifest = load_split()
    if args.check:
        print(json.dumps({"counts": manifest["counts"], "overlap": 0, "total": 246}))
        return
    data = args.data
    materialized_source = None
    if args.public_mirror:
        try:
            data, materialized_source = download_public_mirror(args.outdir)
        except ImportError:
            parser.error("The public mirror requires pyarrow: pip install pyarrow")
    if args.download:
        try:
            from huggingface_hub import hf_hub_download

            source_config = manifest["source"]
            data = Path(hf_hub_download(
                repo_id=source_config["source_repo"],
                repo_type=source_config["source_repo_type"],
                filename=source_config["source_file"],
                revision=source_config["source_revision"],
            ))
        except ImportError:
            parser.error("Install huggingface_hub, or use --data with an authorized local CSV")
        except Exception as exc:
            parser.error(f"Cannot download official OfficeQA CSV ({type(exc).__name__}); grant access at "
                         "https://huggingface.co/datasets/databricks/officeqa and authenticate with HF_TOKEN, "
                         "or use --data with an authorized local CSV")
    print(json.dumps(prepare_data(data, args.outdir, materialized_source), indent=2))


if __name__ == "__main__":
    main()
