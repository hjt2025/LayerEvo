"""Install the public official GitHub corpus snapshot without a Hugging Face account.

    python -m benchmarks.officeqa.prepare_corpus
    python -m benchmarks.officeqa.prepare_corpus --check
    python -m benchmarks.officeqa.prepare_corpus --archive /path/to/archive.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

from benchmarks.officeqa.prepare_data import DEFAULT_OUTDIR
from benchmarks.officeqa.task import load_officeqa_questions

CORPUS_URL = (
    "https://raw.githubusercontent.com/databricks/officeqa/6aa8c32/"
    "treasury_bulletins_parsed/transformed/treasury_bulletins_transformed.zip"
)
CORPUS_SHA256 = "f0afd9886f56e2c168b3c10d2d5147bcbef823762666c2fc2db2ebec82e601bb"
DEFAULT_DOCS = Path(os.environ.get("OFFICEQA_DOCS_DIR", DEFAULT_OUTDIR / "documents"))


def required_hashes(data_dir: Path) -> tuple[set[str], dict[str, str]]:
    files, hashes = set(), {}
    for split in ("train", "test"):
        for question in load_officeqa_questions(split, data_dir):
            files.update(question.files)
            for name, digest in question.file_hashes.items():
                if name in hashes and hashes[name] != digest:
                    raise ValueError(f"Conflicting document hash for {name}")
                hashes[name] = digest
    return files, hashes


def check_corpus(docs_dir: Path = DEFAULT_DOCS, data_dir: Path = DEFAULT_OUTDIR) -> dict:
    docs_dir = Path(docs_dir).resolve()
    files, hashes = required_hashes(data_dir)
    missing, mismatched = [], []
    for name in sorted(files):
        path = docs_dir / name
        if not path.is_file() or not path.stat().st_size or not path.resolve().is_relative_to(docs_dir):
            missing.append(name)
        elif name in hashes and hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            mismatched.append(name)
    inventory = sorted(docs_dir.glob("treasury_bulletin_*.txt"))
    return {
        "ready": not missing and not mismatched,
        "docs_dir": str(docs_dir),
        "document_count": len(inventory),
        "required_documents": len(files),
        "hashes_available": len(hashes),
        "missing": missing,
        "hash_mismatches": mismatched,
    }


def install_corpus(archive: Path, docs_dir: Path = DEFAULT_DOCS, data_dir: Path = DEFAULT_OUTDIR) -> dict:
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CORPUS_SHA256:
        raise ValueError("Corpus archive checksum mismatch; refusing to install")
    docs_dir = Path(docs_dir).resolve()
    docs_dir.mkdir(parents=True, exist_ok=True)
    files, hashes = required_hashes(data_dir)
    with zipfile.ZipFile(archive) as bundle:
        entries = {entry.filename: entry for entry in bundle.infolist() if entry.filename.endswith(".txt")}
        if not files.issubset(entries):
            raise ValueError(f"Corpus archive is missing required files: {sorted(files - entries.keys())}")
        # Check reference hashes before modifying the installed corpus.
        for name, expected in hashes.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
                raise ValueError(f"Corpus differs from the QA mirror's reference hash: {name}")
        for name, entry in entries.items():
            if Path(name).name != name or not name.startswith("treasury_bulletin_"):
                raise ValueError(f"Unexpected archive entry: {name}")
            path = docs_dir / name
            if path.is_symlink():
                raise ValueError(f"Refusing to overwrite symlink: {path}")
            temp = path.with_suffix(".part")
            temp.write_bytes(bundle.read(entry))
            temp.replace(path)
    result = check_corpus(docs_dir, data_dir)
    manifest = {**result, "source": CORPUS_URL, "archive_sha256": digest}
    (docs_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        result = check_corpus(args.docs_dir, args.data_dir)
    else:
        archive = args.archive or args.data_dir / "downloads" / "treasury_bulletins_transformed.zip"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            temp = archive.with_suffix(".part")
            with urllib.request.urlopen(CORPUS_URL, timeout=60) as response, temp.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            temp.replace(archive)
        result = install_corpus(archive, args.docs_dir, args.data_dir)
    print(json.dumps(result, indent=2))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
