"""Relocate a portable index, preserving the frozen source and emitting its runtime hash."""
import argparse
import hashlib
import json
from pathlib import Path


def materialize(source, output):
    index = json.loads(source.read_text())
    lookup = (source.parent / index['initial_lookup']).resolve()
    if not lookup.is_file():
        raise ValueError('Missing initial lookup')
    index['initial_lookup'] = str(lookup)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n')
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(materialize(args.index, args.output))
