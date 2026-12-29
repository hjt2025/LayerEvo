import argparse
import asyncio
import fcntl
import logging
from pathlib import Path

from recipe.alfworld.l1_versions import canonical
from recipe.alfworld.protocol import L1_EPOCHS


async def run(root, version, predecessor, first_train_source=None):
    version = canonical(version)
    if version == 'v1.2':
        from recipe.alfworld.online_l1 import run as run_online
        return await run_online(root, version, wait_for=predecessor, epochs=L1_EPOCHS)
    raise ValueError(f'Unsupported L1 variant: {version}')


def main():
    logging.getLogger().setLevel(logging.WARNING)
    import litellm
    litellm.set_verbose = False
    litellm.suppress_debug_info = True
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['v1.2', 'v4'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-for', type=Path, required=True)
    parser.add_argument('--initial-train-source', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    first = args.initial_train_source.resolve() if args.initial_train_source else None
    asyncio.run(run(root, args.version, args.wait_for.resolve(), first))


if __name__ == '__main__':
    main()
