"""Choose a complete distributed checkpoint independently of stale node markers."""
import argparse
import json
from pathlib import Path
import re
import time


def select_checkpoint(root, world_size=2, pin_config=False):
    root = Path(root).resolve()
    checkpoints = root / 'checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    marker = checkpoints / 'latest_checkpointed_iteration.txt'
    previous = marker.read_text().strip() if marker.exists() else None
    floor = 0
    for receipt in root.parent.glob('epoch*/result.json'):
        result = json.loads(receipt.read_text())
        test = result.get('test') or result.get('val', {})
        if test.get('state') == 'complete' and not test.get('errors'):
            floor = max(floor, int(result.get('step', 0)))
    candidates, rejected = [], {}
    for folder in checkpoints.glob('global_step_*'):
        match = re.fullmatch(r'global_step_(\d+)', folder.name)
        if not match or not folder.is_dir():
            continue
        required = [folder / 'data.pt']
        required += [folder / 'actor' / f'{kind}_world_size_{world_size}_rank_{rank}.pt'
                     for rank in range(world_size) for kind in ('model', 'optim', 'extra_state')]
        missing = [str(p.relative_to(folder)) for p in required if not p.is_file() or p.stat().st_size == 0]
        if missing:
            rejected[folder.name] = missing
        else:
            candidates.append((int(match[1]), folder))
    step, selected = max(candidates, default=(0, None))
    if step < floor or (selected is None and (rejected or previous not in {None, '', '0'})):
        raise RuntimeError(f'No complete checkpoint at or after evaluated step {floor}; '
                           f'available={step}, incomplete={rejected}')
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(str(step) + '\n')
    temporary.replace(marker)
    receipt = {'selected_step': step, 'checkpoint': str(selected) if selected else None,
               'previous_marker': previous, 'minimum_evaluated_step': floor,
               'world_size': world_size, 'incomplete_checkpoints': rejected, 'time': time.time()}
    if pin_config:
        import yaml
        path = root / 'train.yaml'
        config = yaml.safe_load(path.read_text())
        config['trainer']['resume_mode'] = 'resume_path' if selected else 'auto'
        config['trainer']['resume_from_path'] = str(selected) if selected else None
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        (root / 'resume_selection.json').write_text(json.dumps(receipt, indent=2) + '\n')
    else:
        (root / 'checkpoint_sync.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pin-config', action='store_true')
    args = parser.parse_args()
    print(json.dumps(select_checkpoint(args.root, pin_config=args.pin_config)), flush=True)


if __name__ == '__main__':
    main()
