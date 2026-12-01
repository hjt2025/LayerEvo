"""Small cross-host NCCL test before allocating the training model."""

from datetime import timedelta
import json
import os
from pathlib import Path
import socket


def main():
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    dist.init_process_group('nccl', timeout=timedelta(seconds=90))
    rank = dist.get_rank()
    value = torch.tensor([rank + 1.0], device='cuda')
    dist.all_reduce(value)
    expected = dist.get_world_size() * (dist.get_world_size() + 1) / 2
    assert value.item() == expected
    report = {'rank': rank, 'world_size': dist.get_world_size(), 'host': socket.gethostname(),
              'nccl_all_reduce': value.item(), 'status': 'passed'}
    output = Path(os.environ.get('PROBE_OUTPUT', 'runs/grpo_distributed_probe'))
    output.mkdir(parents=True, exist_ok=True)
    (output / f'rank{rank}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
