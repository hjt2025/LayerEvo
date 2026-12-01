"""Finish a training segment at a durable checkpoint without changing the LR horizon."""

import json
from pathlib import Path

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback


class EpochBoundary(CheckpointCallback):
    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        root = Path(self.config.trainer.default_local_dir).parent
        target = json.loads((root / 'config.json').read_text())['stop_after_step']
        if global_step >= target:
            if async_save:
                raise RuntimeError('Epoch evaluation requires a synchronous durable checkpoint')
            # Only stop the fit loop. Optimizer and scheduler retain the full-job horizon.
            trainer.total_training_steps = global_step
            (root / 'epoch_boundary.json').write_text(json.dumps({'completed_step': global_step}) + '\n')
