"""Compatibility entrypoint; training is implemented by the common TRL backend."""

from pathlib import Path

from benchmarks.spreadsheetbench.grpo.adapter import load_rows
from recipe.trl.train import main as train_main, make_config


def main():
    train_main(default_config=Path(__file__).with_name('config.json'),
               default_workdir=Path(__file__).resolve().parents[3])


if __name__ == '__main__':
    main()
