"""Render the six-benchmark Qwen3.5-4B comparison charts (delegates to plot_benchmarks)."""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "figures" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_benchmarks import main as build


if __name__ == "__main__":
    build()
