"""Build and sync the Chinese companion paper with latexmk and XeLaTeX."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

PAPER_DIR = Path(__file__).resolve().parents[1]


def build():
    with TemporaryDirectory(prefix="layerevo-acl-zh-") as output_dir:
        subprocess.run(
            [
                "latexmk",
                "-norc",
                "-xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={output_dir}",
                "main_zh.tex",
            ],
            cwd=PAPER_DIR,
            check=True,
        )
        built_pdf = Path(output_dir) / "main_zh.pdf"
        for directory in (PAPER_DIR, PAPER_DIR.parent):
            shutil.copyfile(built_pdf, directory / "LayerEvo_ACL_zh.pdf")


if __name__ == "__main__":
    build()
