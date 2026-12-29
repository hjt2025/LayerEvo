"""Build and sync the Chinese companion paper with latexmk/XeLaTeX (or tectonic fallback)."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

PAPER_DIR = Path(__file__).resolve().parents[1]


def build():
    with TemporaryDirectory(prefix="layerevo-acl-zh-") as output_dir:
        if shutil.which("latexmk") and shutil.which("xelatex"):
            cmd = [
                "latexmk",
                "-norc",
                "-xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={output_dir}",
                "main_zh.tex",
            ]
        elif shutil.which("tectonic"):
            cmd = [
                "tectonic",
                "-X",
                "compile",
                "main_zh.tex",
                "--outdir",
                output_dir,
            ]
        else:
            raise RuntimeError("Neither latexmk+xelatex nor tectonic was found in PATH.")

        subprocess.run(cmd, cwd=PAPER_DIR, check=True)
        built_pdf = Path(output_dir) / "main_zh.pdf"
        for directory in (PAPER_DIR, PAPER_DIR.parent):
            shutil.copyfile(built_pdf, directory / "LayerEvo_ACL_zh.pdf")


if __name__ == "__main__":
    build()
