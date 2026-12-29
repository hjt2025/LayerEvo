"""Build and sync the anonymous English paper with latexmk (or tectonic fallback)."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

PAPER_DIR = Path(__file__).resolve().parents[1]


def build():
    with TemporaryDirectory(prefix="layerevo-acl-") as output_dir:
        if shutil.which("latexmk"):
            cmd = [
                "latexmk",
                "-norc",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={output_dir}",
                "main.tex",
            ]
        elif shutil.which("tectonic"):
            cmd = [
                "tectonic",
                "-X",
                "compile",
                "main.tex",
                "--outdir",
                output_dir,
            ]
        else:
            raise RuntimeError("Neither latexmk nor tectonic was found in PATH.")

        subprocess.run(cmd, cwd=PAPER_DIR, check=True)
        built_pdf = Path(output_dir) / "main.pdf"
        for directory in (PAPER_DIR, PAPER_DIR.parent):
            shutil.copyfile(built_pdf, directory / "LayerEvo_ACL.pdf")


if __name__ == "__main__":
    build()
