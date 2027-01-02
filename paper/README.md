# LayerEvo ACL manuscript

Run the commands below from the repository root. Edit the English manuscript in
[`paper/main.tex`](main.tex) and the references in [`paper/references.bib`](references.bib).
The English paper uses the local ACL style and BibTeX style in this directory.
The Chinese manuscript has a separate entry point, `paper/main_zh.tex`.

## Compile after editing text

Use Python 3 and either Tectonic or a TeX installation with latexmk, pdfLaTeX,
BibTeX and the packages imported by `main.tex`. The five figure PDFs are in Git,
so a text edit needs no plotting packages or training environment.

```sh
python3 paper/scripts/build_acl_pdf.py
```

The script prefers latexmk if available and otherwise runs Tectonic. It builds in
a temporary directory and copies the result to both `paper/LayerEvo_ACL.pdf` and
`LayerEvo_ACL.pdf`. Tectonic may download TeX resources on the first build.
The current review draft was checked with Tectonic 0.17.0. For a build that
keeps logs and intermediate files, run the following in a subshell.

```sh
(cd paper && mkdir -p build && tectonic -X compile main.tex --outdir build --keep-logs --keep-intermediates)
```

That diagnostic command writes `paper/build/main.pdf` and `main.log` in the same
directory. Run the Python build script to refresh both tracked copies.

## Regenerate figures after changing results

Only this step needs the optional plotting dependencies. Use an isolated Python
environment. Python 3.12 was used for the current plots.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r paper/requirements-figures.txt
```

| Figure | Source | PDF stem in `paper/figures/out/` |
| --- | --- | --- |
| 1 | `figures/scripts/fig2_architecture.py` and `figures/icons/` | `fig2_architecture` |
| 2 | Validation trajectories in `build_fig2_val_curves()` | `fig2_val_reward_curves` |
| 3 | Table 3, `tab:main`, all three model sizes | `fig3_model_sizes` |
| 4 | Table 5, `tab:l2-ablation`, 4B context selection | `fig3_l2_gating_ablation` |
| 5 | Table 6, `tab:internalization`, 4B context removal | `fig4_internalization` |

For Figures 2–5, edit the relevant data first and then run the following.

```sh
python3 paper/figures/scripts/build_v7_figures.py
python3 paper/scripts/build_acl_pdf.py
```

The parser reads each results row from one line in `main.tex` and uses bold
scores in Table 5 to identify the validation choices. If column order or row
format changes, update the parser too. Check Table 6 against the Pure RL row
of Table 4. Its final column subtracts Pure RL from LayerEvo without context.
The script plots the supplied values. Recompute macro averages, gains,
retention and any claims in the abstract and results when scores change.

For Figure 1, run `python3 paper/figures/scripts/fig2_architecture.py` before
compiling. The architecture script uses the icons and drawing helpers in Git.

## Check before sharing

```sh
cmp LayerEvo_ACL.pdf paper/LayerEvo_ACL.pdf
git diff --check
git status --short
```

Inspect changed pages for clipping and check the log for unresolved references.
In the current draft the conclusion ends on page 8, Limitations starts on page 9,
and Figures 3–5 appear on page 15. Include both PDFs and any changed figure
sources and assets in the commit. Keep temporary TeX files and local review
notes out of the manuscript bundle.
