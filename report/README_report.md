# IEEE report

`main.tex` (IEEEtran conference class) + `refs.bib`, figures in `figures/`, UI screenshots in `screenshots/`.

## Compile
- **Overleaf:** New Project → Upload Project → `report_overleaf.zip`. The compiler is pdfLaTeX, and IEEEtran is built in.
- **Locally:** `tectonic main.tex` or `latexmk -pdf main.tex` from inside `report/`.
- **Appendix:** shown by default (`\appendixtrue` near the top of `main.tex`). Switch to `\appendixfalse` if the instructor counts the appendix towards the 6-page limit.

## Fill in before submitting
- `\instructor`, `\ownerA`, `\ownerB`, `\ownerC` at the top of `main.tex`: the instructor's name and the phase owners (Member Contributions section).
- Screenshots that you take yourself go in `screenshots/` with these exact names; until then a labelled placeholder box is printed:
  - `colab_training.png`: QLoRA training output on Colab
  - `colab_gpu.png`: `nvidia-smi` showing the Tesla T4
  - `colab_benchmark_log.png`: the LoRA benchmark log
  - `live_demo.png`: the live Gradio app on Colab

## Regenerate the material
```bash
python report/make_report_figures.py   # figures/*.pdf (vector, sized for a 3.5-inch column)
python report/make_screenshots.py      # screenshots/ui_*.png, rendered from saved predictions with the app's own HTML functions
python report/derive_numbers.py        # derived_numbers.json (flips, McNemar, Wilcoxon, claim-check flag rates)
python report/check_numbers.py         # every number in main.tex checked against the result files -> number_check.md
```
The compact diagram `figures/architecture_report.png` is rendered from `figures/architecture_report.mmd` with mermaid-cli (see `docs/make_figures.py` for the command).

## Honesty notes in the paper
- The UI screenshots are rendered from saved benchmark predictions with the demo app's UI components, not captured from a live session. The captions say so.
- The judge gain (4.17 → 4.60, Wilcoxon p = 0.085) and the benchmark outcome gain (McNemar p = 0.453) are reported as not significant.
- Labels were drafted by an LLM and then reviewed by a single group member, so there is no inter-annotator agreement. The Limitations section says so.
