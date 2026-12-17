# Figure licences and the submission bundle

Notebook 29 (PR E, 17 Dec 2026) draws the manuscript figures. Only one figure shows dataset pixels:
**localization examples** (`fig_localization_examples.pdf`, six P2 images). The randomization grid
in the faithfulness figure shows model maps, not images. The evidence-record example is not drawn
yet (its input has no hash in tag `v1.0-results`).

## Datasets shown

| Dataset | Shown in | Licence (as stated by the source) | Checked | Attribution line for the caption |
|---|---|---|---|---|
| DiffSeg30k (`Chaos2629/Diffseg30k`, Hugging Face) | localization examples (P2 held-out editors) | Apache-2.0 (dataset card front matter, `license: apache-2.0`) | 17 Dec 2026, dataset card and arXiv:2511.19111 abstract | "Images: DiffSeg30k [ref] (Apache-2.0), held-out test split." |

**Open point for Dhanush (before PR E2):** the DiffSeg30k paper (arXiv:2511.19111, abstract) says
its images or image prompts are collected from COCO. COCO photos keep their own Flickr licences,
which vary per image. The dataset card does not map DiffSeg30k images to COCO image ids, so the
per-image licence of a real-base example cannot be read from the card. Options: keep the real-base
rows (the card's Apache-2.0 statement), or show AI-base examples only. Nothing is changed until
Dhanush decides.

## Submission bundle checklist

Image figures are never committed (`.gitignore`). Before building or submitting:

1. Run notebook 29 and check `runs/figures/figures_manifest.json` (tag, input hashes, chosen
   images, hardware of each shown mask).
2. Copy the data-figure PDFs into `paper/figs/` (committed in PR E2).
3. Copy `fig_localization_examples.pdf` from Drive `Paper 1/runs/figures/` into `paper/figs/`
   (not committed). `\figimage` stops the LaTeX build with "Missing image figure" when it is
   absent.
4. Put the attribution line above into the figure caption.
5. Rerun notebook 25 so every caption number traces to `runs/report/tables/figures.csv`.
6. Add the image-figure PDF to the journal upload by hand: it is not in the repository.
