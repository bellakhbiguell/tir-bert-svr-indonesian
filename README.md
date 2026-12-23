# Scoring trauma-related language in Indonesian reflective texts: annotations, five-fold results, and code

Annotations (without source texts), fold assignments, out-of-fold model scores, result tables, and analysis code accompanying the manuscript "Scoring Trauma-Related Language in Indonesian Reflective Texts Against Annotator Retest Reliability" (B. A. S. Kumala and Z. Zainuddin, Universitas Hasanuddin).

> **Research use only. Not a diagnostic or clinical tool, and not a suicide-risk detector.** The four categories (Intrusive, Avoidance, Arousal, Negative Cognition & Mood) are non-diagnostic labels for response patterns in text. Scores describe texts, not their writers, and must not be used to assess the condition or risk of an individual.

## Contents

| Path | Content |
|---|---|
| `results/` | **Five-fold evaluation (current manuscript).** `fold_assignment.csv` (text ID and fold), `oof_predictions.csv` (gold scores and out-of-fold scores per `ID_teks` for the transformer and the hybrid; seeds 42, 43, 44; the model trained without pseudo-labeled texts is marked `noPL`), metric tables, paired tests, retest ICC, seed study, analysis without pseudo-labels, and sensitivity analysis on the 1,575 texts not used in earlier development (`cv5_*.csv`, `results_cv5*.json`). No text. |
| `code/` | **Five-fold evaluation notebooks and helper module (current manuscript):** 27 (main five-fold evaluation), 27b (tuned baselines and retest diagnostics), 27c (seeds), 27d (without pseudo-labeled texts), 27e (sensitivity analysis), and `tesis_utils.py`. Outputs were cleared. |
| `data/annotations/` | Psychologist scores (0-1) per text for the four categories, **without the text**: batches 3-5 (files 01, 02, 07, 08, 10, 11), the 200-text re-annotation (03), the 200-text retest (05), the second-session scores for the 271 earlier test texts (06), and the 141-text adjudication (09). |
| `data/labels/` | Scores by `ID_teks` for the 1,981 gold texts, the 2,000 natural (pseudo-labeled) texts, the 577 batch-3 texts, and the 271 adjudicated and 130 consensus test labels. |
| `data/splits/` | The earlier fixed train / validation / test assignment of the gold texts, the order of the 271 test texts, and the 130 consensus IDs. |
| `data/predictions/` | Test-set (271 x 4) predictions of the BERT-only (seed 42) and hybrid models from the earlier release. |
| `notebooks/` | **Earlier release:** analysis notebooks 20-26 (classical baselines, AUC and dominant-label tests, prevalence-aware evaluation, emoji / R2 / near-duplicate checks, retest ICC, ICC and consensus checks on the 271 test texts, data export) and figure notebooks 27-28. They belong to an earlier manuscript version and are kept for transparency. |

The folders `data/` and `notebooks/` come from the earlier release, which used the fixed 1,575 / 135 / 271 split. The current manuscript uses five-fold cross-validation (`results/`, `code/`).

## Not included

- **The original texts.** They were collected from Quora and are not redistributed. Rows are keyed by `ID_teks` only. The texts are withheld because of the terms of the source platform and the sensitive nature of the content. Researchers who need access for non-commercial research may contact the corresponding author (see the paper). Requests are considered case by case, subject to the source platform's terms and to responsible, ethical use.
- The psychologist's keyword lexicon, fine-tuned model weights (large files; available on request), and free-text annotator notes.

## Columns

- `ID_teks`: text identifier.
- `Intrusive`, `Avoidance`, `Arousal`, `NegCogMood`: continuous score (0-1) assigned by one clinical psychologist. Binary labels in the earlier release use score >= 0.5.
- `Anotasi1_*`, `Anotasi2_*`, `Final_*` (file 09): first session, second session, and adjudicated final score.
- `orig_*`, `retest_*` (file 05): original and re-annotated scores for 200 gold texts.
- `skor_kata_kunci*`: keyword-based reference score shown to the annotator alongside each text.
- `text_word_count`, `flag_short_text`: simple text-length descriptors.

See `DATA_CARD.md` for the annotation procedure, set definitions, and limitations.

## Reproducing the analyses

The notebooks were written for Google Colab with a Google Drive layout (`JURNAL-DATASET`, `JURNAL-OUTPUTS-V2`) and need the original texts, which are not included, so training cannot be repeated without requesting the data. Score-only analyses (ICC, session differences, and the metric tables and paired tests of the five-fold evaluation) can be recomputed from the files in `results/` and `data/`.

## License

Code: MIT (see LICENSE). Annotations, splits, and result tables: CC BY 4.0.

## Citation

[Citation and archived release (DOI) will be added after publication.]
