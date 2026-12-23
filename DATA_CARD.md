# Data card

## Purpose
Annotations for studying non-diagnostic Trauma-Informed Response (TIR) categories in Indonesian reflective text. The categories are labels for response patterns in text, aligned with the symptom-cluster structure of the DSM-5 as described in the manuscript, and are not diagnoses.

## Source texts
Public Quora posts collected by keyword scraping (trauma, flashback, avoidance, emotional numbness, emotional distress). The eligibility filters (Indonesian, personal-experience narrative, non-diagnostic content) were applied during scraping and were done manually, which left 19,503 texts. Personal names were removed manually when texts were copied into a spreadsheet for annotation. No usernames or profile metadata were collected. Texts are not distributed in this repository. Of the 1,981 gold texts, 661 can be traced to the scraped collection (630 by original ID, 31 by exact text); the remaining 1,320 come from an earlier annotation set of the same source whose selection procedure was not documented.

## Annotation
- One clinical psychologist assigned a 0-1 score for each of the four categories. A keyword-based reference score (from a keyword list separate from the lexicon of the eight SVR features) was shown alongside each text in both annotation sessions. In the second session the psychologist did not view the first-session labels.
- The category definitions and indicators (Table II of the earlier manuscript) were drawn up by the first author from the DSM-5 symptom clusters and cognitive models of PTSD, then used as a written guideline, which the psychologist reviewed and approved before annotation.
- Single annotator: no inter-annotator agreement exists. Retest reliability of the annotator (200 texts, two sessions) is reported in the manuscript (ICC(2,1) per category 0.30, 0.09, 0.39, and 0.41 in the earlier analysis).

## Sets
| Set | n | Notes |
|---|---|---|
| Gold | 1,981 | Primary annotations (first-session scores). Earlier release: 1,575 train, 135 validation, 271 test indices (1,573 train texts remain after leakage removal). Current manuscript: five folds (`results/fold_assignment.csv`), stratified by dominant category and grouped by identical normalized text. |
| Test (earlier release) | 271 | Session 1 = frozen gold scores (`data/labels/gold_1981_data_ahli.csv`, split `test`). Session 2 = `data/annotations/06_anotasi_test_271.csv`. In the five-fold evaluation these texts are distributed across the folds. |
| Consensus | 130 | Test texts whose dominant (highest-scoring) category is the same in both sessions. |
| Adjudicated ("valid") | 271 | Consensus texts (130, score = mean of the two sessions) plus the 141 texts whose dominant category differed between sessions, adjudicated by the psychologist (final scores in file 09). Not used in the five-fold evaluation. |
| Validation (earlier release) | 135 | Earlier release: used for tuning thresholds, blend weight, and hyperparameters. Five-fold evaluation: an inner validation set of 127 texts per fold is used instead. |
| Retest | 200 | Gold texts re-annotated in a separate session (files 03 and 05). The selection procedure for these texts was not recorded. |
| Batches 3-5 | 577 / 564 / 600 | Additional training annotations after duplicate removal (batch 3 in `data/labels/`; batches 4-5 per-category score files in `data/annotations/`). Selected to enrich under-represented categories. Used for training only. |
| Natural | 2,000 (1,999 used in the earlier release) | Pseudo-labels from an early-stage model trained on the full gold set, used only as extra training data. This may overlap with the test folds of the five-fold evaluation; the manuscript reports an analysis without these texts. |

## Known limitations
- One annotator. Intra-rater agreement is low (Cohen's kappa 0.03-0.40; ICC for absolute agreement 0.09-0.45). The second session scored lower on average in every category, most strongly for Avoidance, and its dominant category shifted toward negative cognition and mood.
- The keyword score was shown in both sessions, which may inflate agreement or anchor the ratings.
- The earlier test and validation sets were inherited from an earlier project version (fixed indices). The 271 test texts were evaluated repeatedly across ten pipeline versions, so they were not strictly untouched.
- The pseudo-labels of the natural texts come from an early-stage model trained on the full gold set.
- Scores are not calibrated; binarization at 0.5 is unstable, especially for Avoidance.
- The category adaptation has not been validated against an established clinical instrument.
- Texts come from one platform and are not clinical interviews.

## Intended and out-of-scope use
Intended: research on non-diagnostic text analysis and evaluation methodology. Out of scope: diagnosis, clinical decision-making, or detection of suicide risk in individuals.
