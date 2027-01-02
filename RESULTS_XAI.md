# Person 3 — XAI Results (B1 + B3)

**Project:** Detecting Fake News with NLP: Building, Evaluating and Auditing a Misinformation Classifier.
**Notebook:** `notebooks/03_xai.ipynb` (executed, outputs saved). **Reproduce:** `python src/xai/run_all.py` (seed 42).
**Data/models:** LIAR binarized (`real` = true/mostly-true/half-true; `fake` = barely-true/false/pants-fire, test n=1283, valid n=1284) + article-level generalization set. All models are teammates' saved artifacts; nothing was retrained.

## B1 — LIME reliability (LIAR TF-IDF + Logistic Regression)

10 stratified test statements (5 correct, 5 misclassified; both classes), `LimeTextExplainer(num_features=6, num_samples=2000, random_state=42)`, positive weight = towards `real`. Exact reference = leave-one-word-out change in `P(real)` (same word-presence perturbation family). Stability = Top-5 Jaccard across 5 seeds.

| Setting | Top-5 stability (mean / median / min) | Sign agreement |
|---|---|---|
| `num_samples=2000` | 0.953 / 1.000 / 0.667 | 1.000 |
| `num_samples=500` | 0.831 / 1.000 / 0.429 | 1.000 |

Mean Top-5 Jaccard between LIME and exact word contributions: **0.652**.

- **Exact method agreement:** LIME recovers the dominant direction but not every exact rank; TF-IDF re-normalization and word n-gram interactions make the linear surrogate approximate rather than identical.
- **Sample count:** 500 samples preserves the *sign* of every top feature but degrades top-5 *ordering* (0.953 → 0.831); 2000 samples is the reliable setting.
- **Veracity vs shortcuts:** highlighted tokens are topical/numeric/stylistic (`percent`, `more than`, `million`, `obama`, `says`, `liberal`, `district`), not truth/falsity evidence.

Artifacts: `results/xai/lime/`, `results/xai/stability/`, `figures/xai/lime_stability.png`, `figures/xai/lime_vs_exact.png`.

## B3.1 — Global weights and feature categories

Top 20 `towards fake` + 20 `towards real` coefficients of `liar_lr_pipeline.joblib` (positive = `real`), categorized by `src/xai/b3_eli5.py`:

| Direction | Veracity/evidential | Stylistic/formatting | Source/artifact | Topical | Other |
|---|---|---|---|---|---|
| towards fake | 1 | 8 | 5 | 5 | 1 |
| towards real | 0 | 17 | 0 | 2 | 1 |

Only **1/40** top features is an evidential/sourcing marker (`says`). `real` is predicted mainly from numbers/comparatives (`than +2.63`, `since +2.31`, `percent +2.23`, `more +2.07`, `million +1.69`, `average +1.67`, `000 +1.41`, `more than +1.36`); `fake` from political entities/outlets (`obama -1.78`, `wisconsin -1.75`, `obamacare -1.67`, `rep -1.56`, `scott walker -1.13`). Char n-gram global weights (`global_liar_char_lr.csv`, `char_feature_category_summary.csv`) show the same sub-word pattern.

## B3.2 — Comparison of two linear models

`liar_lr_pipeline.joblib` vs `liar_svm_pipeline.joblib` on identical TF-IDF word features: Top-50 Jaccard **0.905**, **zero sign disagreements** among shared top features. Char LR vs char SVM: Top-100 Jaccard **0.932**. Stable cues across both estimators: `than`, `since`, `percent`, `more`, `countries`, `day`, `of`, `obama`. The shortcut is a property of LIAR + bag-of-words representation, not a single algorithm.

## B3.3 — Local explanations

12 `eli5.explain_prediction` HTML reports for the 10 B1 statements plus the 2 highest-confidence errors from `distilbert_test_predictions.csv` and `bilstm_test_predictions.csv` (A6 error analysis): `results/xai/eli5/local_explanations.csv`, `results/xai/eli5/local/local_*.html`.

## B3.4 — Black-box explanations and faithfulness

`eli5.lime.TextExplainer(random_state=42, n_samples=500)` on **DistilBERT** and **BiLSTM** for 6 B1 statements + 2 A6 errors (16 explanations, `results/xai/eli5/blackbox/`). Mean `mean_KL_divergence` **0.0101**, mean ELI5 `score` **0.918**.

**Retention rule:** `mean_KL_divergence < 0.01` and `score > 0.90` → **9 retained, 7 discarded** as unfaithful. DistilBERT lowercases input; the BiLSTM lowercases and strips punctuation, so capitalization/punctuation shortcuts cannot appear for either neural model by construction.

## B3.5 — Character-level shortcuts and masking

`TextExplainer(char_based=True, n_samples=500)` on LR (4 statements) and BiLSTM (2 statements), plus direct masking of the LIAR LR pipeline:

| Mask | Mean \|Δ P(fake)\| | Prediction flips |
|---|---|---|
| lowercase | 0.0000 | 0 |
| no punctuation | 0.0000 | 0 |
| no `!` or `?` | 0.0000 | 0 |
| no `Says` prefix | 0.0115 | 0 |
| numbers → `NUM` | 0.0143 | 0 |
| no numbers | 0.0142 | 0 |

Case/punctuation are invisible to the lowercased word TF-IDF model; numeric formatting is a small systematic cue. Char-based ELI5 exposes exact substrings for LR and confirms their absence for BiLSTM.

## B3.6 — Metadata importance and label leakage

Grouped permutation importance on `liar_valid.csv` (`f1_macro`, 5 repeats; correlated columns shuffled together), `results/xai/metadata/grouped_permutation.csv`:

| Model | Baseline valid macro-F1 | Text | Speaker | Subject | Credit history |
|---|---|---|---|---|---|
| Corrected priors | 0.643 | **−0.0689** | −0.0216 | −0.0161 | −0.0151 |
| Party (corrected) | — | −0.0060 | — | — | — |
| Published counts (**leakage**) | 0.720 (+0.077) | −0.0009 | ~0 | +0.0053 | **−0.2154** |

With corrected priors the classifier is primarily text-driven with a modest speaker signal. Published credit counts include the statement's own label (label leakage): they inflate validation F1 by +0.077 and dominate the model (shuffling them alone costs 0.215 F1), so they are reported only as a leakage demonstration.

## B3.7 — Cross-dataset feature transfer

Top-30 feature overlap between `liar_lr_pipeline.joblib` and `articles_lr_pipeline.joblib`: Jaccard **0.034**. Consistent with `results/cross_dataset.csv`: articles → LIAR macro-F1 **0.370** (AUC 0.533), LIAR → articles **0.588**, versus articles → articles **0.939**. High article performance rests on dataset-specific artifacts, not transferable veracity features.

## Overall conclusion

Across LIME, ELI5 global/local weights, linear-model comparison, black-box fidelity checks, shortcut masking, metadata permutation and cross-dataset transfer, the pipeline relies predominantly on **topical, numeric and stylistic shortcuts plus speaker metadata**, with almost no genuine veracity evidence. Any deployment claim must therefore be limited to in-domain auditing, exclude leaky published credit counts, and report faithfulness-filtered explanations.
