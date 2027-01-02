# Detecting Fake News with NLP: Building, Evaluating and Auditing a Classifier

Joint project for the **NLP** and **Explainable AI** courses, PGE4 INI.

**Team:** Person 1 — data, classical baselines (A1–A3) · Person 2 — neural models (A4–A5) · Person 3 — explainability audit (B1, B3). Replace with member names before submission.

The goal is twofold: (1) build and compare misinformation classifiers on short political statements and full news articles, and (2) **audit** what those models actually rely on using LIME and ELI5, distinguishing genuine veracity signals from topic, style, speaker and dataset shortcuts.

---

## Datasets and labels

| Dataset | Granularity | Size (train / valid / test) | Text field |
|---|---|---|---|
| **LIAR** (Wang, 2017) | Short political statements + metadata | 10,229 / 1,284 / 1,283 | `statement` |
| **`fake_or_real_news`** (George McIntire) | Full news articles | 4,710 / 589 / 589 | `title + text` |

- Official 6-way LIAR labels are binarized everywhere: `real` = `true`, `mostly-true`, `half-true`; `fake` = `barely-true`, `false`, `pants-fire`. The 6-way label is retained as `label6`.
- LIAR metadata includes `speaker`, `job`, `state`, `party`, `subject`, `context` and credit-history counts/priors.
- **Leakage warning:** the published credit counts (`*_n`) include the statement being classified and must not be used for valid evaluation. Only the leave-one-out corrected priors (`*_prior`) are used in the valid metadata model. Both pipelines are kept so the leakage can be demonstrated (see `RESULTS_XAI.md`, §B3.6).
- Fixed seed everywhere: **42**.

---

## Repository structure

| Path | Content | Part |
|---|---|---|
| `notebooks/01_data_and_classical_baselines.ipynb` | Download raw data, EDA, preprocessing ablation, TF-IDF/LR/SVM/NB, metadata ablation, cross-dataset test | A1–A3 |
| `notebooks/02a_bilstm_glove.ipynb` | BiLSTM + GloVe on LIAR and articles | A4 |
| `notebooks/02b_distilbert.ipynb` | DistilBERT fine-tuning (GPU), model comparison, bootstrap interval | A5 |
| `notebooks/03_xai.ipynb` | **Executed** LIME reliability (B1) + ELI5 audit (B3), all outputs saved | B1, B3 |
| `src/common.py` | Shared labels, evaluation metrics, near-duplicate similarity | all |
| `src/person2_models.py` | Loaders returning `predict_proba(texts)` for BiLSTM and DistilBERT (ready for LIME/ELI5) | B |
| `src/xai/` | Reproducible XAI modules: `utils.py`, `b1_lime.py`, `b3_eli5.py`, `visualizations.py`, `run_all.py`, `build_notebook.py` | B1, B3 |
| `data/processed/` | Clean `liar_{train,valid,test}.csv` and `articles_{train,valid,test}.csv` — **not tracked in Git**; recreated by notebook 01 | all |
| `models/` | Classical pipelines, BiLSTM checkpoints, DistilBERT checkpoint — `distilbert_liar/` (268 MB) is **not tracked in Git** | all |
| `results/`, `figures/` | Teammates' metrics, predictions and plots | A1–A5 |
| `results/xai/`, `figures/xai/` | **Person 3 outputs:** LIME/ELI5 tables, faithfulness & stability tables, 41 HTML explanations, 6 figures | B1, B3 |
| `RESULTS_XAI.md` | Person 3 written analysis and conclusions | B1, B3 |
| `START_HERE_PERSON_3.md` | Teammates' handoff notes for the XAI part | B |
| `requirements.txt`, `.gitignore` | Dependencies and Git exclusions | all |

> A6 robustness tests (typos, negation, paraphrases) and the full 30-error analysis were listed as *not assigned yet* by the teammates. The two highest-confidence neural errors from `results/distilbert_test_predictions.csv` and `results/bilstm_test_predictions.csv` are included in the XAI local explanations.

---

## Installation and quickstart

Python 3.13 (CPU works for XAI; GPU recommended for notebook 02b).

```bash
pip install -r requirements.txt
```

Run in order from the repository root:

```bash
jupyter notebook notebooks/01_data_and_classical_baselines.ipynb   # creates data/ (~7 min on 2 cores)
jupyter notebook notebooks/02a_bilstm_glove.ipynb                   # BiLSTM
jupyter notebook notebooks/02b_distilbert.ipynb                     # DistilBERT (GPU)
jupyter notebook notebooks/03_xai.ipynb                             # XAI audit, outputs already saved
```

`notebooks/03_xai.ipynb` and `python src/xai/run_all.py` use only the saved artifacts in `data/processed/` and `models/` — no training required. Both produce identical deterministic results (seed 42); running `run_all.py` regenerates every CSV, JSON, HTML and PNG in `results/xai/` and `figures/xai/` in about 2 minutes on CPU.

Minimal LIME / ELI5 example:

```python
import sys, joblib, pandas as pd
sys.path.insert(0, "src")
from lime.lime_text import LimeTextExplainer

test = pd.read_csv("data/processed/liar_test.csv", keep_default_na=False)
lr = joblib.load("models/liar_lr_pipeline.joblib")
exp = LimeTextExplainer(class_names=list(lr.classes_), random_state=42).explain_instance(
    test.statement[0], lr.predict_proba, num_features=6, num_samples=2000
)
print(exp.as_list())   # positive weight = towards "real"
```

The linear SVM has no `predict_proba`, so LIME uses Logistic Regression; ELI5 works with both.

---

## Main results (test set)

### Classical models (macro-F1 / ROC-AUC)

| Model | Macro-F1 | ROC-AUC |
|---|---|---|
| LIAR, majority class | 0.362 | 0.500 |
| LIAR, TF-IDF, text only (Logistic Regression) | 0.616 | 0.671 |
| LIAR, text + corrected metadata | 0.656 | 0.711 |
| LIAR, text + published credit counts (**label leakage**, invalid) | 0.719 | 0.772 |
| Articles, TF-IDF | 0.939 | 0.984 |
| Trained on articles, tested on LIAR | 0.370 | 0.533 |
| Trained on LIAR, tested on articles | 0.588 | 0.645 |

### Model comparison (test set, macro-F1)

| Trained on → tested on | TF-IDF + LR | BiLSTM + GloVe | DistilBERT |
|---|---|---|---|
| LIAR → LIAR (neural: mean of 3 seeds) | 0.616 | 0.603 | 0.633 |
| Articles → Articles | 0.939 | 0.939 | 0.973 |
| Articles → LIAR | 0.370 | 0.520 | 0.538 |
| LIAR → Articles | 0.588 | 0.630 | 0.586 |

On LIAR, the gain of the saved DistilBERT over Logistic Regression is **not statistically reliable** (+0.016, 95% bootstrap interval −0.012 to +0.044; `results/comparison_liar.csv`). Training times come from different CPU/GPU machines and are not comparable.

---

## Explainability audit (Person 3 — B1 + B3)

Full write-up: **`RESULTS_XAI.md`**; executed notebook: **`notebooks/03_xai.ipynb`**.

- **B1 — LIME reliability:** 10 LIAR statements (5 correct, 5 misclassified), `num_features=6`, 5 seeds, `num_samples=2000` vs `500`. Top-5 stability **0.953** at 2000 vs **0.831** at 500 (sign agreement 1.000 in both); mean Top-5 Jaccard against exact leave-one-word-out contributions **0.652**. Frequent tokens are topical/numeric/stylistic (`percent`, `more than`, `million`, `obama`, `says`), not veracity evidence.
- **B3.1 Global weights:** of the top 40 TF-IDF+LR features, only **1/40** is an evidential marker (`says`); 25/40 are stylistic/formatting and 10/40 topical or source cues. `real` is driven by numbers/comparatives (`than`, `since`, `percent`, `more`, `million`, `000`); `fake` by political entities (`obama`, `obamacare`, `scott walker`). Char n-grams show the same pattern.
- **B3.2 Linear-model comparison:** LR vs LinearSVC on identical TF-IDF features share **90.5%** of their top-50 features with **no sign disagreements**; char LR vs char SVM share **93.2%** of top-100. The shortcut is representation-driven, not estimator-specific.
- **B3.3 Local explanations:** 12 ELI5 HTML reports (10 B1 statements + 2 high-confidence neural errors from the A6 prediction CSVs) in `results/xai/eli5/local/`.
- **B3.4 Black-box fidelity:** ELI5 `TextExplainer` on **DistilBERT and BiLSTM** (16 explanations). Mean KL divergence **0.0101**, mean score **0.918**; using the strict rule `KL < 0.01` and `score > 0.90`, **9 explanations were retained and 7 discarded** as unfaithful. DistilBERT lowercases input and the BiLSTM lowercases and strips punctuation, so case/punctuation shortcuts cannot appear for them.
- **B3.5 Character shortcuts:** `TextExplainer(char_based=True)` plus masking ablation. Lowercasing and removing punctuation or `!`/`?` change LR predictions by **0.000**; number masking changes `P(fake)` by ~**0.014** on average with no flips on the 10 audited statements.
- **B3.6 Metadata importance and leakage:** grouped permutation importance on validation (`f1_macro`, correlated columns shuffled together). Corrected pipeline (valid F1 **0.643**): text −0.069, speaker −0.022, subject −0.016, credit priors −0.015, party −0.006. Published counts inflate F1 to **0.720 (+0.077)** and shuffling them alone costs **0.215** F1 — clear label leakage.
- **B3.7 Cross-dataset transfer:** LIAR and articles share only **3.4%** of top-30 features, consistent with articles → LIAR collapsing to macro-F1 **0.370**.

**Conclusion:** across all audits, the classifiers rely mostly on topical, numeric and stylistic shortcuts plus speaker metadata, with almost no genuine veracity evidence. Report only in-domain performance, exclude leaky published credit counts, and interpret black-box explanations only when they pass the faithfulness check.

---

## GitHub upload notes

`.gitignore` intentionally excludes `data/` (32 MB, regenerated by notebook 01) and `models/distilbert_liar/` (268 MB, exceeds GitHub's 100 MB per-file limit). Share the DistilBERT checkpoint via Google Drive and place it at `models/distilbert_liar/` to run the transformer cells/notebook. All other model checkpoints (including BiLSTM and classical pipelines) and **all XAI tables, HTML explanations and figures are included**, so `notebooks/03_xai.ipynb` and `src/xai/run_all.py` run as-is once `data/` is recreated.

---

## Data sources and references

- **LIAR:** Wang (2017), *LIAR: A Benchmark Dataset for Fake News Detection*, ACL — research use only.
- **Articles:** `fake_or_real_news`, George McIntire.
- **Embeddings / backbone:** GloVe (Pennington et al., 2014); DistilBERT (Sanh et al., 2019).
- **Explainability:** LIME (Ribeiro et al., 2016); ELI5; scikit-learn `permutation_importance`.
