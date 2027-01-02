# Detecting fake news with NLP: building, evaluating and auditing a classifier

Joint project, NLP and Explainable AI, PGE4 INI.

**Team:** Aryan Mattelloo, Monisha Reddy, Osee Ado

## Install and run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_data_and_classical_baselines.ipynb   # run all cells, about 7 minutes on 2 cores
```
**Run this notebook first:** it downloads the raw data and creates the `data/` folder, which is not stored in Git. Seed: 42.

## Structure
| Path | Content | Part |
|---|---|---|
| `notebooks/01_data_and_classical_baselines.ipynb` | Exploration, preprocessing ablation, classical models, metadata, cross-dataset test | A1, A2, A3 |
| `src/person2_models.py` | Loads the BiLSTM and DistilBERT for LIME and ELI5 | B |
| `src/common.py` | Shared functions (evaluation, labels, near-duplicates) | all |
| `data/processed/` | Clean splits of LIAR and the article dataset (not in Git: created by notebook 01) | all |
| `models/`, `results/`, `figures/` | Saved models, tables and graphs | all |
| `notebooks/02a_bilstm_glove.ipynb` | BiLSTM with GloVe embeddings, LIAR and articles | A4 |
| `notebooks/02b_distilbert.ipynb` | DistilBERT fine-tuning (GPU needed), model comparison | A5 |
| to add | Robustness tests, error analysis | A6 |
| `notebooks/03_xai.ipynb` | LIME reliability (B1), ELI5 global/local, shortcuts, black-box fidelity, metadata, cross-dataset | B1, B3 |
| `src/xai/` + `results/xai/` + `figures/xai/` | Reproducible XAI scripts and saved tables, HTML explanations and figures | B1, B3 |
| `RESULTS_XAI.md` | Concise Person 3 XAI findings and faithfulness/stability tables | B1, B3 |

Labels everywhere: `real` (true, mostly-true, half-true) and `fake` (barely-true, false, pants-fire).

## Main results (test set, Logistic Regression)
| Model | Macro-F1 | ROC-AUC |
|---|---|---|
| LIAR, majority class | 0.362 | 0.500 |
| LIAR, TF-IDF, text only | 0.616 | 0.671 |
| LIAR, text + corrected metadata | 0.656 | 0.711 |
| LIAR, text + published credit counts (**label leakage**, not a valid result) | 0.719 | 0.772 |
| Articles, TF-IDF | 0.939 | 0.984 |
| Trained on articles, tested on LIAR | 0.370 | 0.533 |
| Trained on LIAR, tested on articles | 0.588 | 0.645 |

### Neural models (test set, macro-F1)
| Trained on, tested on | TF-IDF + Logistic Regression | BiLSTM + GloVe | DistilBERT |
|---|---|---|---|
| LIAR, LIAR (neural models: mean of 3 seeds) | 0.616 | 0.603 | 0.633 |
| Articles, articles | 0.939 | 0.939 | 0.973 |
| Articles, LIAR | 0.370 | 0.520 | 0.538 |
| LIAR, articles | 0.588 | 0.630 | 0.586 |

On LIAR the gain of DistilBERT over Logistic Regression is not statistically reliable (+0.016 for the saved model, 95% bootstrap interval -0.012 to +0.044). Details: `results/comparison_liar.csv`. Training times come from different machines (CPU and GPU) and are not directly comparable.

## Starting the XAI part
```python
import sys, joblib, pandas as pd, eli5
sys.path.insert(0, "src")                       # needed to load the metadata models
from lime.lime_text import LimeTextExplainer
from sklearn.inspection import permutation_importance

test = pd.read_csv("data/processed/liar_test.csv", keep_default_na=False)
valid = pd.read_csv("data/processed/liar_valid.csv", keep_default_na=False)

# B1: LIME on TF-IDF + Logistic Regression (positive = towards "real")
lr = joblib.load("models/liar_lr_pipeline.joblib")
explainer = LimeTextExplainer(class_names=list(lr.classes_), random_state=42)
print(explainer.explain_instance(test.statement[0], lr.predict_proba, num_features=6, num_samples=2000).as_list())

# Global weights
print(eli5.format_as_text(eli5.explain_weights(lr["clf"], vec=lr["vect"], top=(20, 20)))[:600])

# Metadata importance on validation. Shuffle the five credit columns together in the final analysis: they are correlated.
meta = joblib.load("models/liar_text_metadata_pipeline.joblib")
r = permutation_importance(meta, valid, valid.label, scoring="f1_macro", n_repeats=5, random_state=42)
print(pd.Series(r.importances_mean, valid.columns).sort_values(ascending=False).head(8))
```
The SVM has no `predict_proba`, so LIME uses Logistic Regression. ELI5 works with both.

## Person 3 XAI (complete)
```bash
jupyter notebook notebooks/03_xai.ipynb        # executed, all outputs saved
# or regenerate every table / HTML / figure deterministically (seed 42):
python src/xai/run_all.py
```
See `RESULTS_XAI.md` for the full write-up. `models/distilbert_liar/` (268 MB) and `data/` are excluded by `.gitignore` for GitHub; run notebook 01 to recreate `data/`, and share the DistilBERT checkpoint via Drive as noted in `START_HERE_PERSON_3.md`. All other models (including BiLSTM and classical pipelines) and every XAI artifact are included.

## Data sources
LIAR: Wang (2017), ACL, research use only. Articles: `fake_or_real_news`, George McIntire.
