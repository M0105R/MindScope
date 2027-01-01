# Detecting fake news with NLP: building, evaluating and auditing a classifier

Joint project, NLP and Explainable AI, PGE4 INI.

**Team:** [name 1] (A1 to A3), [name 2], [name 3]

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
| `src/common.py` | Shared functions (evaluation, labels, near-duplicates) | all |
| `data/processed/` | Clean splits of LIAR and the article dataset (not in Git: created by notebook 01) | all |
| `models/`, `results/`, `figures/` | Saved models, tables and graphs | all |
| to add: `notebooks/02_...` | Static embeddings, transformer, robustness, error analysis | A4 to A6 |
| to add: `notebooks/03_...` | LIME and ELI5 exercises | B |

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

## Data sources
LIAR: Wang (2017), ACL, research use only. Articles: `fake_or_real_news`, George McIntire.
