# Start here, Person 3 (XAI)

Part 1 (data, classical models) and Part 2 (BiLSTM, DistilBERT) are done. All models are trained: you do not need to train anything.

## Install
```bash
pip install -r requirements.txt
```
Create your notebook in `notebooks/` (for example `03_xai.ipynb`).

## Load the neural models
```python
import os, sys
if os.path.basename(os.getcwd()) == "notebooks": os.chdir("..")
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from person2_models import load_bilstm, load_distilbert, CLASSES

predict_proba = load_distilbert()      # or load_bilstm()
test = pd.read_csv("data/processed/liar_test.csv", keep_default_na=False)
```

## LIME
```python
from lime.lime_text import LimeTextExplainer
explainer = LimeTextExplainer(class_names=CLASSES, random_state=42)
exp = explainer.explain_instance(test.statement[0], predict_proba, num_features=6, num_samples=500)
print(exp.as_list())                   # positive = towards "real"
```

## ELI5 TextExplainer (black-box models)
```python
from eli5.lime import TextExplainer
te = TextExplainer(random_state=42, n_samples=500).fit(test.statement[0], predict_proba)
print(te.metrics_)                     # mean_KL_divergence and score = fidelity
te.show_prediction(target_names=CLASSES)
```

## What the brief asks, and which model to use
| Task | Model |
|---|---|
| B1: LIME, 10 statements, 5 seeds, `num_samples` 2000 then 500 | `models/liar_lr_pipeline.joblib` (see README) |
| B3: global weights, comparison of two linear models | `liar_lr_pipeline.joblib`, `liar_svm_pipeline.joblib` |
| B3: character-level shortcuts | `TextExplainer(char_based=True)` |
| B3: black-box explanations and fidelity | DistilBERT or BiLSTM, code above |
| B3: metadata importance | `liar_text_metadata_pipeline.joblib` (see README) |
| B3: cross-dataset top features | `liar_lr_pipeline.joblib`, `articles_lr_pipeline.joblib` |
| A6: 30 errors to inspect | `results/distilbert_test_predictions.csv`, `bilstm_test_predictions.csv`, `liar_test_predictions.csv` |

## Good to know
- DistilBERT ignores capital letters, and the BiLSTM ignores capital letters and punctuation. A capitalization shortcut cannot appear for them.
- DistilBERT is strongest on `true` (79% correct) and `mostly-true` (77%), weakest on `barely-true` (49%).
- Not assigned yet: robustness tests (typos, negation, paraphrases), part A6.
- `models/distilbert_liar/` is too big for GitHub (100 MB limit per file). Share it by Drive.
