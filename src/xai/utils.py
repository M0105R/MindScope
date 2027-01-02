"""Shared helpers for the B1/B3 explainable AI analysis."""
import json
import os
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SEED = 42
CLASSES = ["fake", "real"]
SPLIT_EXPRESSION = r"\W+"

RESULTS = ROOT / "results" / "xai"
FIGURES = ROOT / "figures" / "xai"
for d in [
    RESULTS, FIGURES,
    RESULTS / "lime", RESULTS / "stability", RESULTS / "eli5",
    RESULTS / "eli5" / "local", RESULTS / "eli5" / "blackbox",
    RESULTS / "metadata", RESULTS / "cross_dataset",
]:
    d.mkdir(parents=True, exist_ok=True)


def load_model(name):
    return joblib.load(ROOT / "models" / name)


def load_data(name):
    return pd.read_csv(ROOT / "data" / "processed" / name, keep_default_na=False)


def lime_tokens(text):
    return [t for t in re.split(SPLIT_EXPRESSION, str(text).lower()) if t]


def exact_word_contributions(text, predict_proba, label=1):
    """Exact leave-one-word-out change in P(label), matching LIME's word-removal family."""
    p0 = float(predict_proba([text])[0, label])
    words = lime_tokens(text)
    out = {}
    for w in set(words):
        pattern = re.compile(r"(?<!\w)" + re.escape(w) + r"(?!\w)", re.IGNORECASE)
        perturbed = pattern.sub(" ", str(text))
        if perturbed == text:
            continue
        out[w] = p0 - float(predict_proba([perturbed])[0, label])
    return out


def select_examples(model, test, n_correct=5, n_wrong=5, seed=SEED):
    """Balanced selection of correct and misclassified statements across both classes."""
    preds = model.predict(test.statement)
    rng = np.random.default_rng(seed)
    rows = []
    for correct in [True, False]:
        for label in CLASSES:
            mask = (preds == test.label.values) if correct else (preds != test.label.values)
            idx = np.where(mask & (test.label.values == label))[0]
            k = (n_correct if correct else n_wrong) // 2 + ((n_correct if correct else n_wrong) % 2) * (label == "real")
            pick = rng.choice(idx, size=min(k, len(idx)), replace=False)
            for i in pick:
                rows.append(dict(index=int(i), id=test.id.iloc[i], statement=test.statement.iloc[i],
                                 label=label, pred=str(preds[i]), correct=correct,
                                 p_fake=round(float(model.predict_proba([test.statement.iloc[i]])[0, 0]), 4)))
    return pd.DataFrame(rows).sort_values(["correct", "label"], ascending=[False, True]).reset_index(drop=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k) if isinstance(k, tuple) else k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, indent=2, ensure_ascii=False)


def top_weights_df(pipeline, top=(20, 20)):
    """Exact coefficients of a linear TF-IDF pipeline: positive supports 'real', negative 'fake'."""
    vec = pipeline.named_steps["vect"]
    clf = pipeline.named_steps["clf"]
    names = np.asarray(vec.get_feature_names_out())
    coef = np.asarray(clf.coef_).ravel()
    n_fake, n_real = top
    neg = np.argsort(coef)[:n_fake]
    pos = np.argsort(coef)[-n_real:][::-1]
    rows = ([dict(term=names[i], weight=float(coef[i]), direction="towards fake", feature_rank=r + 1)
             for r, i in enumerate(neg)] +
            [dict(term=names[i], weight=float(coef[i]), direction="towards real", feature_rank=r + 1)
             for r, i in enumerate(pos)])
    return pd.DataFrame(rows)
