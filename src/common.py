"""Shared helpers. Import this module before loading the text + metadata models."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.neighbors import NearestNeighbors

SEED = 42
CLASSES = ["fake", "real"]
BINARY = {"true": "real", "mostly-true": "real", "half-true": "real",
          "barely-true": "fake", "false": "fake", "pants-fire": "fake"}


def split_subjects(s):
    """'energy,history' -> ['energy', 'history'] (analyzer of the metadata model)."""
    return [x.strip() for x in s.split(",") if x.strip()]


def fake_score(model, X):
    """Score that grows with P(fake); works with predict_proba and decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index("fake")]
    return -model.decision_function(X)          # positive decision = classes_[1] = 'real'


def evaluate(name, model, X, y):
    p = model.predict(X)
    P, R, F, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    per = f1_score(y, p, average=None, labels=CLASSES, zero_division=0)
    return dict(model=name, accuracy=accuracy_score(y, p), precision=P, recall=R, macro_f1=F,
                f1_fake=per[0], f1_real=per[1], roc_auc=roc_auc_score(y == "fake", fake_score(model, X)))


def nearest_similarity(ref, query, same=False):
    """Cosine similarity (word TF-IDF) and index of the closest text in `ref` for each query."""
    v = TfidfVectorizer(sublinear_tf=True).fit(ref)
    nn = NearestNeighbors(n_neighbors=2 if same else 1, metric="cosine", algorithm="brute").fit(v.transform(ref))
    d, i = nn.kneighbors(v.transform(query))
    if not same:
        return 1 - d[:, 0], i[:, 0]
    me = np.arange(len(i)); first_is_me = i[:, 0] == me
    return 1 - np.where(first_is_me, d[:, 1], d[:, 0]), np.where(first_is_me, i[:, 1], i[:, 0])
