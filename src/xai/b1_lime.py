"""B1: LIME reliability audit on LIAR TF-IDF + Logistic Regression."""
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer

from utils import (CLASSES, RESULTS, SEED, exact_word_contributions,
                   load_data, load_model, save_json, select_examples)

SEEDS = [42, 43, 44, 45, 46]


def run(test=None, lr=None, verbose=True):
    test = load_data("liar_test.csv") if test is None else test
    lr = load_model("liar_lr_pipeline.joblib") if lr is None else lr
    examples = select_examples(lr, test)
    explainer = LimeTextExplainer(class_names=list(lr.classes_), split_expression=r"\W+", random_state=SEED)

    rows, exact_rows = [], []
    for j, ex in examples.iterrows():
        text = ex.statement
        exp = explainer.explain_instance(text, lr.predict_proba, num_features=6, num_samples=2000)
        as_list = exp.as_list(label=1)
        exact = exact_word_contributions(text, lr.predict_proba, label=1)
        top_exact = sorted(exact.items(), key=lambda kv: -abs(kv[1]))[:6]
        for feature_rank, (term, w) in enumerate(as_list, 1):
            rows.append(dict(example=j, id=ex.id, statement=text, label=ex.label, pred=ex.pred,
                             correct=ex.correct, feature_rank=feature_rank, term=term.lower(), lime_weight=w))
        for feature_rank, (term, w) in enumerate(top_exact, 1):
            exact_rows.append(dict(example=j, id=ex.id, term=term, exact_delta_real=w, feature_rank=feature_rank))
        if j in [0, 5]:
            exp.save_to_file(str(RESULTS / "lime" / f"highlight_{j}_{'correct' if ex.correct else 'misclassified'}.html"))

    lime_df = pd.DataFrame(rows)
    exact_df = pd.DataFrame(exact_rows)
    lime_df.to_csv(RESULTS / "lime" / "lime_explanations_2000.csv", index=False)
    exact_df.to_csv(RESULTS / "lime" / "lime_vs_exact_terms.csv", index=False)
    examples.to_csv(RESULTS / "lime" / "selected_examples.csv", index=False)

    overlap = []
    for j, ex in examples.iterrows():
        a = set(lime_df[(lime_df.example == j) & (lime_df.feature_rank <= 5)].term)
        b = set(exact_df[(exact_df.example == j) & (exact_df.feature_rank <= 5)].term)
        overlap.append(dict(example=j, jaccard_top5=len(a & b) / len(a | b) if a | b else 0.0,
                            shared=sorted(a & b), lime_only=sorted(a - b), exact_only=sorted(b - a)))
    overlap_df = pd.DataFrame(overlap)
    overlap_df.to_csv(RESULTS / "lime" / "lime_vs_exact_summary.csv", index=False)

    stab = []
    for n_samples in [2000, 500]:
        for seed in SEEDS:
            exp_obj = LimeTextExplainer(class_names=list(lr.classes_), split_expression=r"\W+", random_state=seed)
            for j, ex in examples.iterrows():
                e = exp_obj.explain_instance(ex.statement, lr.predict_proba,
                                             num_features=6, num_samples=n_samples)
                terms = [t.lower() for t, _ in e.as_list(label=1)]
                ref = lime_df[(lime_df.example == j) & (lime_df.feature_rank <= 5)].term.tolist()
                ref_sign = dict(zip(lime_df[lime_df.example == j].term, lime_df[lime_df.example == j].lime_weight))
                asl = [(t.lower(), w) for t, w in e.as_list(label=1)]
                stab.append(dict(n_samples=n_samples, seed=seed, example=j,
                                 jaccard_top5=len(set(terms[:5]) & set(ref)) / len(set(terms[:5]) | set(ref)),
                                 jaccard_top6=len(set(terms) & set(lime_df[lime_df.example == j].term)) / 6,
                                 sign_agreement=np.mean([np.sign(w) == np.sign(ref_sign[t])
                                                         for t, w in asl if t in ref_sign])))
    stab_df = pd.DataFrame(stab)
    stab_df.to_csv(RESULTS / "stability" / "lime_stability_runs.csv", index=False)
    summary = stab_df.groupby("n_samples")[["jaccard_top5", "jaccard_top6", "sign_agreement"]].agg(["mean", "median", "min"]).round(4)
    summary.to_csv(RESULTS / "stability" / "lime_stability_summary.csv")

    result = dict(
        n_examples=len(examples),
        mean_jaccard_vs_exact=float(overlap_df.jaccard_top5.mean()),
        stability=summary.to_dict(),
    )
    save_json(result, RESULTS / "lime" / "b1_summary.json")
    if verbose:
        print("B1 LIME:", result["n_examples"], "statements; mean top-5 overlap with exact contributions:",
              round(result["mean_jaccard_vs_exact"], 3))
        print(summary.to_string())
    return examples, lime_df, exact_df, overlap_df, stab_df
