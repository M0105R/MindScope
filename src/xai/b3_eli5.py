"""B3: ELI5 global/local weights, linear model comparison, shortcuts, black-box fidelity,
metadata permutation importance, and cross-dataset feature transfer."""
import re

import eli5
import numpy as np
import pandas as pd
from eli5.lime import TextExplainer
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.inspection import permutation_importance

from utils import (CLASSES, RESULTS, ROOT, SEED, load_data, load_model,
                   save_json, select_examples, top_weights_df)

VERACITY = {
    "false", "true", "lie", "lies", "lying", "falsely", "accuracy", "accurate", "correct", "wrong",
    "claim", "claims", "claimed", "says", "said", "told", "according", "report", "reported",
    "evidence", "fact", "facts", "study", "data", "poll", "proof", "verified", "debunked",
    "fake", "real", "actually", "allegedly", "denied", "admitted", "confessed", "misleading",
    "contradicts", "contradicted", "refuted", "supported", "untrue", "not true", "hoax", "fraud",
    "secret", "exposed", "leaked", "documents", "investigation", "audit", "fact-check",
}
STYLISTIC = {
    "not", "no", "never", "none", "nothing", "nobody", "would", "could", "should", "will", "can",
    "all", "every", "most", "some", "many", "more", "less", "than", "very", "just", "only", "even",
    "also", "now", "today", "new", "first", "last", "one", "two", "three", "percent", "%", "$", "!", "?",
    "years", "times", "day", "000", "million", "billion", "average", "more than", "has been", "still",
    "people", "country", "countries", "state", "states", "them", "care", "group", "cut",
    "their", "his", "her", "its", "this", "that", "these", "those", "if", "but", "and", "or",
    "because", "so", "about", "over", "under", "up", "down", "out", "in", "on", "at", "to", "for",
    "from", "with", "by", "of", "is", "are", "was", "were", "be", "been", "has", "have", "had",
    "did", "does", "do", "it", "he", "she", "they", "we", "you", "i", "a", "the", "an", "your",
}
SOURCE = {
    "obama", "obamas", "trump", "clinton", "hillary", "sanders", "bernie", "cruz", "rubio", "bush", "romney",
    "mccain", "palin", "ryan", "pelosi", "reid", "schumer", "warren", "sessions", "comey", "mueller",
    "pence", "biden", "huckabee", "governor", "senator", "president", "candidate", "republican",
    "republicans", "democrat", "democrats", "gop", "rep", "liberal", "liberals", "conservative",
    "conservatives", "mainstream", "media", "cnn", "fox", "breitbart", "infowars", "natural",
    "onion", "wikileaks", "podesta", "maddow", "christie", "walker", "scott walker", "perry", "kasich", "carlson",
    "hannity", "limbaugh", "white house", "fox news", "hillaryclinton", "donald-trump",
}
TOPICAL = {
    "tax", "taxes", "health", "healthcare", "medicare", "obamacare", "immigration", "border", "wall",
    "jobs", "economy", "budget", "deficit", "debt", "war", "military", "veterans", "gun", "guns",
    "abortion", "climate", "energy", "school", "schools", "education", "voting", "vote", "election",
    "elections", "congress", "senate", "house", "court", "supreme", "law", "bill", "laws",
    "social security", "minimum wage", "pensions", "retirement", "benefits", "insurance", "hospital",
    "doctor", "cancer", "vaccine", "water", "filter", "detox", "recipe", "cure", "amazing",
    "shocking", "urgent", "breaking", "opinion", "editorial", "news", "story", "russia", "china",
    "iraq", "afghanistan", "israel", "syria", "korea", "islam", "muslim", "muslims", "illegals",
    "christian", "christians", "science", "research", "university", "college", "police", "crime", "drug", "drugs",
    "trade", "exports", "imports", "oil", "gas", "prices", "inflation", "unemployment", "wages",
    "income", "poverty", "housing", "environment", "pollution", "fda", "epa", "irs", "va", "nasa",
    "wisconsin", "georgia", "american", "white",
}


def categorize(term):
    t = str(term).strip().lower()
    if t in VERACITY or any(k in t for k in ["false", "lie", "fraud", "hoax", "says", "said", "claim", "fact-"]):
        return "veracity / evidential"
    if t in STYLISTIC or any(ch in t for ch in r"!?%$\d") or re.match(r"^_", t):
        return "stylistic / formatting"
    if t in SOURCE:
        return "source / artifact"
    if t in TOPICAL or any(k in t for k in TOPICAL):
        return "topical"
    return "other"


def categorize_char(term):
    t = str(term)
    if any(ch in t for ch in r"!?%$\d"):
        return "punctuation / numbers"
    if t != t.lower() or t != t.upper() and t[:1].isupper():
        return "capitalization"
    if t.startswith(" ") or t.endswith(" "):
        return "spacing / formatting"
    return "word fragment"


def html_of(obj):
    return obj.data if hasattr(obj, "data") else str(obj)


def category_summary(df, col="term"):
    df = df.copy()
    df["category"] = df[col].map(categorize)
    return (df.groupby(["direction", "category"]).size().unstack(fill_value=0)
            .assign(total=lambda d: d.sum(axis=1)))


def run(test=None, valid=None, verbose=True):
    test = load_data("liar_test.csv") if test is None else test
    valid = load_data("liar_valid.csv") if valid is None else valid
    lr = load_model("liar_lr_pipeline.joblib")
    svm = load_model("liar_svm_pipeline.joblib")
    char_lr = load_model("liar_char_lr_pipeline.joblib")
    char_svm = load_model("liar_char_svm_pipeline.joblib")
    art_lr = load_model("articles_lr_pipeline.joblib")
    meta = load_model("liar_text_metadata_pipeline.joblib")
    meta_pub = load_model("liar_text_metadata_published_pipeline.joblib")
    examples = select_examples(lr, test)

    out = {}

    # 1. Global weights + category proportions
    global_tables = {}
    for name, pipe in [("liar_lr", lr), ("liar_svm", svm), ("liar_char_lr", char_lr),
                       ("liar_char_svm", char_svm), ("articles_lr", art_lr)]:
        df = top_weights_df(pipe, top=(20, 20))
        df.to_csv(RESULTS / "eli5" / f"global_{name}.csv", index=False)
        global_tables[name] = df
        html = eli5.format_as_html(eli5.explain_weights(pipe.named_steps["clf"], vec=pipe.named_steps["vect"], top=(20, 20)))
        (RESULTS / "eli5" / f"global_{name}.html").write_text(html, encoding="utf-8")

    cat = category_summary(global_tables["liar_lr"])
    cat.to_csv(RESULTS / "eli5" / "feature_category_summary.csv")
    char_cat = (global_tables["liar_char_lr"].assign(category=lambda d: d.term.map(categorize_char))
                .groupby(["direction", "category"]).size().unstack(fill_value=0))
    char_cat.to_csv(RESULTS / "eli5" / "char_feature_category_summary.csv")
    out["global_categories"] = cat.to_dict()
    out["char_categories"] = char_cat.to_dict()

    # 2. Comparison of two linear models on the same features
    def compare(a, b, k=50):
        ta = top_weights_df(a, top=(k, k)).set_index("term").weight
        tb = top_weights_df(b, top=(k, k)).set_index("term").weight
        shared = set(ta.index) & set(tb.index)
        stable = sorted([(t, float(ta[t]), float(tb[t])) for t in shared if np.sign(ta[t]) == np.sign(tb[t])],
                        key=lambda r: -min(abs(r[1]), abs(r[2])))
        unstable = sorted([(t, float(ta[t]), float(tb[t])) for t in shared if np.sign(ta[t]) != np.sign(tb[t])],
                          key=lambda r: -max(abs(r[1]), abs(r[2])))
        return dict(jaccard_top=len(shared) / len(set(ta.index) | set(tb.index)),
                    n_shared=len(shared), stable=stable[:15], unstable=unstable[:10],
                    lr_only=sorted(set(ta.index) - set(tb.index))[:15],
                    svm_only=sorted(set(tb.index) - set(ta.index))[:15])

    cmp_word = compare(lr, svm)
    cmp_char = compare(char_lr, char_svm, k=100)
    save_json(dict(word=cmp_word, char=cmp_char), RESULTS / "eli5" / "cross_model_comparison.json")
    pd.DataFrame([dict(pair="LIAR word LR vs SVM", jaccard=cmp_word["jaccard_top"], shared=cmp_word["n_shared"]),
                  dict(pair="LIAR char LR vs SVM", jaccard=cmp_char["jaccard_top"], shared=cmp_char["n_shared"])]
                 ).to_csv(RESULTS / "eli5" / "cross_model_summary.csv", index=False)
    out["cross_model"] = dict(word_jaccard=cmp_word["jaccard_top"], char_jaccard=cmp_char["jaccard_top"])

    # 3. Local ELI5 explanations for 10 representative + 2 error-analysis statements
    err_d = pd.read_csv(ROOT / "results" / "distilbert_test_predictions.csv")
    err_b = pd.read_csv(ROOT / "results" / "bilstm_test_predictions.csv")
    a6 = []
    for pred_df, model_name, pred_col in [(err_d, "distilbert", "pred_distilbert"), (err_b, "bilstm", "pred_bilstm")]:
        bad = pred_df[pred_df.label != pred_df[pred_col]].copy()
        bad["confidence"] = (bad["p_fake_" + model_name] - 0.5).abs()
        top = bad.sort_values("confidence", ascending=False).iloc[0]
        a6.append(dict(statement=top.statement, label=top.label, model=model_name,
                       p_fake=top["p_fake_" + model_name], pred=top[pred_col]))
    a6_df = pd.DataFrame(a6)
    a6_df.to_csv(RESULTS / "eli5" / "a6_error_examples.csv", index=False)

    local_rows = []
    for i, ex in examples.iterrows():
        e = eli5.explain_prediction(lr.named_steps["clf"], doc=ex.statement,
                                    vec=lr.named_steps["vect"], top=20)
        (RESULTS / "eli5" / "local" / f"local_{i}.html").write_text(eli5.format_as_html(e), encoding="utf-8")
        local_rows.append(dict(example=i, source="B1 selection", label=ex.label, pred=ex.pred,
                               correct=ex.correct, statement=ex.statement,
                               p_fake=ex.p_fake, html=f"local_{i}.html"))
    for i, ex in a6_df.iterrows():
        j = len(examples) + i
        e = eli5.explain_prediction(lr.named_steps["clf"], doc=ex.statement,
                                    vec=lr.named_steps["vect"], top=20)
        (RESULTS / "eli5" / "local" / f"local_{j}.html").write_text(eli5.format_as_html(e), encoding="utf-8")
        local_rows.append(dict(example=j, source="A6 " + ex.model, label=ex.label, pred=ex.pred,
                               correct=False, statement=ex.statement,
                               p_fake=ex.p_fake, html=f"local_{j}.html"))
    pd.DataFrame(local_rows).to_csv(RESULTS / "eli5" / "local_explanations.csv", index=False)

    # 4. Black-box ELI5 (DistilBERT and BiLSTM) + fidelity threshold
    from person2_models import load_bilstm, load_distilbert
    black = load_distilbert(), load_bilstm()
    black_rows = []
    bb_texts = [(f"ex{i}", ex.statement) for i, ex in examples.head(6).iterrows()] + \
               [(f"a6_{i}", ex.statement) for i, ex in a6_df.iterrows()]
    for name, fn in zip(["distilbert", "bilstm"], black):
        for tag, text in bb_texts:
            te = TextExplainer(random_state=SEED, n_samples=500).fit(text, fn)
            metrics = te.metrics_
            kl, score = float(metrics["mean_KL_divergence"]), float(metrics["score"])
            reliable = (kl < 0.01) and (score > 0.90)
            fname = f"{name}_{tag}.html"
            (RESULTS / "eli5" / "blackbox" / fname).write_text(
                html_of(te.show_prediction(target_names=CLASSES)), encoding="utf-8")
            black_rows.append(dict(model=name, example=tag, statement=text,
                                   mean_KL_divergence=kl, fidelity_score=score,
                                   reliable=reliable, html=fname))
    bb_df = pd.DataFrame(black_rows)
    bb_df.to_csv(RESULTS / "eli5" / "blackbox" / "blackbox_fidelity.csv", index=False)
    out["blackbox"] = dict(mean_kl=float(bb_df.mean_KL_divergence.mean()),
                           mean_score=float(bb_df.fidelity_score.mean()),
                           reliable_share=float(bb_df.reliable.mean()))

    # 5. Character-level shortcuts: TextExplainer(char_based=True) + masking ablation
    char_rows = []
    for i, ex in examples.iloc[[0, 1, 5, 6]].iterrows():
        te = TextExplainer(char_based=True, random_state=SEED, n_samples=500).fit(ex.statement, lr.predict_proba)
        fname = f"char_lr_ex{i}.html"
        (RESULTS / "eli5" / "local" / fname).write_text(
            html_of(te.show_prediction(target_names=CLASSES)), encoding="utf-8")
        char_rows.append(dict(model="liar_lr", example=i, statement=ex.statement,
                              mean_KL_divergence=float(te.metrics_["mean_KL_divergence"]),
                              fidelity_score=float(te.metrics_["score"]), html=fname))
    for i, ex in examples.iloc[[0, 5]].iterrows():
        te = TextExplainer(char_based=True, random_state=SEED, n_samples=500).fit(ex.statement, black[1])
        fname = f"char_bilstm_ex{i}.html"
        (RESULTS / "eli5" / "local" / fname).write_text(
            html_of(te.show_prediction(target_names=CLASSES)), encoding="utf-8")
        char_rows.append(dict(model="bilstm", example=i, statement=ex.statement,
                              mean_KL_divergence=float(te.metrics_["mean_KL_divergence"]),
                              fidelity_score=float(te.metrics_["score"]), html=fname))
    pd.DataFrame(char_rows).to_csv(RESULTS / "eli5" / "char_word_fidelity.csv", index=False)

    masks = {
        "lowercase": lambda s: s.lower(),
        "no punctuation": lambda s: re.sub(r"[^\w\s]", " ", s),
        "numbers -> NUM": lambda s: re.sub(r"\d+(?:[.,]\d+)*", " NUM ", s),
        "no numbers": lambda s: re.sub(r"\d+(?:[.,]\d+)*", " ", s),
        "no 'Says' prefix": lambda s: re.sub(r"^\s*says\s+", "", s, flags=re.I),
        "no ! or ?": lambda s: re.sub(r"[!?]", "", s),
    }
    mask_rows = []
    for i, ex in examples.iterrows():
        p0 = float(lr.predict_proba([ex.statement])[0, 0])
        c0 = lr.predict([ex.statement])[0]
        for name, fn in masks.items():
            p = float(lr.predict_proba([fn(ex.statement)])[0, 0])
            mask_rows.append(dict(example=i, shortcut=name, p_fake_orig=round(p0, 4),
                                  p_fake_masked=round(p, 4), delta_p_fake=round(p - p0, 4),
                                  flipped=lr.predict([fn(ex.statement)])[0] != c0))
    mask_df = pd.DataFrame(mask_rows)
    mask_df.to_csv(RESULTS / "eli5" / "shortcut_masking.csv", index=False)
    out["shortcut_masking"] = dict(mean_abs_delta=mask_df.delta_p_fake.abs().mean(),
                                   flip_rate=mask_df.flipped.mean(),
                                   by_shortcut=mask_df.groupby("shortcut").agg(
                                       mean_abs_delta=("delta_p_fake", lambda s: s.abs().mean()),
                                       flip_rate=("flipped", "mean")).round(4).to_dict())

    # 6. Metadata permutation importance (grouped correlated columns) + leakage
    def macro_f1(model, X, y):
        return f1_score(y, model.predict(X), average="macro", zero_division=0)

    base_corr = macro_f1(meta, valid, valid.label)
    base_pub = macro_f1(meta_pub, valid, valid.label)
    groups = {
        "text (statement)": ["statement"],
        "speaker": ["speaker"],
        "party": ["party"],
        "subject": ["subject"],
        "credit history (5 corrected priors)": ["barely_true_prior", "false_prior", "half_true_prior",
                                                "mostly_true_prior", "pants_fire_prior"],
        "credit history (5 published counts, leakage)": ["barely_true_n", "false_n", "half_true_n",
                                                          "mostly_true_n", "pants_fire_n"],
    }
    perm_rows = []
    rng = np.random.default_rng(SEED)
    for model_name, model, base, credit_key in [
        ("corrected", meta, base_corr, "credit history (5 corrected priors)"),
        ("published (leakage)", meta_pub, base_pub, "credit history (5 published counts, leakage)"),
    ]:
        for gname, cols in groups.items():
            if model_name == "corrected" and "published" in gname:
                continue
            if model_name != "corrected" and "corrected" in gname:
                continue
            drops = []
            for _ in range(5):
                X = valid.copy()
                idx = rng.permutation(len(X))
                for c in cols:
                    X[c] = X[c].values[idx]
                drops.append(base - macro_f1(model, X, valid.label))
            perm_rows.append(dict(model=model_name, group=gname, baseline_f1=base,
                                  mean_f1_drop=float(np.mean(drops)), sd=float(np.std(drops))))
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(RESULTS / "metadata" / "grouped_permutation.csv", index=False)
    raw_r = permutation_importance(meta, valid, valid.label, scoring="f1_macro",
                                   n_repeats=5, random_state=SEED)
    pd.Series(raw_r.importances_mean, valid.columns).sort_values(ascending=False).to_csv(
        RESULTS / "metadata" / "raw_column_permutation.csv")
    out["metadata"] = dict(corrected_f1=base_corr, published_f1=base_pub,
                           leakage_gain=base_pub - base_corr,
                           grouped=perm_df.to_dict(orient="records"))

    # 7. Cross-dataset top features
    liar_top = set(top_weights_df(lr, top=(30, 30)).term)
    art_top = set(top_weights_df(art_lr, top=(30, 30)).term)
    save_json(dict(jaccard_top30=len(liar_top & art_top) / len(liar_top | art_top),
                   shared=sorted(liar_top & art_top),
                   liar_only=sorted(liar_top - art_top)[:20],
                   articles_only=sorted(art_top - liar_top)[:20]),
              RESULTS / "cross_dataset" / "top_feature_overlap.json")
    cross_df = pd.read_csv(ROOT / "results" / "cross_dataset.csv")
    out["cross_dataset"] = dict(jaccard_top30=len(liar_top & art_top) / len(liar_top | art_top),
                                f1=cross_df[["trained_on", "tested_on", "model", "macro_f1"]].to_dict(orient="records"))

    save_json(out, RESULTS / "b3_summary.json")
    if verbose:
        print("B3 done: categories", cat.to_dict("index"))
        print("Black-box:", out["blackbox"], "| Metadata leakage gain:", round(out["metadata"]["leakage_gain"], 4))
    return out
