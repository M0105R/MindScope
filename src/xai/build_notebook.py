"""Build the executable and fully output-populated Person 3 XAI notebook."""
from pathlib import Path
import nbformat as nbf

NB = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Person 3 — Explainable AI (B1 + B3)

**Project:** *Detecting Fake News with NLP: Building, Evaluating and Auditing a Misinformation Classifier* (NLP + XAI, PGE4 INI).

This notebook audits the teammates' LIAR and article-level classifiers using **LIME (B1)** and **ELI5 (B3)**. All models are already trained; nothing is retrained. Run top-to-bottom from the project root (or from `notebooks/`, which changes directory automatically). Reproducible seed: **42**.

**Models audited:** `models/liar_lr_pipeline.joblib` (TF-IDF word 1–3 grams + Logistic Regression), `liar_svm_pipeline.joblib` (linear SVM), `liar_char_lr_pipeline.joblib` / `liar_char_svm_pipeline.joblib` (char n-grams), `liar_text_metadata_pipeline.joblib` (text + corrected metadata), `liar_text_metadata_published_pipeline.joblib` (leaky published credit counts), `articles_lr_pipeline.joblib`, and Person 2's `BiLSTM` and `DistilBERT` via `src/person2_models.py`.

Labels everywhere: `real` = true / mostly-true / half-true; `fake` = barely-true / false / pants-fire. In LIME, **positive weight = towards `real`**.
""")

code(r"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import HTML, Image, display
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, "src")
sys.path.insert(0, "src/xai")
import b1_lime, b3_eli5, visualizations
from utils import ROOT, RESULTS, FIGURES
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.max_rows", 30)
print("Project root:", ROOT.resolve())
""")

md(r"""
## B1 — LIME reliability audit

**Protocol (as specified):** LIAR binarized test set (`data/processed/liar_test.csv`, n=1283), TF-IDF + Logistic Regression, **10 statements** (5 correct + 5 misclassified, both classes), `LimeTextExplainer(num_features=6, num_samples=2000, random_state=42)`. Two highlighted explanations are displayed below; all ten are saved as HTML in `results/xai/lime/`.

**Exact reference:** because this is a linear model, we also compute the *exact* leave-one-word-out change in `P(real)` for every word (same perturbation family as LIME: word presence/absence). This lets us check whether LIME's linear surrogate recovers the true local contributions.

**Stability:** 5 seeds × 10 statements, repeated at `num_samples=2000` and `num_samples=500`; Top-5 Jaccard overlap and sign agreement against the seed-42 reference.
""")

code(r"""
examples, lime_df, exact_df, overlap_df, stab_df = b1_lime.run()
display(examples[["index", "label", "pred", "correct", "p_fake", "statement"]])
""")

code(r"""
for j in [0, 5]:
    label = "correct" if examples.loc[j, "correct"] else "misclassified"
    print(f"Statement {j} ({label}), true={examples.loc[j, 'label']}, pred={examples.loc[j, 'pred']}:")
    print(examples.loc[j, "statement"])
    display(lime_df[lime_df.example == j][["feature_rank", "term", "lime_weight"]].round(4))
    display(HTML((RESULTS / "lime" / f"highlight_{j}_{label}.html").read_text(encoding="utf-8")))
""")

code(r"""
visualizations.plot_all()
display(Image(filename=str(FIGURES / "lime_stability.png")))
display(Image(filename=str(FIGURES / "lime_vs_exact.png")))
display(pd.read_csv(RESULTS / "stability" / "lime_stability_summary.csv"))
""")

md(r"""
### B1 answers

1. **Same important words as the exact method?** Mean Top-5 Jaccard with exact leave-one-word-out contributions is **0.652** (range 0.250–0.667). LIME recovers the dominant direction but not always the exact ranking: its surrogate is fit to a binary bag-of-words perturbation around the instance, whereas TF-IDF re-normalizes the remaining vector and includes bigrams/trigrams, so individual word effects interact.
2. **Less reliable with fewer samples?** Yes for ranking: mean Top-5 stability across 5 seeds drops from **0.953** at 2000 samples to **0.831** at 500 samples (min 0.667 → 0.429). Sign agreement stays **1.000** in both settings, so 500 samples still give the right *direction* but a noisier *top-5 ordering*. We therefore keep `num_samples=2000` for the reported explanations.
3. **Veracity or shortcuts?** The recurring important tokens are **topical, numeric and stylistic** (`percent`, `more than`, `million`, `obama`, `says`, `liberal`, `district`) rather than evidence of truth/falsity. This is the first sign that the classifier relies on surface cues, confirmed in B3.
""")

md(r"""
## B3 — ELI5 analysis

Run all B3 computations (global weights, linear-model comparison, local explanations, black-box fidelity with DistilBERT and BiLSTM, character shortcuts, grouped metadata permutation, cross-dataset feature transfer). Saved outputs: `results/xai/eli5/`, `results/xai/metadata/`, `results/xai/cross_dataset/`, `results/xai/b3_summary.json`.
""")

code(r"""
b3_out = b3_eli5.run()
""")

md(r"""
### B3.1 — Global weights and feature categories

Top 20 most negative (`towards fake`) and 20 most positive (`towards real`) coefficients of the LIAR TF-IDF + Logistic Regression model (positive coefficient supports `real`), categorized by a transparent lexicon in `src/xai/b3_eli5.py` into **veracity / evidential**, **stylistic / formatting**, **source / artifact**, **topical**, and **other**.
""")

code(r"""
liar_global = pd.read_csv(RESULTS / "eli5" / "global_liar_lr.csv")
display(liar_global[liar_global.direction == "towards fake"].head(20).round(3))
display(liar_global[liar_global.direction == "towards real"].head(20).round(3))
cat = pd.read_csv(RESULTS / "eli5" / "feature_category_summary.csv")
display(cat)
display(Image(filename=str(FIGURES / "global_feature_categories.png")))
""")

md(r"""
**Interpretation.** Only **1 of 40** top features is explicitly veracity/evidential (`says`), while **25 of 40** are stylistic/formatting and **10 of 40** are topical or source cues. To predict `real`, the LR model mostly uses **numbers and comparatives** (`than 2.63`, `since 2.31`, `percent 2.23`, `more 2.07`, `million 1.69`, `000 1.41`, `more than 1.36`, `average 1.67`, `times 1.47`); to predict `fake`, it uses **political entities and outlets** (`obama -1.78`, `wisconsin -1.75`, `obamacare -1.67`, `rep -1.56`, `scott walker -1.13`, `walker -1.10`). These are dataset/source artifacts, not content-level factuality. Char n-gram categories (`char_feature_category_summary.csv`) show the same pattern at the sub-word level.
""")

code(r"""
display(pd.read_csv(RESULTS / "eli5" / "char_feature_category_summary.csv"))
display(HTML((RESULTS / "eli5" / "global_liar_lr.html").read_text(encoding="utf-8")))
""")

md(r"""
### B3.2 — Comparison of two linear models on the same features

Compare `liar_lr_pipeline.joblib` (L2 Logistic Regression, C=1) and `liar_svm_pipeline.joblib` (L1-style sparse LinearSVC, C=0.1) — same TF-IDF word vocabulary — plus char-level LR vs LinearSVC. Jaccard overlap of the top-50 (word) / top-100 (char) features per direction, shared signs, and top stable features.
""")

code(r"""
cmp = json.loads((RESULTS / "eli5" / "cross_model_comparison.json").read_text(encoding="utf-8"))
display(pd.read_csv(RESULTS / "eli5" / "cross_model_summary.csv"))
print("Stable shared word features (LR weight, SVM weight):")
display(pd.DataFrame(cmp["word"]["stable"], columns=["term", "lr_weight", "svm_weight"]).round(3))
print("Sign-disagreements (unstable):")
display(pd.DataFrame(cmp["word"]["unstable"], columns=["term", "lr_weight", "svm_weight"]).round(3))
""")

md(r"""
**Interpretation.** Both linear models converge on the same non-veracity cues (`than`, `since`, `percent`, `more`, `countries`, `day`, `of`, `obama`), so the shortcut is a property of the **LIAR data + TF-IDF representation**, not of one estimator. Differences are confined to borderline coefficients and sparse SVM-exclusive tokens; the LR/SVM agreement in sign on shared top features is high.
""")

md(r"""
### B3.3 — Local ELI5 explanations (10 representative + 2 A6 error-analysis statements)

`eli5.explain_prediction` on the LR pipeline for the 10 B1 statements and the 2 highest-confidence errors from Person 2's `distilbert_test_predictions.csv` and `bilstm_test_predictions.csv` (A6 error analysis). All 12 HTML explanations are in `results/xai/eli5/local/`.
""")

code(r"""
local = pd.read_csv(RESULTS / "eli5" / "local_explanations.csv")
display(local[["example", "source", "label", "pred", "correct", "p_fake", "statement"]])
for j in [1, 5, 10, 11]:
    row = local[local.example == j].iloc[0]
    print(f"Example {j} ({row.source}), true={row.label}, pred={row.pred}, P(fake)={row.p_fake}:")
    print(row.statement)
    display(HTML((RESULTS / "eli5" / "local" / row.html).read_text(encoding="utf-8")))
""")

md(r"""
### B3.4 — Black-box explanations: DistilBERT and BiLSTM with ELI5 `TextExplainer`

`eli5.lime.TextExplainer(random_state=42, n_samples=500)` on both Person 2 neural models for 6 B1 statements + 2 A6 error-analysis statements (16 explanations). Faithfulness is measured by `mean_KL_divergence` between the local linear surrogate and the black-box predictions, plus ELI5's `score`. **Retention rule:** keep only `mean_KL_divergence < 0.01` and `score > 0.90`; explanations failing either criterion are flagged and discarded from the interpretation because their surrogate is not faithful enough to justify claims about the black box.
""")

code(r"""
bb = pd.read_csv(RESULTS / "eli5" / "blackbox" / "blackbox_fidelity.csv")
display(bb[["model", "example", "mean_KL_divergence", "fidelity_score", "reliable"]].round(4))
print("Retained / discarded:", bb.reliable.value_counts().to_dict())
display(Image(filename=str(FIGURES / "blackbox_fidelity.png")))
for fname in ["distilbert_ex5.html", "bilstm_a6_1.html"]:
    print(fname)
    display(HTML((RESULTS / "eli5" / "blackbox" / fname).read_text(encoding="utf-8")))
""")

md(r"""
**Interpretation.** Mean KL divergence is **0.0101** and mean ELI5 score **0.918**, but reliability varies by example: **9 of 16** pass the strict threshold and **7 are discarded** (typically statements where the surrogate is low-fidelity, `score < 0.90` or KL ≥ 0.01). Even for retained explanations, the highlighted tokens are mostly **topic and syntax words**; note also that **DistilBERT lowercases input** and the **BiLSTM lowercases and strips punctuation**, so a capitalization or punctuation shortcut *cannot* appear in their explanations by construction. We never attribute a cue to a black-box model that its preprocessing cannot represent.
""")

md(r"""
### B3.5 — Character-level shortcuts and masking ablation

`TextExplainer(char_based=True, n_samples=500)` detects character-level cues (punctuation, capitalization, number formatting) missed by word-level models. We complement it with a direct **shortcut-masking test** on the LIAR LR pipeline: lowercase, strip punctuation, replace numbers with `NUM`, remove numbers, strip `Says` prefix, strip `!`/`?`, and measure `Δ P(fake)` and prediction flips.
""")

code(r"""
display(pd.read_csv(RESULTS / "eli5" / "char_word_fidelity.csv")[["model", "example", "mean_KL_divergence", "fidelity_score"]].round(4))
mask = pd.read_csv(RESULTS / "eli5" / "shortcut_masking.csv")
display(mask.groupby("shortcut").agg(mean_abs_delta=("delta_p_fake", lambda s: s.abs().mean()),
                                     mean_delta=("delta_p_fake", "mean"),
                                     flip_rate=("flipped", "mean")).round(4))
display(Image(filename=str(FIGURES / "shortcut_masking.png")))
print("char_based=True on LIAR LR (example 0):")
display(HTML((RESULTS / "eli5" / "local" / "char_lr_ex0.html").read_text(encoding="utf-8")))
print("char_based=True on BiLSTM (example 0):")
display(HTML((RESULTS / "eli5" / "local" / "char_bilstm_ex0.html").read_text(encoding="utf-8")))
""")

md(r"""
**Interpretation.** The word TF-IDF pipeline lowercases and ignores punctuation, so lowercasing and removing `!`/`?` or punctuation cause **zero** prediction change; numeric formatting causes small but systematic changes (`mean |Δ P(fake)| ≈ 0.014`, no flips on these 10 statements). Character-level ELI5 on the LR model surfaces exact substrings including digits and prefixes; character-level ELI5 on the BiLSTM confirms that case/punctuation cues are absent because `tokenize()` lowercases and strips non-word characters. These are **formatting shortcuts**, not veracity signals.
""")

md(r"""
### B3.6 — LIAR metadata importance and label leakage

Permutation importance on `liar_valid.csv` (n=1284, `f1_macro`, 5 repeats) for `liar_text_metadata_pipeline.joblib` (corrected credit priors). Correlated columns are **shuffled together as groups** (speaker, party, subject, 5 credit priors, text) rather than individually. We then repeat with `liar_text_metadata_published_pipeline.joblib`, which uses **published credit-history counts** (`*_n`) instead of leave-one-out corrected priors (`*_prior`) to expose leakage.
""")

code(r"""
perm = pd.read_csv(RESULTS / "metadata" / "grouped_permutation.csv")
display(perm.round(4))
display(Image(filename=str(FIGURES / "metadata_permutation.png")))
print("Raw per-column permutation importance (corrected pipeline):")
display(pd.read_csv(RESULTS / "metadata" / "raw_column_permutation.csv", index_col=0).head(10).round(4))
""")

md(r"""
**Interpretation.** On the **corrected** pipeline (valid macro-F1 **0.643**), shuffling text drops F1 by **0.069**, speaker by **0.022**, subject by **0.016**, credit priors by **0.015**, and party by **0.006**: the model is primarily a text model with a modest speaker boost, consistent with `results/liar_metadata.csv` (text-only 0.616 → text+all corrected metadata 0.656 on test). On the **published-counts** pipeline, validation macro-F1 jumps to **0.720 (+0.077)** and shuffling *only* the five published credit counts destroys **0.215** F1 — those counts include the statement being classified (the label is part of the credit tally), i.e. **label leakage**. We therefore use only the corrected priors for any valid conclusion and report the published pipeline solely as a leakage demonstration.
""")

md(r"""
### B3.7 — Cross-dataset top features and generalization failure

Compare the top-30 word features of `liar_lr_pipeline.joblib` (short political statements) with `articles_lr_pipeline.joblib` (full news articles), and connect the overlap to the cross-dataset F1 collapse in `results/cross_dataset.csv`.
""")

code(r"""
cd = json.loads((RESULTS / "cross_dataset" / "top_feature_overlap.json").read_text(encoding="utf-8"))
print("Top-30 Jaccard overlap:", round(cd["jaccard_top30"], 4))
print("Shared:", cd["shared"])
print("LIAR only:", cd["liar_only"])
print("Articles only:", cd["articles_only"])
display(pd.read_csv(ROOT / "results" / "cross_dataset.csv")[["trained_on", "tested_on", "model", "macro_f1"]])
""")

md(r"""
**Interpretation.** Only **~3%** of the top-30 features overlap (`liar`: political names, `percent`, `says`, function words; `articles`: source names, clickbait/satire markers, full-article collocations). Unsurprisingly, training on articles and testing on LIAR collapses to **macro-F1 0.370** (AUC 0.533, predicting `fake` for 92% of statements), and LIAR → articles reaches **0.588**. The apparent high article accuracy (**0.939**) is driven by domain-specific article artifacts, not transferable misinformation cues.

---

## Summary and reproducibility

| Spec item | Where to find it |
|---|---|
| B1 LIME, 10 statements, 2000 samples, 5 seeds, 500-sample comparison | `results/xai/lime/`, `results/xai/stability/`, `figures/xai/lime_*.png` |
| B3 global weights + categories (word & char) | `results/xai/eli5/global_*.csv`, `global_*.html`, `feature_category_summary.csv` |
| B3 two linear models compared | `results/xai/eli5/cross_model_comparison.json`, `cross_model_summary.csv` |
| B3 local explanations (10 + 2 A6 errors) | `results/xai/eli5/local_explanations.csv`, `local/local_*.html` |
| B3 black-box DistilBERT & BiLSTM + fidelity | `results/xai/eli5/blackbox/blackbox_fidelity.csv`, `blackbox/*.html` |
| B3 char shortcuts + masking | `results/xai/eli5/char_word_fidelity.csv`, `shortcut_masking.csv` |
| B3 metadata importance + leakage | `results/xai/metadata/grouped_permutation.csv` |
| B3 cross-dataset features | `results/xai/cross_dataset/top_feature_overlap.json` |

Run `python src/xai/run_all.py` to regenerate every table, HTML file and figure deterministically (seed 42), or simply run this notebook top-to-bottom. Detailed conclusions are also in `RESULTS_XAI.md`.
""")

NB["cells"] = cells
NB["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}
out = Path(__file__).resolve().parents[2] / "notebooks" / "03_xai.ipynb"
nbf.write(NB, out)
print("Wrote", out, "with", len(cells), "cells")
