"""Figures for the B1/B3 XAI report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from utils import FIGURES, RESULTS


def plot_all():
    plt.rcParams.update(dict(**{"figure.dpi": 110, "axes.grid": True, "font.size": 9}))

    # B1: LIME stability and exact agreement
    stab = pd.read_csv(RESULTS / "stability" / "lime_stability_runs.csv")
    pivot = stab.groupby("n_samples").jaccard_top5.agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(pivot))
    ax.bar(x, pivot["mean"], yerr=[pivot["mean"] - pivot["min"], pivot["max"] - pivot["mean"]],
           capsize=4, color=["#3b6ea5", "#d98c3f"])
    ax.set_xticks(x, [f"{n} samples" for n in pivot.index])
    ax.set_ylabel("Top-5 Jaccard stability (5 seeds × 10 statements)")
    ax.set_ylim(0, 1.05)
    ax.set_title("B1: LIME stability, 2000 vs 500 samples")
    fig.tight_layout(); fig.savefig(FIGURES / "lime_stability.png"); plt.close(fig)

    ov = pd.read_csv(RESULTS / "lime" / "lime_vs_exact_summary.csv")
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(range(len(ov)), ov.jaccard_top5, color="#3b6ea5")
    ax.axhline(ov.jaccard_top5.mean(), color="#c0392b", linestyle="--",
               label=f"mean {ov.jaccard_top5.mean():.2f}")
    ax.set_ylim(0, 1.05); ax.set_xlabel("statement #"); ax.set_ylabel("Top-5 Jaccard")
    ax.set_title("B1: LIME vs exact leave-one-word-out contributions")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "lime_vs_exact.png"); plt.close(fig)

    # B3: global feature categories
    cat = pd.read_csv(RESULTS / "eli5" / "feature_category_summary.csv", index_col=0).fillna(0).drop(columns=["total"], errors="ignore")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    cat.plot(kind="barh", stacked=True, ax=ax,
             color={"veracity / evidential": "#2e8b57", "stylistic / formatting": "#d98c3f",
                    "source / artifact": "#8e6bb8", "topical": "#3b6ea5", "other": "#b0b0b0"})
    ax.set_xlabel("number of top-20 features"); ax.set_ylabel("")
    ax.set_title("B3: Categories of LIAR LR global weights (top 20 per class)")
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "global_feature_categories.png"); plt.close(fig)

    # B3: metadata grouped permutation
    perm = pd.read_csv(RESULTS / "metadata" / "grouped_permutation.csv")
    p = perm[perm.model == "corrected"].sort_values("mean_f1_drop")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.barh(p.group, p.mean_f1_drop, xerr=p.sd, color="#3b6ea5", capsize=3)
    ax.set_xlabel("macro-F1 drop after group-wise shuffling (validation, 5 repeats)")
    ax.set_title("B3: LIAR metadata importance (corrected credit priors)")
    fig.tight_layout(); fig.savefig(FIGURES / "metadata_permutation.png"); plt.close(fig)

    # B3: black-box fidelity
    bb = pd.read_csv(RESULTS / "eli5" / "blackbox" / "blackbox_fidelity.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, (name, g) in enumerate(bb.groupby("model")):
        ax.scatter([i] * len(g), g.mean_KL_divergence, label=name, s=38)
    ax.axhline(0.01, color="#c0392b", linestyle="--", label="reliability threshold KL=0.01")
    ax.set_xticks([0, 1], bb.model.unique()); ax.set_ylabel("mean KL divergence (ELI5 surrogate)")
    ax.set_title("B3: Black-box explanation fidelity (lower is better)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "blackbox_fidelity.png"); plt.close(fig)

    # B3: shortcut masking
    mask = pd.read_csv(RESULTS / "eli5" / "shortcut_masking.csv")
    s = mask.groupby("shortcut").agg(mean_abs_delta=("delta_p_fake", lambda x: x.abs().mean()),
                                     flip_rate=("flipped", "mean")).sort_values("mean_abs_delta")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.barh(s.index, s.mean_abs_delta, color="#d98c3f")
    ax.set_xlabel("mean |Δ P(fake)| after masking shortcut")
    ax.set_title("B3: Surface-cue sensitivity of LIAR TF-IDF + LR")
    fig.tight_layout(); fig.savefig(FIGURES / "shortcut_masking.png"); plt.close(fig)
