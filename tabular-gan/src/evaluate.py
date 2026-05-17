"""
evaluate.py — Synthetic data quality evaluation.

Three evaluation strategies:
  1. Statistical  — Wasserstein distance + KL divergence per feature
  2. Classifier   — Train on Synthetic, Test on Real (TSTR)
  3. Visual       — Per-feature distribution plots (real vs synthetic)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance, entropy
from scipy.special import kl_div
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder


# ──────────────────────────────────────────────────────────────────────────────
# 1. Statistical Similarity
# ──────────────────────────────────────────────────────────────────────────────

def wasserstein_per_feature(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    numerical_cols: list,
) -> pd.Series:
    """
    Wasserstein distance per numerical feature.
    Lower = synthetic data closer to real distribution.
    """
    scores = {}
    for col in numerical_cols:
        scores[col] = wasserstein_distance(
            real_df[col].dropna().values,
            synthetic_df[col].dropna().values,
        )
    return pd.Series(scores).sort_values()


def kl_divergence_per_feature(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    categorical_cols: list,
) -> pd.Series:
    """
    KL divergence per categorical feature.
    Compares class frequency distributions.
    Lower = more similar distributions.
    """
    scores = {}
    for col in categorical_cols:
        all_cats = set(real_df[col].unique()) | set(synthetic_df[col].unique())
        real_freq = real_df[col].value_counts(normalize=True).reindex(all_cats, fill_value=1e-10)
        syn_freq = synthetic_df[col].value_counts(normalize=True).reindex(all_cats, fill_value=1e-10)
        scores[col] = float(np.sum(kl_div(real_freq.values, syn_freq.values)))
    return pd.Series(scores).sort_values()


def summary_stats_comparison(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    numerical_cols: list,
) -> pd.DataFrame:
    """Side-by-side mean/std/min/max for numerical features."""
    real_stats = real_df[numerical_cols].describe().T[["mean", "std", "min", "max"]]
    syn_stats = synthetic_df[numerical_cols].describe().T[["mean", "std", "min", "max"]]
    real_stats.columns = [f"real_{c}" for c in real_stats.columns]
    syn_stats.columns = [f"syn_{c}" for c in syn_stats.columns]
    return pd.concat([real_stats, syn_stats], axis=1)


# ──────────────────────────────────────────────────────────────────────────────
# 2. TSTR — Train on Synthetic, Test on Real
# ──────────────────────────────────────────────────────────────────────────────

def tstr_benchmark(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train on Synthetic, Test on Real (TSTR).
    Also runs Train on Real, Test on Real (TRTR) as baseline.

    Returns dict with classification reports and AUC for both.
    """
    feature_cols = [c for c in real_df.columns if c != target_col]

    def encode_and_split(df, test_df=None):
        X = pd.get_dummies(df[feature_cols])
        le = LabelEncoder()
        y = le.fit_transform(df[target_col].astype(str))
        if test_df is not None:
            X_test = pd.get_dummies(test_df[feature_cols]).reindex(columns=X.columns, fill_value=0)
            y_test = le.transform(test_df[target_col].astype(str))
            return X, y, X_test, y_test
        return train_test_split(X, y, test_size=test_size, random_state=random_state)

    real_train, real_test_X, real_train_y, real_test_y = encode_and_split(real_df)

    # TRTR baseline
    clf_real = RandomForestClassifier(n_estimators=100, random_state=random_state)
    clf_real.fit(real_train, real_train_y)
    trtr_pred = clf_real.predict(real_test_X)
    trtr_prob = clf_real.predict_proba(real_test_X)

    # TSTR
    syn_X, syn_y, real_test_X_aligned, real_test_y = encode_and_split(synthetic_df, real_df.iloc[real_test_X.index if hasattr(real_test_X, 'index') else :])
    # Simpler alignment approach
    syn_X_enc = pd.get_dummies(synthetic_df[feature_cols])
    syn_y_enc = LabelEncoder().fit(real_df[target_col].astype(str)).transform(synthetic_df[target_col].astype(str))
    real_X_enc = pd.get_dummies(real_df[feature_cols])
    syn_X_enc = syn_X_enc.reindex(columns=real_X_enc.columns, fill_value=0)

    _, real_test_X2, _, real_test_y2 = train_test_split(
        real_X_enc, LabelEncoder().fit_transform(real_df[target_col].astype(str)),
        test_size=test_size, random_state=random_state
    )

    clf_syn = RandomForestClassifier(n_estimators=100, random_state=random_state)
    clf_syn.fit(syn_X_enc, syn_y_enc)
    tstr_pred = clf_syn.predict(real_test_X2)

    results = {
        "TRTR (baseline)": classification_report(real_test_y, trtr_pred, output_dict=True),
        "TSTR (synthetic)": classification_report(real_test_y2, tstr_pred, output_dict=True),
    }
    print("\n── TRTR (Train Real / Test Real) — Baseline ──")
    print(classification_report(real_test_y, trtr_pred))
    print("── TSTR (Train Synthetic / Test Real) ──")
    print(classification_report(real_test_y2, tstr_pred))
    return results


# ──────────────────────────────────────────────────────────────────────────────
# 3. Visual Distribution Plots
# ──────────────────────────────────────────────────────────────────────────────

def plot_distributions(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    numerical_cols: list,
    categorical_cols: list,
    save_path: str = None,
    max_cols: int = 4,
):
    """
    Plot real vs synthetic distributions for all features.
    Numerical → KDE overlay, Categorical → bar chart.
    """
    all_cols = numerical_cols + categorical_cols
    n = len(all_cols)
    ncols = min(max_cols, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(all_cols):
        ax = axes[i]
        if col in numerical_cols:
            real_df[col].dropna().plot.kde(ax=ax, label="Real", color="#2563eb", linewidth=2)
            synthetic_df[col].dropna().plot.kde(ax=ax, label="Synthetic", color="#dc2626",
                                                linewidth=2, linestyle="--")
        else:
            cats = sorted(set(real_df[col].unique()) | set(synthetic_df[col].unique()))
            x = np.arange(len(cats))
            real_freq = real_df[col].value_counts(normalize=True).reindex(cats, fill_value=0)
            syn_freq = synthetic_df[col].value_counts(normalize=True).reindex(cats, fill_value=0)
            ax.bar(x - 0.2, real_freq.values, 0.4, label="Real", color="#2563eb", alpha=0.8)
            ax.bar(x + 0.2, syn_freq.values, 0.4, label="Synthetic", color="#dc2626", alpha=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)

        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Real vs Synthetic Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"[Evaluate] Plot saved → {save_path}")
    plt.show()


def plot_training_curves(g_losses: list, c_losses: list, w_distances: list, save_path: str = None):
    """Plot Generator loss, Critic loss, and Wasserstein distance over epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(g_losses, color="#2563eb", linewidth=1.5)
    axes[0].set_title("Generator Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")

    axes[1].plot(c_losses, color="#dc2626", linewidth=1.5)
    axes[1].set_title("Critic Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")

    axes[2].plot(w_distances, color="#16a34a", linewidth=1.5)
    axes[2].set_title("Wasserstein Distance ↓ = better", fontweight="bold")
    axes[2].set_xlabel("Epoch")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"[Evaluate] Training curves saved → {save_path}")
    plt.show()
