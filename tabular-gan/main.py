"""
main.py — CLI entry point for training and generating synthetic tabular data.

Examples:
    # Train on any CSV, target column = 'label', categorical cols specified
    python main.py train \
        --csv data/your_data.csv \
        --target label \
        --discrete col1 col2 col3 \
        --epochs 300 \
        --output outputs/model.pt

    # Generate 500 samples of minority class (class index 1)
    python main.py generate \
        --csv data/your_data.csv \
        --target label \
        --discrete col1 col2 col3 \
        --model outputs/model.pt \
        --n 500 \
        --class_label 1 \
        --output outputs/synthetic.csv

    # Train + evaluate (Wasserstein, TSTR, plots)
    python main.py evaluate \
        --csv data/your_data.csv \
        --target label \
        --discrete col1 col2 col3 \
        --model outputs/model.pt \
        --n 1000
"""

import argparse
import os
import numpy as np
import pandas as pd
import pickle

from src.preprocessor import TabularPreprocessor
from src.trainer import WGANGPTrainer
from src.evaluate import (
    wasserstein_per_feature,
    kl_divergence_per_feature,
    summary_stats_comparison,
    tstr_benchmark,
    plot_distributions,
    plot_training_curves,
)


def load_data(csv_path: str, target_col: str):
    df = pd.read_csv(csv_path)
    print(f"[Data] Loaded {df.shape[0]} rows × {df.shape[1]} cols from {csv_path}")
    print(f"[Data] Class distribution:\n{df[target_col].value_counts()}\n")
    return df


def build_preprocessor_and_encode(df, target_col, discrete_cols):
    feature_df = df.drop(columns=[target_col])
    y = df[target_col].values

    le_target = pickle.dumps(None)  # placeholder
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y.astype(str))

    preprocessor = TabularPreprocessor(discrete_cols=discrete_cols)
    X_encoded = preprocessor.fit_transform(feature_df)

    print(f"[Data] Encoded feature dim: {preprocessor.input_dim}")
    print(f"[Data] Classes: {list(le.classes_)}")
    return X_encoded, y_encoded, preprocessor, le


def cmd_train(args):
    os.makedirs("outputs", exist_ok=True)
    df = load_data(args.csv, args.target)
    discrete_cols = args.discrete or []
    X, y, preprocessor, le = build_preprocessor_and_encode(df, args.target, discrete_cols)

    n_classes = len(np.unique(y))
    trainer = WGANGPTrainer(
        input_dim=preprocessor.input_dim,
        condition_dim=n_classes,
        noise_dim=args.noise_dim,
        lr=args.lr,
        lambda_gp=args.lambda_gp,
        n_critic=args.n_critic,
    )

    trainer.train(X, y, epochs=args.epochs, batch_size=args.batch_size)
    trainer.save(args.output)

    # Save preprocessor + label encoder alongside model
    meta_path = args.output.replace(".pt", "_meta.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump({"preprocessor": preprocessor, "le": le, "discrete_cols": discrete_cols}, f)
    print(f"[Main] Metadata saved → {meta_path}")

    if args.plot_curves:
        plot_training_curves(
            trainer.g_losses, trainer.c_losses, trainer.w_distances,
            save_path="outputs/training_curves.png"
        )


def cmd_generate(args):
    meta_path = args.model.replace(".pt", "_meta.pkl")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    preprocessor = meta["preprocessor"]
    le = meta["le"]
    discrete_cols = meta["discrete_cols"]

    df = load_data(args.csv, args.target)
    feature_df = df.drop(columns=[args.target])
    n_classes = len(le.classes_)

    trainer = WGANGPTrainer(
        input_dim=preprocessor.input_dim,
        condition_dim=n_classes,
    )
    trainer.load(args.model)

    print(f"\n[Generate] Generating {args.n} samples for class '{le.classes_[args.class_label]}'...")
    fake_encoded = trainer.generate(args.n, args.class_label)
    fake_df = preprocessor.inverse_transform(fake_encoded)
    fake_df[args.target] = le.classes_[args.class_label]

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    fake_df.to_csv(args.output, index=False)
    print(f"[Generate] Saved {args.n} synthetic rows → {args.output}")
    print(fake_df.head())


def cmd_evaluate(args):
    meta_path = args.model.replace(".pt", "_meta.pkl")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    preprocessor = meta["preprocessor"]
    le = meta["le"]
    discrete_cols = meta["discrete_cols"]

    df = load_data(args.csv, args.target)
    n_classes = len(le.classes_)

    trainer = WGANGPTrainer(input_dim=preprocessor.input_dim, condition_dim=n_classes)
    trainer.load(args.model)

    # Generate synthetic data (balanced across all classes)
    synth_parts = []
    for class_idx in range(n_classes):
        fake_encoded = trainer.generate(args.n // n_classes, class_idx)
        fake_df = preprocessor.inverse_transform(fake_encoded)
        fake_df[args.target] = le.classes_[class_idx]
        synth_parts.append(fake_df)
    synthetic_df = pd.concat(synth_parts, ignore_index=True)

    print("\n── Wasserstein Distance (Numerical Features, lower=better) ──")
    w_scores = wasserstein_per_feature(df, synthetic_df, preprocessor.numerical_cols)
    print(w_scores.to_string())

    if discrete_cols:
        print("\n── KL Divergence (Categorical Features, lower=better) ──")
        kl_scores = kl_divergence_per_feature(df, synthetic_df, discrete_cols)
        print(kl_scores.to_string())

    print("\n── Summary Stats Comparison ──")
    if preprocessor.numerical_cols:
        stats = summary_stats_comparison(df, synthetic_df, preprocessor.numerical_cols)
        print(stats.to_string())

    print("\n── TSTR Benchmark ──")
    tstr_benchmark(df, synthetic_df, target_col=args.target)

    print("\n── Distribution Plots ──")
    plot_distributions(
        df, synthetic_df,
        numerical_cols=preprocessor.numerical_cols,
        categorical_cols=discrete_cols,
        save_path="outputs/distributions.png"
    )


def main():
    parser = argparse.ArgumentParser(description="Conditional Tabular WGAN-GP")
    sub = parser.add_subparsers(dest="command")

    # ── train ──────────────────────────────────────────────────────────────────
    p_train = sub.add_parser("train")
    p_train.add_argument("--csv", required=True)
    p_train.add_argument("--target", required=True, help="Target column name")
    p_train.add_argument("--discrete", nargs="*", default=[], help="Categorical column names")
    p_train.add_argument("--epochs", type=int, default=300)
    p_train.add_argument("--batch_size", type=int, default=256)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--noise_dim", type=int, default=128)
    p_train.add_argument("--lambda_gp", type=float, default=10.0)
    p_train.add_argument("--n_critic", type=int, default=5)
    p_train.add_argument("--output", default="outputs/model.pt")
    p_train.add_argument("--plot_curves", action="store_true")

    # ── generate ───────────────────────────────────────────────────────────────
    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--csv", required=True)
    p_gen.add_argument("--target", required=True)
    p_gen.add_argument("--discrete", nargs="*", default=[])
    p_gen.add_argument("--model", default="outputs/model.pt")
    p_gen.add_argument("--n", type=int, default=500)
    p_gen.add_argument("--class_label", type=int, default=1, help="Class index to generate (check class list printed at load)")
    p_gen.add_argument("--output", default="outputs/synthetic.csv")

    # ── evaluate ───────────────────────────────────────────────────────────────
    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--csv", required=True)
    p_eval.add_argument("--target", required=True)
    p_eval.add_argument("--discrete", nargs="*", default=[])
    p_eval.add_argument("--model", default="outputs/model.pt")
    p_eval.add_argument("--n", type=int, default=1000)

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
