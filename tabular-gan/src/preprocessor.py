"""
preprocessor.py — Mixed tabular data encoder/decoder.

Numerical  → MinMaxScaler → [-1, 1]   (matches Generator Tanh output)
Categorical → LabelEncode → One-hot   (decoded via argmax after generation)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder


class TabularPreprocessor:
    """
    Fits on a DataFrame and transforms to a flat float32 numpy array.
    Stores all state needed to inverse_transform generated samples.

    Args:
        discrete_cols: list of column names that are categorical.
                       Everything else is treated as numerical.
    """

    def __init__(self, discrete_cols: list):
        self.discrete_cols = discrete_cols
        self.numerical_cols: list = []
        self.scaler = MinMaxScaler(feature_range=(-1, 1))
        self.label_encoders: dict = {}
        self.cat_dims: dict = {}     # col → n_unique_categories
        self.col_order: list = []    # original column order
        self.input_dim: int = 0      # total encoded width

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on df and return encoded float32 array."""
        self.col_order = list(df.columns)
        self.numerical_cols = [c for c in df.columns if c not in self.discrete_cols]
        data_parts = []

        # ── Numerical ──────────────────────────────────────────────────────────
        if self.numerical_cols:
            num_data = self.scaler.fit_transform(
                df[self.numerical_cols].values.astype(np.float32)
            )
            data_parts.append(num_data)

        # ── Categorical → one-hot ──────────────────────────────────────────────
        for col in self.discrete_cols:
            le = LabelEncoder()
            encoded = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            n_cats = len(le.classes_)
            self.cat_dims[col] = n_cats
            onehot = np.eye(n_cats, dtype=np.float32)[encoded]
            data_parts.append(onehot)

        self.input_dim = len(self.numerical_cols) + sum(
            self.cat_dims[c] for c in self.discrete_cols
        )
        return np.hstack(data_parts).astype(np.float32)

    def inverse_transform(self, data: np.ndarray) -> pd.DataFrame:
        """Decode a generated array back into a human-readable DataFrame."""
        result = {}
        idx = 0

        # ── Numerical ──────────────────────────────────────────────────────────
        if self.numerical_cols:
            n = len(self.numerical_cols)
            num_part = self.scaler.inverse_transform(data[:, idx: idx + n])
            for i, col in enumerate(self.numerical_cols):
                result[col] = num_part[:, i]
            idx += n

        # ── Categorical (argmax over one-hot block) ────────────────────────────
        for col in self.discrete_cols:
            n_cats = self.cat_dims[col]
            onehot_part = data[:, idx: idx + n_cats]
            encoded = np.argmax(onehot_part, axis=1)
            result[col] = self.label_encoders[col].inverse_transform(encoded)
            idx += n_cats

        return pd.DataFrame(result)[self.col_order]
