from __future__ import annotations

from typing import Iterable, Tuple

import pandas as pd

from .io import logger


from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler

def tfidf_transform(counts: pd.DataFrame) -> Tuple[pd.DataFrame, TfidfTransformer]:
    if TfidfTransformer is None:
        raise ImportError("scikit-learn not installed")
    transformer = TfidfTransformer()
    tfidf = transformer.fit_transform(counts.values)
    features = pd.DataFrame(tfidf.toarray(), index=counts.index, columns=counts.columns)
    return features, transformer


def pca_reduce(data: pd.DataFrame, components: int) -> Tuple[pd.DataFrame, PCA]:
    if PCA is None:
        raise ImportError("scikit-learn not installed")
    # Clamp components to valid range: 1..min(n_samples-1, n_features)
    n_samples, n_features = data.shape
    max_valid = max(1, min(n_features, n_samples - 1 if n_samples > 1 else 1))
    n_comp = int(min(components, max_valid))
    if n_comp < components:
        logger.info(f"Reducing PCA components from {components} to {n_comp} based on data shape {data.shape}")
    model = PCA(n_components=n_comp, random_state=42)
    reduced = model.fit_transform(data.values)
    cols = [f"pca_{i:02d}" for i in range(n_comp)]
    return pd.DataFrame(reduced, index=data.index, columns=cols), model


def standardize(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    if StandardScaler is None:
        raise ImportError("scikit-learn not installed")
    scaler = StandardScaler()
    df.loc[:, columns] = scaler.fit_transform(df.loc[:, columns])
    return df

