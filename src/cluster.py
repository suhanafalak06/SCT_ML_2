import os
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def load_mall_data(path: Optional[str] = None) -> pd.DataFrame:
    """Load mall customer dataset. If path is None or file missing, generate a small synthetic dataset."""
    if path and os.path.exists(path):
        df = pd.read_csv(path)
    else:
        # generate small synthetic dataset
        rng = np.random.RandomState(42)
        n = 200
        ages = rng.randint(18, 70, size=n)
        income = rng.normal(loc=60, scale=25, size=n).clip(15, 150)
        score = rng.randint(1, 100, size=n)
        gender = rng.choice(['Male', 'Female'], size=n)
        df = pd.DataFrame({
            'CustomerID': np.arange(1, n + 1),
            'Gender': gender,
            'Age': ages,
            'Annual_Income_k$': income,
            'Spending_Score': score,
        })
    return df


def preprocess(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """Select numeric features and scale them. Returns (X_scaled, features_df)."""
    # Try common column names
    col_map = {
        'age': ['Age', 'age'],
        'income': ['Annual_Income_(k$)', 'Annual_Income_k$', 'Income', 'annual_income'],
        'score': ['Spending_Score', 'Spending Score', 'Score', 'spending_score'],
    }
    cols = []
    for key in ['age', 'income', 'score']:
        for name in col_map[key]:
            if name in df.columns:
                cols.append(name)
                break
    # Fallback: take numeric columns except CustomerID
    if len(cols) < 2:
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric = [c for c in numeric if c.lower() != 'customerid']
        cols = numeric[:3]
    features = df[cols].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)
    return X, features


def run_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> KMeans:
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    km.fit(X)
    return km


def plot_clusters(features: pd.DataFrame, labels: np.ndarray, k: int, out_path: Optional[str] = None) -> None:
    sns.set(style='whitegrid')
    plt.figure(figsize=(8, 6))
    if features.shape[1] >= 2:
        x_col = features.columns[0]
        y_col = features.columns[1]
        sns.scatterplot(x=features[x_col], y=features[y_col], hue=labels, palette='tab10')
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f'K={k} clusters')
    else:
        plt.hist(labels, bins=k)
        plt.title('Cluster membership')
    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path)
    else:
        plt.show()


def choose_k_elbow(X: np.ndarray, k_max: int = 10) -> Tuple[list, list]:
    inertias = []
    ks = list(range(1, k_max + 1))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=0, n_init=5)
        km.fit(X)
        inertias.append(km.inertia_)
    return ks, inertias


if __name__ == '__main__':
    df = load_mall_data(None)
    X, feats = preprocess(df)
    ks, inertias = choose_k_elbow(X, k_max=8)
    print('Elbow inertias:', list(zip(ks, inertias)) )
    km = run_kmeans(X, k=5)
    plot_clusters(feats, km.labels_, 5, out_path='results/demo_clusters.png')
