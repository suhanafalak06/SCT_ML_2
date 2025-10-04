import os

import numpy as np
from src.cluster import load_mall_data, preprocess, run_kmeans


def test_load_generated():
    df = load_mall_data(None)
    assert not df.empty


def test_preprocess_and_kmeans(tmp_path):
    # write a tiny CSV and ensure pipeline runs
    p = tmp_path / 'mall.csv'
    p.write_text('CustomerID,Gender,Age,Annual_Income_k$,Spending_Score\n1,Male,25,40,60\n2,Female,30,50,70\n')
    df = load_mall_data(str(p))
    X, feats = preprocess(df)
    assert X.shape[0] == df.shape[0]
    km = run_kmeans(X, k=2)
    assert hasattr(km, 'labels_')
