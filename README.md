# SCT_KMeans_Task02

Mall Customer K-Means clustering project

This repository provides a small Python project that performs K-Means clustering on the Mall Customer Dataset (or a generated synthetic dataset if the CSV is not provided). It includes:

- `src/cluster.py`: clustering logic and utilities
- `scripts/run_clustering.py`: CLI to run clustering and produce a plot
- `data/mall_customers.csv`: example CSV (small synthetic sample)
- `requirements.txt`: dependencies
- `tests/test_cluster.py`: basic unit tests

How to run

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the example script (it will use `data/mall_customers.csv` if present):

```powershell
python scripts\run_clustering.py --k 5 --input data\mall_customers.csv --out results\clusters.png
```

3. Run tests:

```powershell
pip install -r requirements.txt
python -m pytest -q
```

Notes

- If you have the real Mall Customer Dataset, replace `data/mall_customers.csv` with it. The expected columns are: `CustomerID, Gender, Age, Annual_Income_(k$), Spending_Score_(1-100)` or common variants. The script attempts to detect common column names.
- This is a small educational implementation suitable for the internship task.
