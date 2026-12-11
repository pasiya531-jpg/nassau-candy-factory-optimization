"""stats_tests.py - Are lead-time differences between groups real? (Kruskal-Wallis, NumPy version)
Run:  python src\\stats_tests.py"""
import pandas as pd
from config import *
from mini_ml import kruskal

df = pd.read_csv(CLEAN_FILE)
rows = []
for col in ["Factory", "Region", "Ship Mode", "Product Name", "Order Year"]:
    groups = [g["Lead Time"].to_numpy(dtype=float) for _, g in df.groupby(col) if len(g) >= 10]
    h, p = kruskal(groups)
    means = df.groupby(col)["Lead Time"].mean()
    rows.append({"Grouping": col, "Kruskal-Wallis H": round(h, 2), "p-value": round(p, 4),
                 "Lowest group mean (days)": round(means.min(), 1), "Highest group mean (days)": round(means.max(), 1)})
res = pd.DataFrame(rows)
res.to_csv(RESULT_DIR / "stat_tests.csv", index=False)
print(res.to_string(index=False))
