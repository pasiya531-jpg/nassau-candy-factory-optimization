"""
clustering.py - Step 7a: group routes (Factory -> Region) by performance (NumPy KMeans).
Run:  python src\\clustering.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from mini_ml import kmeans


def route_table(df):
    return df.groupby(["Factory", "Region"]).agg(
        Orders=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean"),
        Lead_Time_Std=("Lead Time", "std"), Avg_Distance_km=("Distance km", "mean"),
        Total_Profit=("Gross Profit", "sum")).reset_index()


def cluster_routes(df, k=3):
    t = route_table(df)
    cols = ["Avg_Lead_Time", "Lead_Time_Std", "Avg_Distance_km", "Orders"]
    X = t[cols].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)                       # normalise
    labels = kmeans(X, k, n_init=10, seed=RANDOM_STATE)
    t["Cluster"] = labels
    # number clusters by total orders (largest first) so the names are stable
    order = t.groupby("Cluster")["Orders"].sum().sort_values(ascending=False).index.tolist()
    t["Cluster"] = t["Cluster"].map({c: i for i, c in enumerate(order)})
    t["Cluster Name"] = "Cluster " + t["Cluster"].astype(str)
    return t


def slow_routes(route_df, min_orders=30):
    ok = route_df[route_df["Orders"] >= min_orders]
    return ok[ok["Avg_Lead_Time"] >= ok["Avg_Lead_Time"].quantile(0.75)].sort_values("Avg_Lead_Time", ascending=False)


def congested_combos(df, min_orders=30):
    t = df.groupby(["Region", "Product Name"]).agg(Orders=("Row ID", "count"), Avg_Lead_Time=("Lead Time", "mean")).reset_index()
    t = t[t["Orders"] >= min_orders]
    return t[(t["Orders"] >= t["Orders"].quantile(0.75)) & (t["Avg_Lead_Time"] > df["Lead Time"].mean())].sort_values("Avg_Lead_Time", ascending=False)


if __name__ == "__main__":
    df = pd.read_csv(CLEAN_FILE)
    rt = cluster_routes(df)
    rt.round(2).to_csv(RESULT_DIR / "route_clusters.csv", index=False)
    slow, cong = slow_routes(rt), congested_combos(df)
    slow.round(2).to_csv(RESULT_DIR / "slow_routes.csv", index=False)
    cong.round(2).to_csv(RESULT_DIR / "congested_combos.csv", index=False)
    summary = rt.groupby("Cluster Name").agg(Routes=("Orders", "count"), Orders=("Orders", "sum"),
        Avg_Lead_Time=("Avg_Lead_Time", "mean"), Avg_Distance_km=("Avg_Distance_km", "mean")).round(1)
    summary.to_csv(RESULT_DIR / "cluster_summary.csv")
    print(summary, "\n")
    print(rt.sort_values("Avg_Lead_Time", ascending=False).round(1).to_string(index=False))
    print("\nSlow routes:\n", slow.round(1).to_string(index=False))
    print("\nCongested region-product combos:\n", cong.round(1).to_string(index=False))
    plt.figure(figsize=(8, 5))
    for n, g in rt.groupby("Cluster Name"):
        plt.scatter(g["Avg_Distance_km"], g["Avg_Lead_Time"], s=g["Orders"] / 4, label=n, alpha=.7)
    plt.xlabel("Average distance (km, approx.)"); plt.ylabel("Average lead time (days)")
    plt.title("Route clusters (bubble size = orders)"); plt.legend(); plt.tight_layout()
    plt.savefig(CHART_DIR / "09_route_clusters.png", dpi=130)
