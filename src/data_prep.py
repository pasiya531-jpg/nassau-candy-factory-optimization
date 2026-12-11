"""
data_prep.py - Step 5: load, check, clean and prepare the dataset.
Run:  python src/data_prep.py
The raw file is NEVER changed. Dates and values are used exactly as supplied.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from config import *

EXPECTED_COLUMNS = ["Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode", "Customer ID",
    "Country/Region", "City", "State/Province", "Postal Code", "Division", "Region", "Product ID",
    "Product Name", "Sales", "Units", "Gross Profit", "Cost"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two lat/lon points."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_and_clean():
    df = pd.read_csv(RAW_FILE)
    report = {}
    report["rows_raw"] = len(df)
    report["missing_columns"] = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    report["missing_values"] = int(df.isna().sum().sum())
    report["duplicate_rows"] = int(df.duplicated().sum())
    report["duplicate_row_ids"] = int(df["Row ID"].duplicated().sum())

    # Dates are dd-mm-yyyy in this file
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")
    df["Lead Time"] = (df["Ship Date"] - df["Order Date"]).dt.days
    report["negative_lead_times"] = int((df["Lead Time"] < 0).sum())
    report["profit_equals_sales_minus_cost"] = bool(
        np.allclose(df["Sales"] - df["Cost"], df["Gross Profit"], atol=0.01))

    # Factory from the OFFICIAL product-factory table (not a dataset column)
    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY)
    report["products_without_factory"] = int(df["Factory"].isna().sum())

    # Extra helper columns
    df["Order Year"] = df["Order Date"].dt.year
    df["Order Month"] = df["Order Date"].dt.month
    df["Profit Margin %"] = df["Gross Profit"] / df["Sales"] * 100

    # Approximate distance factory -> customer state (assumption, see config.py)
    df["Cust Lat"] = df["State/Province"].map(lambda s: STATE_CENTRES[s][0])
    df["Cust Lon"] = df["State/Province"].map(lambda s: STATE_CENTRES[s][1])
    df["Distance km"] = [
        haversine_km(FACTORIES[f][0], FACTORIES[f][1], la, lo)
        for f, la, lo in zip(df["Factory"], df["Cust Lat"], df["Cust Lon"])]

    # Outliers: IQR rule, only REPORTED (we do not delete rows - see paper)
    for col in ["Lead Time", "Sales", "Units", "Gross Profit"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        report[f"outliers_{col}"] = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    return df, report


def make_eda_charts(df):
    sns.set_theme(style="whitegrid")
    CHART_DIR.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 4)); sns.histplot(df["Lead Time"], bins=40, color="#1f6feb")
    plt.title("Distribution of Lead Time (days, as given in dataset)"); plt.xlabel("Lead time (days)")
    plt.tight_layout(); plt.savefig(CHART_DIR / "01_lead_time_distribution.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 4)); sns.boxplot(data=df, x="Ship Mode", y="Lead Time",
        order=["Same Day", "First Class", "Second Class", "Standard Class"], color="#8ab4f8")
    plt.title("Lead time by Ship Mode"); plt.tight_layout()
    plt.savefig(CHART_DIR / "02_leadtime_by_shipmode.png", dpi=130); plt.close()

    plt.figure(figsize=(7, 4)); df.groupby("Region")["Lead Time"].mean().sort_values().plot.barh(color="#1f6feb")
    plt.title("Average lead time by Region"); plt.xlabel("days"); plt.tight_layout()
    plt.savefig(CHART_DIR / "03_leadtime_by_region.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 5)); df.groupby("Factory")["Lead Time"].mean().sort_values().plot.barh(color="#2da44e")
    plt.title("Average lead time by Factory (via official product mapping)"); plt.xlabel("days")
    plt.tight_layout(); plt.savefig(CHART_DIR / "04_leadtime_by_factory.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 4)); df.groupby(df["Order Date"].dt.to_period("Q"))["Lead Time"].mean().plot(marker="o")
    plt.title("Average lead time by order quarter"); plt.ylabel("days"); plt.xlabel("")
    plt.tight_layout(); plt.savefig(CHART_DIR / "05_leadtime_by_order_quarter.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 5)); df.groupby("Product Name")["Gross Profit"].sum().sort_values().plot.barh(color="#bf8700")
    plt.title("Total Gross Profit by Product"); plt.tight_layout()
    plt.savefig(CHART_DIR / "06_profit_by_product.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 4)); df["Ship Mode"].value_counts().plot.bar(color="#8250df")
    plt.title("Orders by Ship Mode"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(CHART_DIR / "07_orders_by_shipmode.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 4)); sns.scatterplot(data=df.sample(3000, random_state=1), x="Distance km", y="Lead Time", alpha=.3)
    plt.title("Approx. distance vs lead time (sample of 3000)"); plt.tight_layout()
    plt.savefig(CHART_DIR / "08_distance_vs_leadtime.png", dpi=130); plt.close()


if __name__ == "__main__":
    df, report = load_and_clean()
    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    make_eda_charts(df)
    print("=== DATA QUALITY REPORT ===")
    for k, v in report.items():
        print(f"{k}: {v}")
    print("\nLead time summary (days):\n", df["Lead Time"].describe().round(1))
    print("\nCorrelation: distance vs lead time =", round(df["Distance km"].corr(df["Lead Time"]), 4))
    print("Saved:", CLEAN_FILE)
