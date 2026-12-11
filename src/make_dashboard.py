"""
make_dashboard.py - Step 8: build dashboard.html (a single file, opens in any browser, no server needed).
Run:  python src\\make_dashboard.py      then double-click dashboard.html in the project folder.
All numbers inside come from the project's own results; nothing is typed in by hand except the limitation notes.
"""
import json
import pandas as pd
from config import *
from simulation import load_assets, build_scenarios, route_risk

df, model, info = load_assets()
scen = build_scenarios(df, model)
agg = (scen.groupby(["Product Name", "Region", "Ship Mode", "Test Factory"])
       .agg(n=("Row ID", "count"), sales=("Sales", "sum"), gp=("Gross Profit", "sum"),
            pred=("Pred Lead Time", "sum"), dist=("Distance km", "sum")).reset_index().round(4))
mr = pd.read_csv(RESULT_DIR / "model_results.csv")
data = {
    "agg": agg.values.tolist(),
    "pf": PRODUCT_FACTORY,
    "products": sorted(df["Product Name"].unique()),
    "regions": sorted(df["Region"].unique()),
    "modes": ["Same Day", "First Class", "Second Class", "Standard Class"],
    "risk": {f"{f}|{r}": float(v) for (f, r), v in route_risk(df).items()},
    "info": {"best_model": info["best_model"], "test_rmse": info["test_rmse"], "test_mae": info["test_mae"], "test_r2": info["test_r2"]},
    "naive_rmse": float(df["Lead Time"].std()),
    "default_freight": DEFAULT_FREIGHT_PCT_PER_1000KM,
    "model_results": mr[["Feature set", "Model", "RMSE", "MAE", "R2", "CV RMSE (5-fold)"]].values.tolist(),
    "stats": pd.read_csv(RESULT_DIR / "stat_tests.csv").astype(str).values.tolist(),
    "clusters": pd.read_csv(RESULT_DIR / "cluster_summary.csv").astype(str).values.tolist(),
    "limits": [
        "Lead time = Ship Date - Order Date exactly as supplied. Values are 904-1,642 days (not realistic shipping time) and Order ID years do not match Order Date years. Data was used unchanged; read results as relative comparisons.",
        "The dataset has no origin-factory column. Factory comes from the official product table, so each product has exactly one factory.",
        "With the official features the models score R2 close to 0 (no better than guessing the average). Order year/month explain far more but are not an official feature.",
        "Customer coordinates, freight cost, factory cost, capacity and product eligibility are NOT in the data. Distances use approximate state/province centres; profit effects use an adjustable freight assumption.",
        "Five products have only 3-6 rows each, so their results are very weak.",
        "KPI formulas are proposed definitions, not official ones. All improvements shown are simulated, not achieved.",
    ],
}
html = (BASE_DIR / "src" / "dashboard_template.html").read_text(encoding="utf-8")
html = html.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
out = BASE_DIR / "dashboard.html"
out.write_text(html, encoding="utf-8")
print("Saved", out, f"({out.stat().st_size / 1024:.0f} KB)")
