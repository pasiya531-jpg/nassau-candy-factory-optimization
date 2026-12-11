"""
simulation.py - Step 7b/7c: what-if factory reassignment + recommendation ranking.
ALL numbers produced here are SIMULATED estimates, not achieved savings.
"""
import json
import numpy as np
import pandas as pd
from config import *
from data_prep import haversine_km
from mini_ml import Prep, LinearReg


class SavedModel:
    """Linear model rebuilt from models/model_info.json (no scikit-learn / joblib needed)."""
    def __init__(self, info):
        self.prep = Prep(info["cat"], info["num"])
        self.prep.cats, self.prep.mean, self.prep.std = info["cats"], info["mean"], info["std"]
        self.lin = LinearReg()
        self.lin.xm, self.lin.ym, self.lin.coef = np.array(info["xm"]), info["ym"], np.array(info["coef"])

    def predict(self, df):
        return self.lin.predict(self.prep.transform(df))


def load_assets():
    df = pd.read_csv(CLEAN_FILE)
    info = json.load(open(MODEL_DIR / "model_info.json"))
    return df, SavedModel(info), info


def build_scenarios(df, model):
    """For every order, predict lead time if it were made at each of the 5 factories."""
    base = df[["Row ID", "Product Name", "Region", "Ship Mode", "State/Province", "Sales", "Gross Profit",
               "Factory", "Cust Lat", "Cust Lon", "Lead Time"]].rename(columns={"Factory": "Current Factory"})
    parts = []
    for fac, (la, lo) in FACTORIES.items():
        tmp = base.copy()
        tmp["Test Factory"] = fac
        tmp["Distance km"] = haversine_km(la, lo, tmp["Cust Lat"], tmp["Cust Lon"])
        tmp["Factory"] = fac
        tmp["Pred Lead Time"] = model.predict(tmp[["Factory", "Region", "Ship Mode", "Distance km"]])
        parts.append(tmp.drop(columns=["Factory"]))
    return pd.concat(parts, ignore_index=True)


def route_risk(df):
    """Risk of a route = historical spread (std) of lead time on Factory -> Region (actual data)."""
    return df.groupby(["Factory", "Region"])["Lead Time"].std().to_dict()


def build_candidates(scen, df, freight_pct_per_1000km=DEFAULT_FREIGHT_PCT_PER_1000KM, min_orders=30):
    """One row per (Product, Region, Ship Mode-group, Alternative Factory) candidate. Aggregates the order rows."""
    risk = route_risk(df)
    cur = scen[scen["Current Factory"] == scen["Test Factory"]]
    alt = scen[scen["Current Factory"] != scen["Test Factory"]]
    keys = ["Product Name", "Region"]
    c = cur.groupby(keys).agg(Orders=("Row ID", "count"), Sales=("Sales", "sum"), Profit=("Gross Profit", "sum"),
                               Cur_Lead=("Pred Lead Time", "mean"), Cur_Dist=("Distance km", "mean"),
                               Current_Factory=("Current Factory", "first")).reset_index()
    a = alt.groupby(keys + ["Test Factory"]).agg(Alt_Lead=("Pred Lead Time", "mean"),
                                                 Alt_Dist=("Distance km", "mean")).reset_index()
    out = a.merge(c, on=keys)
    out["Lead_Gain_Days"] = out["Cur_Lead"] - out["Alt_Lead"]
    out["Lead_Time_Reduction_%"] = out["Lead_Gain_Days"] / out["Cur_Lead"] * 100
    out["Distance_Change_km"] = out["Alt_Dist"] - out["Cur_Dist"]
    # PROPOSED sensitivity assumption: extra freight = k% of Sales per extra 1000 km
    out["Profit_Change"] = -(freight_pct_per_1000km / 100) * out["Sales"] * out["Distance_Change_km"] / 1000
    out["Profit_Change_%"] = out["Profit_Change"] / out["Profit"] * 100
    out["Risk_Current"] = [risk[(f, r)] for f, r in zip(out["Current_Factory"], out["Region"])]
    out["Risk_Alt"] = [risk[(f, r)] for f, r in zip(out["Test Factory"], out["Region"])]
    out["Risk_Reduction"] = out["Risk_Current"] - out["Risk_Alt"]
    return out.rename(columns={"Test Factory": "Alt_Factory"})


def add_confidence(cands, info, naive_rmse, min_orders=30):
    """Scenario Confidence Score (0-100) - PROPOSED definition:
       50% data support (orders in this product-region / 30, max 1) + 50% model skill (1 - model RMSE / naive RMSE, min 0)."""
    skill = max(0.0, 1 - info["test_rmse"] / naive_rmse)
    cands["Model_MAE"] = info["test_mae"]
    cands["Confidence_Score"] = 100 * (0.5 * np.minimum(1, cands["Orders"] / min_orders) + 0.5 * skill)
    return cands


def _minmax(s):
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


def rank_candidates(cands, speed_weight=0.5):
    """Transparent ranking. speed_weight: 1 = only speed, 0 = only profit.
       score = 0.7 * (w * speed + (1-w) * profit) + 0.3 * risk   (each part scaled 0-1)."""
    c = cands.copy()
    c["Speed_part"] = _minmax(c["Lead_Time_Reduction_%"])
    c["Profit_part"] = _minmax(c["Profit_Change_%"])
    c["Risk_part"] = _minmax(c["Risk_Reduction"])
    c["Score"] = 0.7 * (speed_weight * c["Speed_part"] + (1 - speed_weight) * c["Profit_part"]) + 0.3 * c["Risk_part"]
    c["Warnings"] = c.apply(_warnings, axis=1)
    c["Risk_Level"] = c["Warnings"].apply(lambda w: "High" if len(w) >= 3 else ("Medium" if len(w) >= 1 else "Low"))
    c["Why"] = c.apply(_explain, axis=1)
    return c.sort_values("Score", ascending=False).reset_index(drop=True)


def _warnings(r):
    w = []
    if r["Profit_Change_%"] < -2:
        w.append("Profit falls by more than 2% (under freight assumption)")
    if r["Distance_Change_km"] > 500:
        w.append("Longer shipping distance (+%d km)" % r["Distance_Change_km"])
    if r["Orders"] < 30:
        w.append("Thin data (<30 orders)")
    if r["Confidence_Score"] < 25:
        w.append("Low scenario confidence")
    if r["Lead_Gain_Days"] <= 0:
        w.append("No predicted lead-time gain")
    elif r["Lead_Gain_Days"] < r["Model_MAE"]:
        w.append("Predicted gain (%.0f days) is smaller than the model's average error (%.0f days)" % (r["Lead_Gain_Days"], r["Model_MAE"]))
    return w


def _explain(r):
    return (f"Move from {r['Current_Factory']} to {r['Alt_Factory']}: predicted lead time changes by "
            f"{r['Lead_Gain_Days']:+.1f} days ({r['Lead_Time_Reduction_%']:+.2f}%), distance changes by "
            f"{r['Distance_Change_km']:+.0f} km, simulated profit change {r['Profit_Change_%']:+.2f}%. "
            f"Route variability (std) {r['Risk_Current']:.0f} -> {r['Risk_Alt']:.0f} days.")


def compute_kpis(ranked, top_n=15, total_products=15):
    best = ranked[ranked["Lead_Gain_Days"] > 0]
    top = best.head(top_n)
    return {
        "Lead Time Reduction % (avg, top-N)": float(top["Lead_Time_Reduction_%"].mean()) if len(top) else 0.0,
        "Profit Impact Stability (std of profit change %, top-N)": float(top["Profit_Change_%"].std()) if len(top) > 1 else 0.0,
        "Scenario Confidence Score (avg, top-N)": float(top["Confidence_Score"].mean()) if len(top) else 0.0,
        "Recommendation Coverage % (products with a gain / 15)":
            float(best["Product Name"].nunique() / total_products * 100),
    }


if __name__ == "__main__":
    df, model, info = load_assets()
    naive_rmse = df["Lead Time"].std()
    scen = build_scenarios(df, model)
    cands = add_confidence(build_candidates(scen, df), info, naive_rmse)
    ranked = rank_candidates(cands, 0.5)
    ranked.to_csv(RESULT_DIR / "ranked_recommendations.csv", index=False)
    print(ranked[["Product Name", "Region", "Current_Factory", "Alt_Factory", "Lead_Gain_Days",
                  "Lead_Time_Reduction_%", "Distance_Change_km", "Profit_Change_%", "Confidence_Score", "Risk_Level", "Score"]].head(15).round(2).to_string())
    print("\nLead gain range (days):", ranked["Lead_Gain_Days"].min().round(2), ranked["Lead_Gain_Days"].max().round(2))
    print("Candidates:", len(ranked))
    print("KPIs:", {k: round(v, 3) for k, v in compute_kpis(ranked).items()})
