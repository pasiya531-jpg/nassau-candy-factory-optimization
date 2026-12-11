"""
app.py - Streamlit dashboard (Step 8) - official deliverable; also see dashboard.html (offline copy).
Run from the project folder:   streamlit run app/app.py
All lead-time / profit changes shown here are SIMULATED estimates, not achieved results.
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from config import *                      # noqa: E402
from simulation import (load_assets, build_scenarios, build_candidates,   # noqa: E402
                        add_confidence, rank_candidates, compute_kpis)

st.set_page_config(page_title="Nassau Candy - Factory Optimization", layout="wide")


@st.cache_data(show_spinner="Loading data and running scenarios (first time only)...")
def get_data():
    df, model, info = load_assets()
    scen = build_scenarios(df, model)
    return df, scen, info


df, scen, info = get_data()
naive_rmse = df["Lead Time"].std()

# ---------------- Sidebar controls ----------------
st.sidebar.title("Controls")
products = sorted(df["Product Name"].unique())
product = st.sidebar.selectbox("Product selector", products)
regions = st.sidebar.multiselect("Region selector", sorted(df["Region"].unique()), default=sorted(df["Region"].unique()))
modes = st.sidebar.multiselect("Ship mode filter", ["Same Day", "First Class", "Second Class", "Standard Class"],
                               default=["Same Day", "First Class", "Second Class", "Standard Class"])
speed_w = st.sidebar.slider("Optimization priority (0 = profit, 1 = speed)", 0.0, 1.0, 0.5, 0.05)
freight = st.sidebar.slider("Assumed extra freight cost (% of Sales per +1000 km)", 0.0, 5.0,
                            DEFAULT_FREIGHT_PCT_PER_1000KM, 0.25,
                            help="Our own assumption. The dataset has NO shipping-cost column.")
top_n = st.sidebar.slider("Top-N recommendations", 3, 30, 10)

if not regions or not modes:
    st.warning("Please select at least one region and one ship mode.")
    st.stop()

scen_f = scen[scen["Region"].isin(regions) & scen["Ship Mode"].isin(modes)]
cands = add_confidence(build_candidates(scen_f, df, freight), info, naive_rmse)
ranked = rank_candidates(cands, speed_w)
pos = ranked[ranked["Lead_Gain_Days"] > 0].reset_index(drop=True)

st.title("Factory Reallocation & Shipping Optimization")
st.caption("Nassau Candy Distributor | Unified Mentor internship project")
st.warning(
    "Read first: (1) Lead time = Ship Date - Order Date exactly as supplied (about 900-1,640 days, so use it for "
    "RELATIVE comparison only). (2) The model has almost no predictive skill "
    f"(test R2 = {info['test_r2']:.3f}). (3) Every 'improvement' below is a SIMULATION, not an achieved saving. "
    "(4) Factory eligibility, capacity and factory costs are not in the data.")

tab1, tab2, tab3, tab4 = st.tabs(["1. Factory Optimization Simulator", "2. What-If Scenario Analysis",
                                  "3. Recommendation Dashboard", "4. Risk & Impact Panel"])

# ---------------- Module 1 ----------------
with tab1:
    st.subheader(f"Predicted performance of '{product}' at each factory")
    rows = scen_f[scen_f["Current Factory"].eq(scen_f["Test Factory"]) | True]
    p = scen_f[scen_f["Product Name"] == product]
    if p.empty:
        st.info("No orders for this product with the selected filters.")
    else:
        cur_fac = p["Current Factory"].iloc[0]
        t = p.groupby("Test Factory").agg(Predicted_Lead_Time=("Pred Lead Time", "mean"),
                                          Avg_Distance_km=("Distance km", "mean"),
                                          Sales=("Sales", "sum")).reset_index()
        cur_row = t[t["Test Factory"] == cur_fac].iloc[0]
        t["Lead Time vs current (days)"] = t["Predicted_Lead_Time"] - cur_row["Predicted_Lead_Time"]
        t["Distance vs current (km)"] = t["Avg_Distance_km"] - cur_row["Avg_Distance_km"]
        t["Simulated profit change"] = -(freight / 100) * t["Sales"] * t["Distance vs current (km)"] / 1000
        t["Status"] = t["Test Factory"].apply(lambda f: "Current" if f == cur_fac else "Alternative")
        st.write(f"Current factory (official mapping): **{cur_fac}**. All 5 factories are treated as eligible (assumption).")
        fig = px.bar(t.sort_values("Predicted_Lead_Time"), x="Test Factory", y="Predicted_Lead_Time", color="Status",
                     text_auto=".0f", labels={"Predicted_Lead_Time": "Predicted lead time (days)", "Test Factory": "Factory"})
        fig.update_yaxes(range=[t["Predicted_Lead_Time"].min() * 0.9, t["Predicted_Lead_Time"].max() * 1.03])
        st.plotly_chart(fig, width="stretch")
        show = t.drop(columns=["Sales"]).round(2).rename(columns={"Test Factory": "Factory"})
        st.dataframe(show, width="stretch", hide_index=True)
        best = pos[pos["Product Name"] == product]
        if best.empty:
            st.success("Recommendation: keep the current factory. No alternative shows a predicted gain.")
        else:
            b = best.iloc[0]
            st.info(f"Top simulated option for this product: **{b['Alt_Factory']}** (region {b['Region']}). {b['Why']}")

# ---------------- Module 2 ----------------
with tab2:
    st.subheader(f"Current vs recommended assignment - {product}")
    pc = ranked[ranked["Product Name"] == product]
    if pc.empty:
        st.info("No data for this product with the selected filters.")
    else:
        best_by_region = pc.sort_values("Score", ascending=False).groupby("Region").head(1)
        comp = pd.concat([
            best_by_region[["Region", "Cur_Lead"]].rename(columns={"Cur_Lead": "Predicted lead time"}).assign(Assignment="Current"),
            best_by_region[["Region", "Alt_Lead"]].rename(columns={"Alt_Lead": "Predicted lead time"}).assign(Assignment="Recommended (simulated)")])
        fig = px.bar(comp, x="Region", y="Predicted lead time", color="Assignment", barmode="group", text_auto=".0f")
        fig.update_yaxes(range=[comp["Predicted lead time"].min() * 0.9, comp["Predicted lead time"].max() * 1.03])
        st.plotly_chart(fig, width="stretch")
        st.dataframe(best_by_region[["Region", "Current_Factory", "Alt_Factory", "Cur_Lead", "Alt_Lead", "Lead_Gain_Days",
                                     "Lead_Time_Reduction_%", "Profit_Change_%", "Risk_Level"]].round(2),
                     width="stretch", hide_index=True)
    st.markdown(f"""**Assumptions used**
- Predicted lead time comes from the **{info['best_model']}** model using Factory, Region, Ship Mode and approximate Distance.
- Distance = straight line from the official factory coordinates to an approximate centre of the customer's state/province (our assumption).
- Profit change assumes extra freight of **{freight}% of Sales per +1000 km** (adjust in sidebar). Real factory costs are unknown.
- The recommended factory is the highest-scoring alternative for each region at the current speed/profit setting ({speed_w:.2f}).""")

# ---------------- Module 3 ----------------
with tab3:
    st.subheader(f"Top {top_n} ranked reassignment suggestions (simulated)")
    st.caption("Score = 0.7 x (speed weight x lead-time gain + (1 - speed weight) x profit change) + 0.3 x risk reduction. Each part scaled 0-1.")
    top = pos.head(top_n)
    if top.empty:
        st.info("No candidate with a predicted gain under the current filters.")
    else:
        view = top[["Product Name", "Region", "Current_Factory", "Alt_Factory", "Lead_Gain_Days", "Lead_Time_Reduction_%",
                    "Distance_Change_km", "Profit_Change_%", "Confidence_Score", "Risk_Level", "Score"]].round(2)
        view.index = view.index + 1
        st.dataframe(view, width="stretch")
        fig = px.bar(top.assign(Label=top["Product Name"] + " | " + top["Region"] + " -> " + top["Alt_Factory"]),
                     x="Lead_Time_Reduction_%", y="Label", orientation="h", color="Risk_Level",
                     color_discrete_map={"Low": "#2da44e", "Medium": "#bf8700", "High": "#cf222e"},
                     labels={"Lead_Time_Reduction_%": "Simulated lead-time reduction (%)", "Label": ""})
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Why each recommendation was made**")
        for i, r in top.iterrows():
            with st.expander(f"#{i + 1}  {r['Product Name']} ({r['Region']}) -> {r['Alt_Factory']}   [{r['Risk_Level']} risk]"):
                st.write(r["Why"])
                if r["Warnings"]:
                    for w in r["Warnings"]:
                        st.write("- Warning: " + w)

# ---------------- Module 4 ----------------
with tab4:
    st.subheader("Risk & Impact Panel")
    k = compute_kpis(ranked, top_n)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lead Time Reduction % (avg of top-N)", f"{k['Lead Time Reduction % (avg, top-N)']:.2f}%")
    c2.metric("Profit Impact Stability (std, % pts)", f"{k['Profit Impact Stability (std of profit change %, top-N)']:.2f}")
    c3.metric("Scenario Confidence Score (0-100)", f"{k['Scenario Confidence Score (avg, top-N)']:.1f}")
    c4.metric("Recommendation Coverage", f"{k['Recommendation Coverage % (products with a gain / 15)']:.0f}%")
    st.caption("KPI formulas are PROPOSED definitions (the official page gives no formula). See README / research paper.")
    if len(pos):
        fig = px.scatter(pos, x="Lead_Time_Reduction_%", y="Profit_Change_%", color="Risk_Level", size="Orders",
                         hover_data=["Product Name", "Region", "Alt_Factory"],
                         color_discrete_map={"Low": "#2da44e", "Medium": "#bf8700", "High": "#cf222e"},
                         labels={"Lead_Time_Reduction_%": "Simulated lead-time reduction (%)",
                                 "Profit_Change_%": "Simulated profit change (%)"})
        fig.add_hline(y=0, line_dash="dot")
        st.plotly_chart(fig, width="stretch")
        st.markdown("**High-risk reassignment warnings**")
        high = pos[pos["Risk_Level"] == "High"].head(15)
        if high.empty:
            st.success("No high-risk candidates under the current filters.")
        for _, r in high.iterrows():
            st.error(f"{r['Product Name']} ({r['Region']}) -> {r['Alt_Factory']}: " + "; ".join(r["Warnings"]))
    st.info("Profit figures use only Sales and Gross Profit from the data plus the freight assumption above. "
            "They are sensitivity estimates, not forecasts.")
