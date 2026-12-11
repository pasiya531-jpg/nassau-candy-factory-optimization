"""
train_models.py - Step 6: train and compare the 3 official models (NumPy version).
Run:  python src\\train_models.py
Feature sets:
  A_official      = Product, Factory, Region, Ship Mode          (official list)
  B_with_distance = A + Distance km (approx.) + Units             (our extension)
  C_with_dates    = B + Order Year + Order Month                  (extra experiment)
  D_factory_level = Factory, Region, Ship Mode, Distance km       (used in dashboard)
"""
import json
import numpy as np
import pandas as pd
from config import *
from mini_ml import *

CATEGORICAL = ["Product Name", "Factory", "Region", "Ship Mode"]
FEATURE_SETS = {
    "A_official": (CATEGORICAL, []),
    "B_with_distance": (CATEGORICAL, ["Distance km", "Units"]),
    "C_with_dates": (CATEGORICAL, ["Distance km", "Units", "Order Year", "Order Month"]),
    "D_factory_level": (["Factory", "Region", "Ship Mode"], ["Distance km"]),
}
MODELS = {
    "Linear Regression (baseline)": lambda: LinearReg(),
    "Random Forest": lambda: RandomForest(n_estimators=60, max_depth=8, min_leaf=10, seed=RANDOM_STATE),
    "Gradient Boosting": lambda: GradientBoosting(n_estimators=100, max_depth=3, learning_rate=0.1),
}


def fit_predict(make_model, cat, num, df_train, df_test):
    prep = Prep(cat, num).fit(df_train)                      # encoding + normalization learned on TRAIN only
    model = make_model().fit(prep.transform(df_train), df_train["Lead Time"].to_numpy(float))
    return model.predict(prep.transform(df_test))


if __name__ == "__main__":
    df = pd.read_csv(CLEAN_FILE)
    y = df["Lead Time"].to_numpy(float)
    tr, te = train_test_indices(len(df), 0.2, RANDOM_STATE)
    naive = {"RMSE": rmse(y, np.full(len(y), y.mean())), "MAE": mae(y, np.full(len(y), y.mean())), "R2": 0.0}
    rows = [{"Feature set": "-", "Model": "Naive (always predict mean)", **naive, "CV RMSE (5-fold)": naive["RMSE"]}]
    for fs, (cat, num) in FEATURE_SETS.items():
        for name, mk in MODELS.items():
            p = fit_predict(mk, cat, num, df.iloc[tr], df.iloc[te])
            cv = np.zeros(len(df))
            for a, b in kfold_indices(len(df), 5, RANDOM_STATE):
                cv[b] = fit_predict(mk, cat, num, df.iloc[a], df.iloc[b])
            rows.append({"Feature set": fs, "Model": name, "RMSE": rmse(y[te], p), "MAE": mae(y[te], p),
                         "R2": r2(y[te], p), "CV RMSE (5-fold)": rmse(y, cv)})
            print(f"{fs:16s} {name:30s} RMSE={rows[-1]['RMSE']:.1f} MAE={rows[-1]['MAE']:.1f} "
                  f"R2={rows[-1]['R2']:.4f} CV-RMSE={rows[-1]['CV RMSE (5-fold)']:.1f}")
    results = pd.DataFrame(rows).round(4)
    results.to_csv(RESULT_DIR / "model_results.csv", index=False)

    # Dashboard model = lowest CV RMSE in feature set D. If Linear Regression is within 1 day of
    # the best, we keep Linear Regression (simplest and easiest to explain).
    cand = results[results["Feature set"] == "D_factory_level"].sort_values("CV RMSE (5-fold)")
    lr_row = cand[cand["Model"].str.startswith("Linear")].iloc[0]
    best_name = lr_row["Model"] if lr_row["CV RMSE (5-fold)"] - cand.iloc[0]["CV RMSE (5-fold)"] <= 1.0 else cand.iloc[0]["Model"]
    chosen = cand[cand["Model"] == best_name].iloc[0]
    # The dashboard simulation uses a linear model (coefficients can be stored in a small JSON file).
    cat, num = FEATURE_SETS["D_factory_level"]
    prep = Prep(cat, num).fit(df)
    lin = LinearReg().fit(prep.transform(df), y)
    MODEL_DIR.mkdir(exist_ok=True)
    json.dump({"best_model": best_name, "feature_set": "D_factory_level", "cat": cat, "num": num,
               "test_rmse": float(chosen["RMSE"]), "test_mae": float(chosen["MAE"]), "test_r2": float(chosen["R2"]),
               "cats": prep.cats, "mean": prep.mean, "std": prep.std,
               "xm": lin.xm.tolist(), "ym": float(lin.ym), "coef": lin.coef.tolist()},
              open(MODEL_DIR / "model_info.json", "w"), indent=1)
    print("\nDashboard model:", best_name)
