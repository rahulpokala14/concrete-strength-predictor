"""
Project 3: Concrete compressive-strength prediction + mix explorer (materials)
Data   : Concrete Compressive Strength, 1,030 mixes (I-Cheng Yeh, 1998; UCI repository, GitHub mirror, auto-download)
Run    : python p3_concrete_strength.py        ->  results_p3/
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

URL = "https://raw.githubusercontent.com/fran-scala/QuHack4IA_VQNN-track/main/dataset/concrete_data.csv"
OUT = "results_p3"
os.makedirs(OUT, exist_ok=True)
SEED = 42

df = pd.read_csv(URL)
df.columns = [c.strip() for c in df.columns]
print(df.shape, "| missing:", int(df.isna().sum().sum()), "| duplicates:", int(df.duplicated().sum()))
df = df.drop_duplicates()
TARGET = "concrete_compressive_strength"


def add_features(d):
    d = d.copy()
    d["water_cement_ratio"] = d["water"] / d["cement"]
    d["binder"] = d["cement"] + d["blast_furnace_slag"] + d["fly_ash"]
    d["log_age"] = np.log(d["age"])
    return d


base = [c for c in df.columns if c != TARGET]
X, y = add_features(df[base]), df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=400, n_jobs=-1, random_state=SEED),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.05,
        random_state=SEED,
    ),
}
cv = KFold(5, shuffle=True, random_state=SEED)
rows, fitted = [], {}

for n, m in models.items():
    cvr2 = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="r2").mean()
    m.fit(X_tr, y_tr)
    p = m.predict(X_te)
    rows.append(
        {
            "Model": n,
            "CV R2": round(cvr2, 3),
            "Test R2": round(r2_score(y_te, p), 3),
            "MAE (MPa)": round(mean_absolute_error(y_te, p), 2),
            "RMSE (MPa)": round(float(np.sqrt(mean_squared_error(y_te, p))), 2),
        }
    )
    fitted[n] = (m, p)

res = pd.DataFrame(rows)
print("\n", res.to_string(index=False))
res.to_csv(f"{OUT}/model_comparison.csv", index=False)
best = res.sort_values("Test R2").iloc[-1]["Model"]
model, pred = fitted[best]
print("Best:", best)

plt.figure(figsize=(4.5, 4.5))
plt.scatter(y_te, pred, s=14)
lim = [y.min(), y.max()]
plt.plot(lim, lim, "k--", lw=1)
plt.xlabel("Actual strength (MPa)")
plt.ylabel("Predicted (MPa)")
plt.title(best)
plt.tight_layout()
plt.savefig(f"{OUT}/parity.png", dpi=200)
plt.close()

imp = permutation_importance(model, X_te, y_te, n_repeats=20, random_state=SEED)
imp = pd.Series(imp.importances_mean, index=X.columns).sort_values()
imp.plot.barh(figsize=(6, 4), title="Permutation importance (drop in R2)")
plt.tight_layout()
plt.savefig(f"{OUT}/importance.png", dpi=200)
plt.close()
print("\nTop drivers:\n", imp.sort_values(ascending=False).head(5).round(3).to_string())

# Mix explorer: among random mixes inside the observed data ranges, which reach >=40 MPa at 28 days
# with the LEAST cement (cement is the costly, CO2-heavy ingredient)? Model-based screening only.
rng = np.random.default_rng(SEED)
N = 50000
lo, hi = df[base].min(), df[base].max()
cand = pd.DataFrame({c: rng.uniform(lo[c], hi[c], N) for c in base})
cand["age"] = 28
strength = model.predict(add_features(cand))
qualifies = (strength >= 40) & (cand["water"] / cand["cement"] <= 0.6)
ok = cand.loc[qualifies].copy()
ok["pred_MPa"] = strength[qualifies]
print(f"\n{len(ok)} of {N} random mixes are predicted >= 40 MPa at 28 days. Lowest-cement examples:")
print(ok.sort_values("cement").head(3).round(1).to_string(index=False))
ok.sort_values("cement").head(50).to_csv(f"{OUT}/low_cement_candidates.csv", index=False)
