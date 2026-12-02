"""Retail sales analysis, 6-month forecast and store segmentation (synthetic data)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

CR = 1e7  # 1 crore = 10,000,000
df = pd.read_csv("data/retail_sales_synthetic.csv", parse_dates=["Date"])
assert df.isna().sum().sum() == 0, "missing values found"

# ---- 1. Aggregations ----
monthly = df.groupby("Month")["Revenue"].sum() / CR
by_cat = (df.groupby("Category")["Revenue"].sum() / CR).sort_values(ascending=False)
by_region = (df.groupby("Region")["Revenue"].sum() / CR).sort_values(ascending=False)

# ---- 2. Forecast: linear trend x monthly seasonal index ----
y = monthly.values; t = np.arange(len(y))
slope, intercept = np.polyfit(t, y, 1)
trend = intercept + slope * t
cal_month = pd.PeriodIndex(monthly.index, freq="M").month
season = pd.Series(y / trend).groupby(cal_month).mean()
season = season / season.mean()
fitted = trend * season.reindex(cal_month).values
mape = float(np.mean(np.abs((y - fitted) / y)) * 100)
resid_std = float(np.std(y - fitted))

future_t = np.arange(len(y), len(y) + 6)
future_idx = pd.period_range("2025-01", periods=6, freq="M")
fc = (intercept + slope * future_t) * season.reindex(future_idx.month).values
forecast = pd.DataFrame({"Month": future_idx.astype(str), "Forecast_Cr": fc,
                         "Lower_95": fc - 1.96 * resid_std, "Upper_95": fc + 1.96 * resid_std})
forecast.round(2).to_csv("outputs/forecast_jan_jun_2025.csv", index=False)

# ---- 3. Store segmentation (K-Means, k=3) ----
g = df.groupby("Store")
feat = pd.DataFrame({
    "revenue": g["Revenue"].sum(), "units": g["Units_Sold"].sum(), "orders": g.size(),
    "avg_discount": g["Discount_Pct"].mean(), "avg_rating": g["Store_Rating"].mean(),
    "avg_stock": g["Stock_On_Hand"].mean(),
    "promo_rate": g["Promotion_Applied"].apply(lambda s: (s == "Yes").mean()),
    "returning_rate": g["Customer_Type"].apply(lambda s: (s == "Returning").mean()),
    "aov": g["Revenue"].mean(),
})
km = KMeans(n_clusters=3, random_state=42, n_init=10)
feat["cluster"] = km.fit_predict(StandardScaler().fit_transform(feat))
rank = feat.groupby("cluster")["revenue"].mean().sort_values(ascending=False).index
names = dict(zip(rank, ["High Performer", "Mid Performer", "Growth Opportunity"]))
feat["segment"] = feat["cluster"].map(names)
stores = df.drop_duplicates("Store").set_index("Store")[["Location", "Region"]]
seg = stores.join(feat[["revenue", "segment"]]).assign(revenue_cr=lambda d: d["revenue"] / CR)
seg = seg.sort_values("revenue_cr", ascending=False)[["Location", "Region", "revenue_cr", "segment"]]
seg.round(2).to_csv("outputs/store_segments.csv")

# ---- 4. Promotions & customers ----
aov_promo = df.groupby("Promotion_Applied")["Revenue"].mean()
returning_share = df.groupby("Customer_Type")["Revenue"].sum() / df["Revenue"].sum()

# ---- 5. Charts ----
plt.figure(figsize=(9, 4))
plt.plot(range(len(y)), y, marker="o", label="Actual")
plt.plot(range(len(y), len(y) + 6), fc, marker="o", color="orange", label="Forecast")
plt.fill_between(range(len(y), len(y) + 6), forecast["Lower_95"], forecast["Upper_95"], color="orange", alpha=0.2)
plt.title("Monthly Revenue and 6-Month Forecast"); plt.xlabel("Month index (Jan 2023 = 0)")
plt.ylabel("Revenue (₹ crore)"); plt.legend(); plt.tight_layout(); plt.savefig("outputs/revenue_forecast.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
by_cat.plot.bar(ax=ax[0], color="#4c72b0", title="Revenue by Category (₹ crore)"); ax[0].tick_params(axis="x", rotation=30)
by_region.plot.bar(ax=ax[1], color="#55a868", title="Revenue by Region (₹ crore)")
plt.tight_layout(); plt.savefig("outputs/category_region.png", dpi=150); plt.close()

colors = {"High Performer": "#2a9d8f", "Mid Performer": "#e9c46a", "Growth Opportunity": "#e76f51"}
plt.figure(figsize=(8, 4))
plt.bar(seg["Location"], seg["revenue_cr"], color=[colors[s] for s in seg["segment"]])
plt.title("Store Revenue by Segment (₹ crore)"); plt.xticks(rotation=30); plt.tight_layout()
plt.savefig("outputs/store_segments.png", dpi=150); plt.close()

# ---- 6. Summary ----
summary = {
    "records": int(len(df)), "total_revenue_cr": round(df["Revenue"].sum() / CR, 1),
    "avg_order_value_rs": round(df["Revenue"].mean()),
    "monthly_min_cr": round(float(y.min()), 1), "monthly_max_cr": round(float(y.max()), 1),
    "trend_slope_cr_per_month": round(float(slope), 3), "mape_pct": round(mape, 2),
    "season_index": {int(k): round(float(v), 3) for k, v in season.items()},
    "by_category_cr": by_cat.round(1).to_dict(), "by_region_cr": by_region.round(1).to_dict(),
    "aov_by_promotion_rs": aov_promo.round(0).to_dict(),
    "promo_share_pct": round((df["Promotion_Applied"] == "Yes").mean() * 100, 1),
    "returning_revenue_share_pct": round(float(returning_share["Returning"]) * 100, 1),
}
json.dump(summary, open("outputs/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2)); print(seg.round(1)); print(forecast.round(1))
