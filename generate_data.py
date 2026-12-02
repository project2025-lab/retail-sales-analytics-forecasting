"""Generate a SYNTHETIC retail sales dataset (not real company data)."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
N = 73_000

stores = {
    "STR_101": ("Mumbai", "West"), "STR_102": ("Bangalore", "South"),
    "STR_103": ("Delhi", "North"), "STR_104": ("Chennai", "South"),
    "STR_105": ("Pune", "West"), "STR_106": ("Hyderabad", "South"),
    "STR_107": ("Kolkata", "East"), "STR_108": ("Ahmedabad", "West"),
}
# relative store weights (West/South busier than North/East)
store_w = np.array([1.25, 1.2, 0.8, 1.15, 1.1, 1.05, 0.75, 1.0]); store_w /= store_w.sum()

catalog = {
    "Electronics": {"Smartphones": ["Samsung", "Xiaomi", "OnePlus"], "Laptops": ["HP", "Dell", "Lenovo"]},
    "Home Appliances": {"Refrigerators": ["LG", "Whirlpool"], "Washing Machines": ["IFB", "Bosch"]},
    "Fashion": {"Apparel": ["Levis", "Allen Solly"], "Footwear": ["Nike", "Bata"]},
    "Groceries": {"Staples": ["Tata", "Aashirvaad"], "Snacks": ["Haldirams", "Parle"]},
    "Sports": {"Fitness": ["Decathlon", "Nivia"], "Cricket": ["SG", "SS"]},
}
price_range = {"Electronics": (8000, 80000), "Home Appliances": (12000, 60000),
               "Fashion": (800, 6000), "Groceries": (100, 1500), "Sports": (500, 9000)}

# dates with seasonality: Feb low, Mar & Aug high
days = pd.date_range("2023-01-01", "2024-12-31")
month_w = {1: 1.0, 2: 0.88, 3: 1.08, 4: 0.99, 5: 1.0, 6: 0.97, 7: 1.0, 8: 1.07, 9: 1.0, 10: 1.02, 11: 1.0, 12: 1.0}
dw = np.array([month_w[d.month] for d in days]); dw /= dw.sum()
dates = rng.choice(days, size=N, p=dw)

store_ids = rng.choice(list(stores), size=N, p=store_w)
cats = rng.choice(list(catalog), size=N)
subs, brands, prices = [], [], []
for c in cats:
    s = rng.choice(list(catalog[c])); subs.append(s)
    brands.append(rng.choice(catalog[c][s]))
    lo, hi = price_range[c]; prices.append(round(rng.uniform(lo, hi), 2))

units = rng.integers(1, 6, size=N)
promo = rng.random(N) < 0.30
discount = np.where(promo, rng.choice([5, 10, 15, 20], size=N), rng.choice([0, 0, 2, 5], size=N))
revenue = np.round(np.array(prices) * units * (1 - discount / 100), 2)

df = pd.DataFrame({
    "Order_ID": [f"ORD_{i:06d}" for i in range(1, N + 1)],
    "Date": pd.to_datetime(dates),
    "Store": store_ids,
    "Location": [stores[s][0] for s in store_ids],
    "Region": [stores[s][1] for s in store_ids],
    "Category": cats, "Subcategory": subs, "Brand": brands,
    "Unit_Price": prices, "Units_Sold": units, "Discount_Pct": discount,
    "Revenue": revenue,
    "Customer_Type": rng.choice(["Returning", "New"], size=N, p=[0.6, 0.4]),
    "Payment_Mode": rng.choice(["Credit Card", "Cash", "Debit Card", "UPI"], size=N),
    "Promotion_Applied": np.where(promo, "Yes", "No"),
    "Stock_On_Hand": rng.integers(20, 500, size=N),
    "Store_Rating": np.round(rng.normal(4.25, 0.25, size=N).clip(3.0, 5.0), 1),
    "Holiday_Flag": (rng.random(N) < 0.05).astype(int),
}).sort_values("Date").reset_index(drop=True)
df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
df["Month"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m")
df.to_csv("data/retail_sales_synthetic.csv", index=False)
print(df.shape, "columns:", len(df.columns))
