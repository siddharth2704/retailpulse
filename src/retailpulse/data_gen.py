"""Generate a synthetic convenience-retail + fuel warehouse in DuckDB.

The data is synthetic but shaped like a real fuel-and-convenience network:
store formats with different weekday patterns, category seasonality (summer
beverages, winter hot food, Diwali confectionery), regional promotions with
discount-driven lift, stores that open mid-period (for like-for-like questions),
and fuel forecourt traffic that converts into shop baskets.

Run:  python -m retailpulse.data_gen --out data/retail.duckdb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

START = "2024-12-01"
END = "2026-11-30"

CITIES: list[tuple[str, str, float]] = [
    # city, region, petrol price per litre (INR)
    ("Gurugram", "North", 95.6),
    ("Delhi", "North", 94.8),
    ("Noida", "North", 95.0),
    ("Jaipur", "North", 104.7),
    ("Chandigarh", "North", 94.3),
    ("Ahmedabad", "West", 94.5),
    ("Pune", "West", 104.4),
    ("Mumbai", "West", 103.5),
    ("Bengaluru", "South", 102.9),
    ("Hyderabad", "South", 107.5),
]
DIESEL_DISCOUNT = 0.91  # diesel price = 91% of petrol price

# name list, price range (INR), gross margin, base daily units range, seasonality, promo elasticity
CATEGORIES: dict[str, dict] = {
    "Beverages": dict(
        names=["Cola 500ml", "Lemon Soda 300ml", "Mango Drink 600ml", "Energy Drink 250ml",
               "Mineral Water 1L", "Iced Tea 500ml", "Orange Juice 1L", "Sports Drink 500ml",
               "Cold Coffee 200ml", "Coconut Water 200ml"],
        price=(20, 125), margin=0.32, base=(6, 14), season="summer", elasticity=1.2),
    "Snacks": dict(
        names=["Salted Chips 52g", "Masala Chips 90g", "Nachos 150g", "Roasted Peanuts 200g",
               "Bhujia 200g", "Popcorn 60g", "Protein Bar 40g", "Trail Mix 100g", "Cookies 120g"],
        price=(10, 90), margin=0.30, base=(5, 12), season=None, elasticity=1.0),
    "Hot Food & Coffee": dict(
        names=["Filter Coffee", "Cappuccino", "Masala Chai", "Veg Sandwich", "Paneer Wrap",
               "Samosa (2 pc)", "Hot Chocolate"],
        price=(30, 180), margin=0.55, base=(4, 10), season="winter", elasticity=0.9),
    "Dairy & Bakery": dict(
        names=["Milk 500ml", "Curd 400g", "Bread Loaf", "Buns (4 pc)", "Paneer 200g",
               "Butter 100g", "Flavoured Milk 200ml"],
        price=(25, 95), margin=0.18, base=(5, 11), season=None, elasticity=0.6),
    "Confectionery": dict(
        names=["Milk Chocolate 50g", "Dark Chocolate 80g", "Gift Box Chocolates", "Toffee Pack",
               "Chewing Gum", "Mints", "Kaju Katli 250g", "Gulab Jamun Tin"],
        price=(5, 220), margin=0.35, base=(3, 9), season="festive", elasticity=1.1),
    "Personal Care": dict(
        names=["Hand Sanitiser", "Wet Wipes", "Deodorant", "Lip Balm", "Toothpaste Travel",
               "Pain Relief Balm", "Face Wash"],
        price=(40, 260), margin=0.28, base=(1, 4), season=None, elasticity=0.6),
    "Car Care": dict(
        names=["Engine Oil 1L", "Coolant 1L", "Windshield Washer", "Microfibre Cloth",
               "Car Air Freshener", "Tyre Shine"],
        price=(120, 900), margin=0.40, base=(0.6, 2.0), season=None, elasticity=0.5),
    "Ice Cream": dict(
        names=["Vanilla Cup", "Chocolate Cone", "Kulfi Stick", "Mango Bar", "Family Tub 1L",
               "Kesar Pista Cup"],
        price=(20, 260), margin=0.36, base=(2, 7), season="summer_strong", elasticity=1.3),
}

FORMATS = {"highway": 1.25, "urban": 1.0, "residential": 0.85}
DIWALI = [pd.Timestamp("2025-10-20"), pd.Timestamp("2026-11-08")]

COMMENTS: dict[str, dict[str, str]] = {
    "stores": {
        "_table": "One row per store in the network.",
        "store_id": "Store key, e.g. 'S01'.",
        "store_name": "Display name.",
        "city": "City the store is in.",
        "region": "North, West or South.",
        "format": "highway, urban or residential.",
        "has_fuel": "TRUE if the store has a fuel forecourt.",
        "opened_date": "First trading date. Stores opened after 2024-12-01 have no earlier sales.",
    },
    "products": {
        "_table": "One row per SKU sold in the shop.",
        "sku": "Product key, e.g. 'P001'.",
        "product_name": "Display name.",
        "category": "Shop category, e.g. Beverages, Snacks, Car Care.",
        "unit_price": "List price per unit in INR (before promo discount).",
        "unit_cost": "Cost per unit in INR.",
    },
    "promotions": {
        "_table": "Price promotions. region = 'ALL' means every region.",
        "promo_id": "Promotion key, e.g. 'PR001'.",
        "sku": "Promoted SKU.",
        "region": "North, West, South or ALL.",
        "start_date": "First promo day (inclusive).",
        "end_date": "Last promo day (inclusive).",
        "discount_pct": "Discount as a fraction, e.g. 0.20 = 20% off.",
    },
    "daily_sales": {
        "_table": "Shop sales per store, SKU and day. Only days the store was open.",
        "sale_date": "Trading date.",
        "store_id": "Store key.",
        "sku": "Product key.",
        "units": "Units sold.",
        "revenue": "Net revenue in INR after any promo discount.",
        "cost": "Cost of goods sold in INR.",
        "promo_id": "Promotion active for this row, NULL if none.",
    },
    "fuel_sales": {
        "_table": "Fuel sold per store, fuel type and day. Only stores with has_fuel = TRUE.",
        "sale_date": "Trading date.",
        "store_id": "Store key.",
        "fuel_type": "petrol or diesel.",
        "litres": "Litres sold.",
        "revenue": "Fuel revenue in INR.",
    },
    "store_traffic": {
        "_table": "Transaction counts per store and day.",
        "sale_date": "Trading date.",
        "store_id": "Store key.",
        "store_transactions": "Shop baskets (transactions with at least one shop item).",
        "fuel_transactions": "Fuel transactions (0 for stores without fuel).",
        "fuel_and_store_transactions": "Fuel transactions that also bought a shop item.",
    },
}


def _season(kind: str | None, dates: pd.DatetimeIndex) -> np.ndarray:
    doy = dates.day_of_year.to_numpy()
    if kind == "summer":
        return 1 + 0.30 * np.cos(2 * np.pi * (doy - 135) / 365)
    if kind == "summer_strong":
        return 1 + 0.65 * np.cos(2 * np.pi * (doy - 135) / 365)
    if kind == "winter":
        return 1 + 0.25 * np.cos(2 * np.pi * (doy - 10) / 365)
    if kind == "festive":
        out = np.ones(len(dates))
        for d in DIWALI:
            gap = np.abs((dates - d).days.to_numpy())
            out += np.where(gap <= 10, 1.2 * (1 - gap / 11), 0.0)
        return out
    return np.ones(len(dates))


def _dow(fmt: str, dates: pd.DatetimeIndex) -> np.ndarray:
    weekend = dates.day_of_week.to_numpy() >= 5
    if fmt == "highway":
        return np.where(weekend, 1.18, 0.95)
    if fmt == "urban":
        return np.where(weekend, 0.85, 1.07)
    return np.where(weekend, 1.12, 0.97)


def build_frames(n_stores: int = 20, start: str = START, end: str = END, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)

    # ---- stores
    fmt_cycle = ["highway", "urban", "residential"]
    rows = []
    late_open = {3: "2025-06-01", 11: "2025-09-15", 17: "2026-02-01"}
    for i in range(n_stores):
        city, region, _ = CITIES[i % len(CITIES)]
        fmt = fmt_cycle[i % 3]
        has_fuel = fmt == "highway" or (fmt == "urban" and i % 2 == 0) or (fmt == "residential" and i % 4 == 0)
        opened = late_open.get(i, "2019-01-01" if i % 2 else "2021-07-01")
        rows.append(dict(store_id=f"S{i + 1:02d}", store_name=f"{city} {fmt.title()} #{i // len(CITIES) + 1}",
                         city=city, region=region, format=fmt, has_fuel=has_fuel,
                         opened_date=pd.Timestamp(opened)))
    stores = pd.DataFrame(rows)

    # ---- products
    prows, cat_of_sku, meta = [], [], []
    k = 0
    for cat, spec in CATEGORIES.items():
        for name in spec["names"]:
            k += 1
            price = float(np.round(rng.uniform(*spec["price"]) / 5) * 5) or 5.0
            margin = float(np.clip(spec["margin"] + rng.normal(0, 0.03), 0.08, 0.7))
            prows.append(dict(sku=f"P{k:03d}", product_name=name, category=cat,
                              unit_price=price, unit_cost=round(price * (1 - margin), 2)))
            cat_of_sku.append(cat)
            meta.append(spec)
    products = pd.DataFrame(prows)
    n_sku = len(products)

    # ---- promotions
    promo_rows = []
    for p in range(45):
        sku_idx = int(rng.integers(0, n_sku))
        region = str(rng.choice(["North", "West", "South", "ALL"], p=[0.35, 0.25, 0.2, 0.2]))
        s = int(rng.integers(30, n_days - 25))
        dur = int(rng.integers(7, 22))
        disc = float(rng.choice([0.10, 0.15, 0.20, 0.25, 0.30]))
        promo_rows.append(dict(promo_id=f"PR{p + 1:03d}", sku=products.sku[sku_idx], region=region,
                               start_date=dates[s], end_date=dates[min(s + dur - 1, n_days - 1)],
                               discount_pct=disc))
    promotions = pd.DataFrame(promo_rows)

    # ---- demand cube (store, sku, day)
    store_mult = rng.lognormal(0, 0.22, n_stores) * stores.format.map(FORMATS).to_numpy()
    growth = rng.uniform(-0.05, 0.12, n_stores)
    t_years = np.arange(n_days) / 365.0
    trend = (1 + growth[:, None]) ** t_years[None, :]  # (S, D)
    dow = np.stack([_dow(f, dates) for f in stores.format])  # (S, D)
    sku_base = np.array([rng.uniform(*m["base"]) for m in meta])  # (K,)
    season = np.stack([_season(m["season"], dates) for m in meta])  # (K, D)
    festive_all = 1 + 0.6 * (_season("festive", dates) - 1) / 1.2 * 0.15  # small lift for all

    lam = (store_mult[:, None, None] * sku_base[None, :, None] * season[None, :, :]
           * trend[:, None, :] * dow[:, None, :] * festive_all[None, None, :])
    car_care = np.array([c == "Car Care" for c in cat_of_sku])
    no_fuel = ~stores.has_fuel.to_numpy()
    lam[np.ix_(no_fuel, car_care)] *= 0.08
    lam *= rng.lognormal(0, 0.10, (n_stores, n_sku, 1))  # store x sku affinity

    disc = np.zeros_like(lam)
    promo_idx = np.full(lam.shape, -1, dtype=np.int32)
    region_arr = stores.region.to_numpy()
    sku_pos = {s: i for i, s in enumerate(products.sku)}
    day_pos = {d: i for i, d in enumerate(dates)}
    for j, pr in promotions.iterrows():
        kk = sku_pos[pr.sku]
        smask = np.ones(n_stores, bool) if pr.region == "ALL" else region_arr == pr.region
        d0, d1 = day_pos[pr.start_date], day_pos[pr.end_date] + 1
        sub = disc[smask, kk, d0:d1]
        better = pr.discount_pct > sub
        sub[better] = pr.discount_pct
        disc[smask, kk, d0:d1] = sub
        pidx = promo_idx[smask, kk, d0:d1]
        pidx[better] = j
        promo_idx[smask, kk, d0:d1] = pidx
    elasticity = np.array([m["elasticity"] for m in meta])
    lam *= 1 + 2.2 * disc * elasticity[None, :, None]

    open_mask = (dates.to_numpy()[None, :] >= stores.opened_date.to_numpy()[:, None])  # (S, D)
    units = rng.poisson(lam) * open_mask[:, None, :]

    price = products.unit_price.to_numpy()
    cost_u = products.unit_cost.to_numpy()
    revenue = units * price[None, :, None] * (1 - disc)
    cost = units * cost_u[None, :, None]

    S, K, D = np.meshgrid(np.arange(n_stores), np.arange(n_sku), np.arange(n_days), indexing="ij")
    keep = np.broadcast_to(open_mask[:, None, :], units.shape)
    pid = promo_idx[keep]
    promo_ids = promotions.promo_id.to_numpy()
    daily_sales = pd.DataFrame({
        "sale_date": dates.to_numpy()[D[keep]],
        "store_id": stores.store_id.to_numpy()[S[keep]],
        "sku": products.sku.to_numpy()[K[keep]],
        "units": units[keep].astype("int32"),
        "revenue": np.round(revenue[keep], 2),
        "cost": np.round(cost[keep], 2),
        "promo_id": np.where(pid >= 0, promo_ids[np.clip(pid, 0, None)], None),
    })

    # ---- fuel
    fuel_rows = []
    price_map = {c: p for c, _, p in CITIES}
    base_petrol = {"highway": 3400, "urban": 2300, "residential": 1500}
    base_diesel = {"highway": 4600, "urban": 1300, "residential": 900}
    litres_total = np.zeros((n_stores, n_days))
    fuel_txn = np.zeros((n_stores, n_days), dtype=np.int64)
    for i, st in stores.iterrows():
        if not st.has_fuel:
            continue
        for ftype, base, fill in (("petrol", base_petrol, 17.0), ("diesel", base_diesel, 42.0)):
            lit = (base[st.format] * store_mult[i] / FORMATS[st.format] * trend[i] * dow[i]
                   * rng.lognormal(0, 0.08, n_days)) * open_mask[i]
            lit = np.round(lit, 1)
            p = price_map[st.city] * (1 if ftype == "petrol" else DIESEL_DISCOUNT)
            fuel_rows.append(pd.DataFrame({
                "sale_date": dates[open_mask[i]], "store_id": st.store_id, "fuel_type": ftype,
                "litres": lit[open_mask[i]], "revenue": np.round(lit[open_mask[i]] * p, 2)}))
            litres_total[i] += lit
            fuel_txn[i] += np.round(lit / fill).astype(np.int64)
    fuel_sales = pd.concat(fuel_rows, ignore_index=True)

    # ---- traffic
    conv = rng.uniform(0.15, 0.32, n_stores)
    store_units = units.sum(axis=1)  # (S, D)
    basket = rng.uniform(1.9, 2.6, n_stores)
    store_txn = np.round(store_units / basket[:, None]).astype(np.int64)
    conv_daily = np.clip(conv[:, None] + rng.normal(0, 0.02, (n_stores, n_days)), 0.02, 0.9)
    fs_txn = rng.binomial(fuel_txn, conv_daily)
    store_txn = np.maximum(store_txn, fs_txn)
    tr_rows = []
    for i, st in stores.iterrows():
        m = open_mask[i]
        tr_rows.append(pd.DataFrame({
            "sale_date": dates[m], "store_id": st.store_id,
            "store_transactions": store_txn[i, m].astype("int32"),
            "fuel_transactions": fuel_txn[i, m].astype("int32"),
            "fuel_and_store_transactions": fs_txn[i, m].astype("int32")}))
    store_traffic = pd.concat(tr_rows, ignore_index=True)

    return dict(stores=stores, products=products, promotions=promotions, daily_sales=daily_sales,
                fuel_sales=fuel_sales, store_traffic=store_traffic)


def write_duckdb(frames: dict[str, pd.DataFrame], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    con = duckdb.connect(str(out))
    try:
        for name, df in frames.items():
            for col in df.columns:
                if df[col].dtype == "datetime64[ns]" or str(df[col].dtype).startswith("datetime64"):
                    df[col] = df[col].dt.date
            con.register("_df", df)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
            con.unregister("_df")
            for col, text in COMMENTS[name].items():
                safe = text.replace("'", "''")
                if col == "_table":
                    con.execute(f"COMMENT ON TABLE {name} IS '{safe}'")
                else:
                    con.execute(f"COMMENT ON COLUMN {name}.{col} IS '{safe}'")
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/retail.duckdb"))
    ap.add_argument("--stores", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    frames = build_frames(n_stores=args.stores, seed=args.seed)
    write_duckdb(frames, args.out)
    sizes = ", ".join(f"{k}={len(v):,}" for k, v in frames.items())
    print(f"Wrote {args.out}: {sizes}")


if __name__ == "__main__":
    main()
