"""
sim.py - Re-creates a cleaned retail dataset equivalent to the Week 3 output.
Structure mirrors REES46 (events -> first orders) and Sephora (products, reviews).
Known effects are built in, so EDA/feature-engineering results can be checked
against a ground truth. Seed fixed for reproducibility.
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
OBS_END = pd.Timestamp("2020-02-29")
START = pd.Timestamp("2019-10-01")
N = 40_000

# ---------------- products ----------------
cats = ["cleanser", "moisturizer", "serum", "sunscreen", "mask", "toner", "eye_cream", "lip_care"]
cat_w = np.array([.18, .22, .17, .12, .10, .08, .05, .08])
base_price = dict(cleanser=18, moisturizer=32, serum=48, sunscreen=24, mask=22, toner=20, eye_cream=42, lip_care=10)
base_size = dict(cleanser=150, moisturizer=50, serum=30, sunscreen=50, mask=75, toner=200, eye_cream=15, lip_care=5)
daily_use = dict(cleanser=2.0, moisturizer=0.7, serum=0.5, sunscreen=1.2, mask=0.86, toner=3.0, eye_cream=0.15, lip_care=0.08)
tier_names = ["mass", "mid", "premium"]
tier_mult = {"mass": 0.8, "mid": 1.2, "premium": 1.8}

brands = pd.DataFrame({"brand": [f"Brand_{i:02d}" for i in range(22)],
                       "tier": rng.choice(tier_names, 22, p=[.4, .35, .25]),
                       "quality": rng.normal(0, 0.25, 22)})
P = 404
prod = pd.DataFrame({"product_id": np.arange(P)})
prod["brand"] = rng.choice(brands.brand, P)
prod = prod.merge(brands, on="brand")
prod["category"] = rng.choice(cats, P, p=cat_w)
prod["price"] = [round(base_price[c] * tier_mult[t] * rng.lognormal(0, .25), 2) for c, t in zip(prod.category, prod.tier)]
prod["size"] = [round(base_size[c] * rng.choice([.6, 1, 1.5], p=[.25, .5, .25]), 1) for c in prod.category]
prod["has_fragrance"] = rng.random(P) < .35
prod["n_actives"] = rng.choice([0, 1, 2, 3], P, p=[.3, .4, .2, .1])
prod["spf"] = np.where(prod.category == "sunscreen", rng.choice([30, 50], P), 0)
prod["dos_nominal"] = [s / daily_use[c] for s, c in zip(prod["size"], prod.category)]
prod = prod.sort_values("product_id").reset_index(drop=True)

# ---------------- customers ----------------
days = pd.date_range(START, "2020-02-15")
w = np.ones(len(days))
w[days.dayofweek >= 5] *= 1.15
w[(days >= "2019-11-25") & (days <= "2019-12-02")] *= 2.5
w[(days >= "2019-12-03") & (days <= "2019-12-20")] *= 1.3
w[(days >= "2019-12-21") & (days <= "2019-12-31")] *= 0.8
w[days >= "2020-01-01"] *= 0.9
w /= w.sum()
first_date = rng.choice(days, N, p=w)
hour_p = np.array([1, .6, .4, .3, .3, .5, 1, 2, 3, 3.5, 3.5, 4, 4.5, 4, 3.5, 3.5, 3.5, 4, 4.5, 5, 5.5, 5, 3.5, 2], float)
hour_p /= hour_p.sum()
hour = rng.choice(24, N, p=hour_p)

c = pd.DataFrame({"customer_id": np.arange(N), "first_date": pd.to_datetime(first_date), "hour": hour})
c["dow"] = c.first_date.dt.dayofweek
c["channel"] = rng.choice(["organic_search", "paid_social", "email", "referral", "direct"], N, p=[.30, .33, .12, .08, .17])
c["device"] = rng.choice(["mobile", "desktop", "app"], N, p=[.62, .32, .06])
c["promo_window"] = ((c.first_date >= "2019-11-25") & (c.first_date <= "2019-12-02")).astype(int)

p_disc = c.channel.map({"organic_search": .20, "paid_social": .55, "email": .45, "referral": .50, "direct": .15}).values
p_disc = np.clip(p_disc + 0.2 * c.promo_window.values, 0, .95)
c["discount_used"] = (rng.random(N) < p_disc).astype(int)
c["discount_pct"] = np.where(c.discount_used == 1, rng.choice([10, 15, 20, 25, 30], N, p=[.25, .25, .25, .15, .10]), 0)

c["product_id"] = rng.integers(0, P, N)
# draw category by weights, then a product in that category
cat_draw = rng.choice(cats, N, p=cat_w)
by_cat = {k: v.product_id.values for k, v in prod.groupby("category")}
c["product_id"] = [rng.choice(by_cat[k]) for k in cat_draw]
c = c.merge(prod[["product_id", "brand", "tier", "quality", "category", "price", "size", "has_fragrance", "n_actives", "spf", "dos_nominal"]],
            on="product_id", how="left")
c["n_items"] = 1 + rng.poisson(0.5, N)
extra = np.array([rng.choice(prod.price.values, k - 1).sum() if k > 1 else 0 for k in c.n_items])
c["gross_value"] = c.price + extra
c["first_order_value"] = (c.gross_value * (1 - c.discount_pct / 100)).round(2)
c["sessions_before"] = 1 + rng.negative_binomial(2, .5, N)
lag = np.where(rng.random(N) < .55, 0, rng.exponential(4, N))
c["consideration_lag_days"] = np.round(lag, 1)
c.loc[rng.random(N) < .06, "consideration_lag_days"] = np.nan  # tracking loss

# personal usage noise -> true days of supply
c["dos_true"] = c.dos_nominal * rng.lognormal(0, .25, N)
S = rng.normal(0, 1, N) + c.quality.values  # latent satisfaction

# ---------------- repeat process ----------------
ch_eff = c.channel.map({"organic_search": .15, "paid_social": -.45, "email": .35, "referral": .40, "direct": .20}).values
cat_eff = c.category.map({"cleanser": .35, "moisturizer": .30, "serum": 0, "sunscreen": .10, "mask": -.40, "toner": .10, "eye_cream": -.20, "lip_care": .15}).values
dev_eff = c.device.map({"mobile": 0, "desktop": .05, "app": .35}).values
lv = np.log(c.first_order_value.clip(lower=3))
z_val = (lv - lv.mean()) / lv.std()
dos_eff = np.where(c.dos_true <= 75, .8, np.where(c.dos_true <= 120, .3, -.2))
lag_f = np.nan_to_num(c.consideration_lag_days.values, nan=0)
eta = (ch_eff + cat_eff + dev_eff + .25 * z_val.values + dos_eff + .55 * S
       - .10 * c.discount_used.values - .25 * ((c.channel == "paid_social") & (c.discount_used == 1)).values
       - .30 * c.promo_window.values + .30 * (c.n_items >= 2).values
       + .07 * np.log1p(c.sessions_before - 1) + .04 * np.log1p(lag_f)
       + .10 * c.n_actives.values - (c.tier == "premium").values * .10)
T = np.maximum(7, np.ceil(c.dos_true * .9 * rng.lognormal(0, .5, N))).astype(int)
u = rng.random(N)

def mean_rep90(b):
    p = 1 / (1 + np.exp(-(eta + b)))
    return ((u < p) & (T <= 90)).mean()

lo, hi = -6, 3
for _ in range(40):
    mid = (lo + hi) / 2
    if mean_rep90(mid) < .24: lo = mid
    else: hi = mid
b0 = (lo + hi) / 2
p_ever = 1 / (1 + np.exp(-(eta + b0)))
ever = u < p_ever
c["true_p_ever"] = p_ever
c["T_second"] = np.where(ever, T, np.nan)
c["follow_up_days"] = (OBS_END - c.first_date).dt.days
c["event_observed"] = (ever & (T <= c.follow_up_days)).astype(int)
c["duration"] = np.where(c.event_observed == 1, T, c.follow_up_days).astype(int)
c["mature90"] = (c.follow_up_days >= 90).astype(int)
c["repeat90"] = (ever & (T <= 90)).astype(int)
c["true_p90"] = p_ever * np.array([(T_i <= 90) for T_i in T]).astype(float)  # (realised T; oracle ceiling)

# ---------------- reviews ----------------
rev_p = np.clip(.07 + .08 * (np.abs(S) > 1), 0, 1)
has_rev = rng.random(N) < rev_p
rating = np.clip(np.round(3.7 + .9 * S + rng.normal(0, .6, N)), 1, 5).astype(int)
pos = ["love it", "works great", "gentle and effective", "skin feels soft", "will repurchase", "great texture", "absorbs quickly", "noticeable glow"]
neg = ["broke me out", "irritated my skin", "too greasy", "didn't notice a difference", "strong smell", "disappointed", "burning sensation", "waste of money"]
neu = ["okay product", "fine for the price", "average"]
size_p = ["bottle is tiny", "ran out in a few weeks", "wish it was bigger"]
texts, irr, sz = [], [], []
for i in range(N):
    if not has_rev[i]:
        texts.append(None); irr.append(np.nan); sz.append(np.nan); continue
    r = rating[i]
    parts = list(rng.choice(pos if r >= 4 else (neg if r <= 2 else neu), 2, replace=False))
    if rng.random() < (.10 if r >= 3 else .25): parts.append(rng.choice(["irritated my skin", "burning sensation", "broke me out"]))
    if rng.random() < .12: parts.append(rng.choice(size_p))
    t = ", ".join(parts)
    texts.append(t)
    irr.append(int(any(k in t for k in ["irritat", "burning", "broke me out"])))
    sz.append(int(any(k in t for k in ["tiny", "ran out", "bigger"])))
c["review_rating"] = np.where(has_rev, rating, np.nan)
c["review_text"] = texts
c["review_day"] = np.where(has_rev, rng.integers(5, 14, N), np.nan)
c["review_irritation"] = irr
c["review_size_complaint"] = sz

c.to_pickle("customers.pkl")
prod.to_pickle("products.pkl")
print(c.shape, "repeat90 (mature):", c[c.mature90 == 1].repeat90.mean().round(4), "mature n:", c.mature90.sum())
print("intercept", round(b0, 3))
