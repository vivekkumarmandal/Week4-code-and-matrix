import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")

TEAL, ROSE, GOLD, NAVY, GREY = "#2A6F6B", "#C25B7A", "#E0A458", "#34495E", "#9AA5B1"
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "axes.titleweight": "bold", "axes.titlesize": 11})
M = {}  # metrics
c = pd.read_pickle("customers.pkl")
prod = pd.read_pickle("products.pkl")
mat = c[c.mature90 == 1].copy()

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return ctr - h, ctr + h

# ============ 1. overview ============
M["n_customers"] = len(c); M["n_mature"] = len(mat); M["n_products"] = len(prod); M["n_brands"] = prod.brand.nunique()
M["n_reviews"] = int(c.review_rating.notna().sum())
M["review_rate"] = c.review_rating.notna().mean()
M["lag_missing"] = c.consideration_lag_days.isna().mean()
M["repeat_mature"] = mat.repeat90.mean()
lo, hi = wilson(mat.repeat90.sum(), len(mat)); M["repeat_ci"] = [lo, hi]
M["repeat_all_naive"] = c.repeat90.mean()
M["obs_naive_all"] = c.event_observed.mean()  # naive: share with an observed 2nd order, all customers
M["first_date_range"] = [str(c.first_date.min().date()), str(c.first_date.max().date())]

# ============ 2. univariate ============
v = c.first_order_value
M["val"] = dict(mean=v.mean(), median=v.median(), sd=v.std(), skew=stats.skew(v), skew_log=stats.skew(np.log(v)),
                p95=v.quantile(.95), p99=v.quantile(.99), max=v.max(), kurt=stats.kurtosis(v))
q1, q3 = v.quantile([.25, .75]); iqr = q3 - q1
M["val"]["iqr_outlier_share"] = float(((v > q3 + 1.5 * iqr)).mean())
lv = np.log(v); z = (lv - lv.mean()) / lv.std()
M["val"]["logz_outlier_share"] = float((np.abs(z) > 3).mean())
M["sessions"] = dict(mean=c.sessions_before.mean(), median=c.sessions_before.median(), skew=stats.skew(c.sessions_before),
                     p_one=(c.sessions_before == 1).mean(), skew_log=stats.skew(np.log1p(c.sessions_before)))
M["rating"] = c.review_rating.value_counts(normalize=True).sort_index().to_dict()
M["rating_mean"] = c.review_rating.mean()
M["discount_share"] = c.discount_used.mean()
M["items"] = c.n_items.value_counts(normalize=True).sort_index().to_dict()

fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
ax[0].hist(v.clip(upper=v.quantile(.995)), bins=50, color=TEAL); ax[0].set_title("First order value (USD)"); ax[0].set_xlabel("raw"); ax[0].axvline(v.median(), color=ROSE, ls="--", lw=1)
ax[1].hist(np.log(v), bins=50, color=GOLD); ax[1].set_title("log(first order value)"); ax[1].set_xlabel("log scale")
ax[2].hist(c.sessions_before.clip(upper=15), bins=np.arange(.5, 16.5, 1), color=NAVY); ax[2].set_title("Sessions before first order"); ax[2].set_xlabel("sessions (capped at 15)")
rt = c.review_rating.value_counts().sort_index()
ax[3].bar(rt.index, rt.values, color=ROSE); ax[3].set_title("Review ratings"); ax[3].set_xlabel("stars")
for a in ax: a.set_ylabel("")
plt.tight_layout(); plt.savefig("figs/f1_distributions.png"); plt.close()

# ============ 3. repeat rate by segment ============
def seg(col, d=mat):
    g = d.groupby(col).repeat90.agg(["sum", "count"]); g["rate"] = g["sum"] / g["count"]
    g["lo"], g["hi"] = zip(*[wilson(k, n) for k, n in zip(g["sum"], g["count"])])
    return g.sort_values("rate")
ch, ca, dv = seg("channel"), seg("category"), seg("device")
for name, g in [("channel", ch), ("category", ca), ("device", dv)]:
    M["seg_" + name] = {k: dict(rate=float(r.rate), n=int(r["count"]), lo=float(r.lo), hi=float(r.hi)) for k, r in g.iterrows()}
def cramers(col):
    t = pd.crosstab(mat[col], mat.repeat90); chi2, p, dof, _ = stats.chi2_contingency(t)
    return dict(chi2=chi2, p=p, dof=dof, V=np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))
M["chi_channel"], M["chi_category"], M["chi_device"] = cramers("channel"), cramers("category"), cramers("device")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, g, t, col in [(ax[0], ch, "Repeat rate by acquisition channel", TEAL), (ax[1], ca, "Repeat rate by first-order category", ROSE)]:
    a.barh(g.index, g.rate * 100, xerr=[(g.rate - g.lo) * 100, (g.hi - g.rate) * 100], color=col, ecolor=NAVY, capsize=2)
    a.axvline(M["repeat_mature"] * 100, color=NAVY, ls="--", lw=1); a.set_title(t); a.set_xlabel("90-day repeat rate (%) with 95% CI")
    for i, (r, n) in enumerate(zip(g.rate, g["count"])): a.text(r * 100 + 3.2, i, f"n={n:,}", va="center", fontsize=7, color=GREY)
plt.tight_layout(); plt.savefig("figs/f2_segments.png"); plt.close()

# ============ 4. discount: naive vs adjusted (Simpson-type reversal check) ============
d1, d0 = mat[mat.discount_used == 1], mat[mat.discount_used == 0]
M["disc"] = dict(n1=len(d1), n0=len(d0), r1=d1.repeat90.mean(), r0=d0.repeat90.mean())
tab = np.array([[d1.repeat90.sum(), len(d1) - d1.repeat90.sum()], [d0.repeat90.sum(), len(d0) - d0.repeat90.sum()]])
M["disc"]["crude_or"] = (tab[0, 0] * tab[1, 1]) / (tab[0, 1] * tab[1, 0])
M["disc"]["chi2_p"] = stats.chi2_contingency(tab)[1]
num = den = 0; strata = {}
for chn, g in mat.groupby("channel"):
    a = ((g.discount_used == 1) & (g.repeat90 == 1)).sum(); b = ((g.discount_used == 1) & (g.repeat90 == 0)).sum()
    cc = ((g.discount_used == 0) & (g.repeat90 == 1)).sum(); d = ((g.discount_used == 0) & (g.repeat90 == 0)).sum(); n = len(g)
    num += a * d / n; den += b * cc / n
    strata[chn] = dict(r_disc=a / (a + b), r_nodisc=cc / (cc + d), n_disc=int(a + b), n_nodisc=int(cc + d))
M["disc"]["mh_or"] = num / den; M["disc"]["strata"] = strata
share = mat.groupby("channel").discount_used.mean().to_dict(); M["disc"]["share_by_channel"] = share

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 2.4]})
ax[0].bar(["No discount", "Discount"], [M["disc"]["r0"] * 100, M["disc"]["r1"] * 100], color=[TEAL, ROSE]); ax[0].set_title("Crude comparison"); ax[0].set_ylabel("90-day repeat rate (%)")
for i, vv in enumerate([M["disc"]["r0"], M["disc"]["r1"]]): ax[0].text(i, vv * 100 + .3, f"{vv*100:.1f}%", ha="center", fontsize=9)
chs = list(strata.keys()); x = np.arange(len(chs)); wd = .38
ax[1].bar(x - wd / 2, [strata[k]["r_nodisc"] * 100 for k in chs], wd, color=TEAL, label="No discount")
ax[1].bar(x + wd / 2, [strata[k]["r_disc"] * 100 for k in chs], wd, color=ROSE, label="Discount")
ax[1].set_xticks(x); ax[1].set_xticklabels([k.replace("_", "\n") for k in chs], fontsize=8); ax[1].set_ylim(0, 40); ax[1].legend(frameon=False, ncol=2, loc="upper left"); ax[1].set_title("Same comparison within each channel")
ax[0].set_ylim(0, 32)
plt.tight_layout(); plt.savefig("figs/f3_discount.png"); plt.close()

# ============ 5. survival (Kaplan-Meier, log-rank) ============
def km(t, e):
    df = pd.DataFrame({"t": t, "e": e}); ev = df.groupby("t").agg(d=("e", "sum"), n=("e", "size")).sort_index()
    at_risk = len(df) - ev.n.cumsum().shift(fill_value=0)
    S = np.cumprod(1 - ev.d / at_risk); return ev.index.values, S.values
def S_at(ts, S, x):
    i = np.searchsorted(ts, x, side="right") - 1
    return 1.0 if i < 0 else S[i]
def logrank(t, e, g):
    df = pd.DataFrame({"t": t, "e": e, "g": g}); times = np.sort(df[df.e == 1].t.unique()); O = E = V = 0
    for tt in times:
        risk = df[df.t >= tt]; n = len(risk); n1 = (risk.g == 1).sum(); dd = ((df.t == tt) & (df.e == 1)).sum(); d1 = ((df.t == tt) & (df.e == 1) & (df.g == 1)).sum()
        O += d1; E += dd * n1 / n
        if n > 1: V += dd * (n1 / n) * (1 - n1 / n) * (n - dd) / (n - 1)
    chi = (O - E) ** 2 / V; return chi, 1 - stats.chi2.cdf(chi, 1)
t_all, e_all = c.duration.clip(upper=180).values, c.event_observed.values
# right-censor at 180 days for display
e_all = np.where(c.duration > 180, 0, e_all)
grp_disc = c.discount_used.values
cons = c.category.isin(["cleanser", "moisturizer", "toner", "lip_care", "sunscreen"]).astype(int).values
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
M["km"] = {}
for a, (lab, g, names, cols) in zip(ax, [("By discount use", grp_disc, ["No discount", "Discount"], [TEAL, ROSE]),
                                         ("By product type", cons, ["Treatment (serum, mask, eye cream)", "Daily-use (cleanser, moisturiser, ...)"], [GOLD, NAVY])]):
    pass
panels = [("Discount use", grp_disc, ["No discount", "Discount"], [TEAL, ROSE]),
          ("Product type", cons, ["Serum / mask / eye cream", "Daily-use basics"], [GOLD, NAVY]),
          ("Days-of-supply band", np.digitize(c.dos_nominal, [60, 90]), ["<60 d", "60-90 d", ">90 d"], [ROSE, TEAL, NAVY])]
for a, (lab, g, names, cols) in zip(ax, panels):
    M["km"][lab] = {}
    for k, nm, col in zip(sorted(np.unique(g)), names, cols):
        idx = g == k; ts, S = km(t_all[idx], e_all[idx])
        xs = np.arange(0, 181); a.step(xs, [1 - S_at(ts, S, x) for x in xs], where="post", color=col, label=nm, lw=1.8)
        M["km"][lab][nm] = {str(h): 1 - S_at(ts, S, h) for h in (30, 60, 90, 180)}
    a.axvline(90, color=GREY, ls=":", lw=1); a.set_title(lab); a.set_xlabel("days since first order"); a.legend(frameon=False, fontsize=7, loc="upper left")
ax[0].set_ylabel("cumulative share with 2nd order")
plt.tight_layout(); plt.savefig("figs/f4_km.png"); plt.close()
M["logrank_disc"] = dict(zip(["chi2", "p"], logrank(t_all, e_all, grp_disc)))
M["logrank_type"] = dict(zip(["chi2", "p"], logrank(t_all, e_all, cons)))
M["time_to_second_median_days"] = float(c.loc[c.event_observed == 1, "duration"].median())

# ============ 6. cohorts ============
c["cohort"] = c.first_date.dt.to_period("M").astype(str)
rows = {}
for k, g in c.groupby("cohort"):
    ts, S = km(g.duration.values, g.event_observed.values)
    rows[k] = {h: 1 - S_at(ts, S, h) for h in (30, 60, 90)}; rows[k]["n"] = len(g)
coh = pd.DataFrame(rows).T; M["cohort"] = coh.to_dict("index")
fig, ax = plt.subplots(figsize=(5.8, 3.4))
hm = coh[[30, 60, 90]] * 100; hm.columns = ["by day 30", "by day 60", "by day 90"]
mfu = c.groupby("cohort").follow_up_days.median()
mask = pd.DataFrame({col: [mfu[i] < h for i in hm.index] for col, h in zip(hm.columns, (30, 60, 90))}, index=hm.index)
hm = hm.where(~mask).dropna(how="all")  # hide cells where the median customer has less follow-up than the horizon
M["cohort_median_followup"] = mfu.to_dict()
sns.heatmap(hm, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "% with 2nd order"}, ax=ax, linewidths=.5, annot_kws={"fontsize": 9})
ax.set_ylabel("first-purchase month"); ax.set_title("Cumulative repeat share by cohort (Kaplan-Meier)")
plt.tight_layout(); plt.savefig("figs/f5_cohort.png"); plt.close()

# ============ 7. time patterns ============
wk = c.set_index("first_date").resample("W").size()
M["peak_week"] = [str(wk.idxmax().date()), int(wk.max())]; M["median_week"] = float(wk.median())
bf = mat.groupby("promo_window").repeat90.agg(["mean", "count"]); M["promo"] = {int(k): dict(rate=float(r["mean"]), n=int(r["count"])) for k, r in bf.iterrows()}
M["promo_p"] = stats.chi2_contingency(pd.crosstab(mat.promo_window, mat.repeat90))[1]
hr = mat.groupby(pd.cut(mat.hour, [-1, 5, 11, 17, 21, 23], labels=["0-5", "6-11", "12-17", "18-21", "22-23"])).repeat90.agg(["mean", "count"])
M["hour_bands"] = {str(k): dict(rate=float(r["mean"]), n=int(r["count"])) for k, r in hr.iterrows()}
M["hour_p"] = stats.chi2_contingency(pd.crosstab(pd.cut(mat.hour, [-1, 5, 11, 17, 21, 23]), mat.repeat90))[1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].plot(wk.index, wk.values, color=TEAL, lw=2); ax[0].set_title("New customers per week"); ax[0].fill_between(wk.index, wk.values, color=TEAL, alpha=.12)
ax[0].annotate("Black Friday week", (wk.idxmax(), wk.max()), xytext=(10, -22), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
ax[1].bar(["Normal weeks", "Black Friday window"], [M["promo"][0]["rate"] * 100, M["promo"][1]["rate"] * 100], color=[TEAL, ROSE]); ax[1].set_title("90-day repeat rate by acquisition window"); ax[1].set_ylabel("%")
for i, k in enumerate([0, 1]): ax[1].text(i, M["promo"][k]["rate"] * 100 + .3, f"{M['promo'][k]['rate']*100:.1f}%  (n={M['promo'][k]['n']:,})", ha="center", fontsize=8)
import matplotlib.dates as mdates
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax[0].xaxis.set_major_locator(mdates.MonthLocator()); ax[1].set_ylim(0, 31)
plt.tight_layout(); plt.savefig("figs/f6_time.png"); plt.close()

# ============ 8. days of supply ============
mat["dos_band"] = pd.cut(mat.dos_nominal, [0, 45, 60, 75, 90, 120, 400], labels=["<45", "45-60", "60-75", "75-90", "90-120", ">120"])
db = mat.groupby("dos_band", observed=True).repeat90.agg(["mean", "count"]); M["dos_bands"] = {str(k): dict(rate=float(r["mean"]), n=int(r["count"])) for k, r in db.iterrows()}
M["spearman_dos"] = dict(zip(["rho", "p"], stats.spearmanr(mat.dos_nominal, mat.repeat90)))
t2 = c.loc[c.event_observed == 1]
M["gap_median"] = float(t2.duration.median())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].bar(db.index.astype(str), db["mean"] * 100, color=TEAL); ax[0].set_title("Repeat rate by days of supply"); ax[0].set_xlabel("nominal days of supply of first product"); ax[0].set_ylabel("%")
for i, vv in enumerate(db["mean"]): ax[0].text(i, vv * 100 + .3, f"{vv*100:.1f}", ha="center", fontsize=8)
ax[1].hist(t2.duration.clip(upper=180), bins=45, color=GOLD); ax[1].axvline(90, color=NAVY, ls="--", lw=1); ax[1].set_title("Gap between first and second order"); ax[1].set_xlabel("days (observed repeaters)")
plt.tight_layout(); plt.savefig("figs/f7_dos.png"); plt.close()

# ============ 9. correlation and multicollinearity ============
num_cols = ["first_order_value", "price", "n_items", "sessions_before", "consideration_lag_days", "discount_pct", "dos_nominal", "n_actives", "hour", "repeat90"]
cm = mat[num_cols].corr(method="spearman")
M["corr_value_price"] = cm.loc["first_order_value", "price"]; M["corr_target"] = cm["repeat90"].drop("repeat90").round(3).to_dict()
fig, ax = plt.subplots(figsize=(6.6, 5.2))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"fontsize": 7}, cbar_kws={"shrink": .75}); ax.set_title("Spearman correlation (mature cohort)")
plt.tight_layout(); plt.savefig("figs/f8_corr.png"); plt.close()
def vif(df):
    out = {}
    for col in df.columns:
        y = df[col].values; X = df.drop(columns=col).values; X1 = np.c_[np.ones(len(X)), X]
        beta = np.linalg.lstsq(X1, y, rcond=None)[0]; r2 = 1 - ((y - X1 @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum(); out[col] = 1 / (1 - r2)
    return out
vd = mat[["first_order_value", "price", "n_items", "discount_pct", "dos_nominal", "sessions_before"]].astype(float)
M["vif"] = vif(vd)

# ============ 10. feature engineering ============
c["cat_median_price"] = c.groupby("category").price.transform("median")
c["is_weekend"] = (c.dow >= 5).astype(int)
c["log_value"] = np.log(c.first_order_value)
g = c.groupby("category").log_value
c["value_z_in_cat"] = (c.log_value - g.transform("mean")) / g.transform("std")
c["price_pct_in_cat"] = c.groupby("category").price.rank(pct=True)
c["log_sessions"] = np.log1p(c.sessions_before - 1)
c["lag_missing"] = c.consideration_lag_days.isna().astype(int)
c["lag_imputed"] = c.consideration_lag_days.fillna(c.consideration_lag_days.median())
c["log_lag"] = np.log1p(c.lag_imputed)
c["hour_sin"] = np.sin(2 * np.pi * c.hour / 24); c["hour_cos"] = np.cos(2 * np.pi * c.hour / 24)
c["multi_item"] = (c.n_items >= 2).astype(int)
c["is_premium"] = (c.tier == "premium").astype(int)
c["frag"] = c.has_fragrance.astype(int)
c["dos_feat"] = c.dos_nominal  # nominal: pack size / average category usage (no personal info needed)
c["dos_le75"] = (c.dos_feat <= 75).astype(int); c["dos_le120"] = (c.dos_feat <= 120).astype(int)
c["replen_due_in_window"] = (c.dos_feat * .9 <= 90).astype(int)
c["paid_social"] = (c.channel == "paid_social").astype(int)
c["disc_x_paid"] = c.discount_used * c.paid_social
c["disc_x_depth_paid"] = c.discount_pct * c.paid_social / 30
c["app"] = (c.device == "app").astype(int)
c["value_x_daily"] = c.log_value * c.category.isin(["cleanser", "moisturizer", "toner"]).astype(int)
# Day-14 review features
c["has_review"] = c.review_rating.notna().astype(int)
c["rev_rating"] = c.review_rating.fillna(0)
pos_w = ["love", "great", "gentle", "soft", "repurchase", "glow", "effective", "absorbs", "texture"]
neg_w = ["broke", "irritat", "greasy", "disappoint", "burning", "waste", "strong smell", "didn't notice"]
def sent(t):
    if t is None or (isinstance(t, float) and np.isnan(t)): return 0
    return sum(w in t for w in pos_w) - sum(w in t for w in neg_w)
c["rev_sent"] = c.review_text.map(sent)
c["rev_irr"] = c.review_irritation.fillna(0); c["rev_size"] = c.review_size_complaint.fillna(0)

# brand target encoding (out-of-fold, smoothed) computed on training period only
SPLIT = pd.Timestamp("2019-11-08")
train = c[(c.mature90 == 1) & (c.first_date < SPLIT)].copy()
test = c[(c.mature90 == 1) & (c.first_date >= SPLIT)].copy()
M["n_train"], M["n_test"] = len(train), len(test)
M["rate_train"], M["rate_test"] = train.repeat90.mean(), test.repeat90.mean()
def smooth_te(tr, col, m=50):
    gm = tr.repeat90.mean(); st = tr.groupby(col).repeat90.agg(["sum", "count"]); return ((st["sum"] + m * gm) / (st["count"] + m)), gm
def oof_te(df, col, m=50, k=5, seed=1):
    out = pd.Series(np.nan, index=df.index); idx = np.random.default_rng(seed).permutation(len(df)); folds = np.array_split(idx, k)
    for f in folds:
        trn = df.iloc[np.setdiff1d(idx, f)]; mp, gm = smooth_te(trn, col, m); out.iloc[f] = df.iloc[f][col].map(mp).fillna(gm).values
    return out
train["brand_te"] = oof_te(train, "brand"); mp, gm = smooth_te(train, "brand"); test["brand_te"] = test.brand.map(mp).fillna(gm)
# naive (leaky) TE for demonstration: encode with full-train means, evaluate on train
naive_mp = train.groupby("brand").repeat90.mean(); train["brand_te_naive"] = train.brand.map(naive_mp)
M["te"] = dict(auc_naive_train=roc_auc_score(train.repeat90, train.brand_te_naive), auc_oof_train=roc_auc_score(train.repeat90, train.brand_te),
               auc_test=roc_auc_score(test.repeat90, test.brand_te), brand_spread=[float(mp.min()), float(mp.max())], n_brands=int(len(mp)))
# high-cardinality demo: product_id (404 levels)
train["prod_te_naive"] = train.product_id.map(train.groupby("product_id").repeat90.mean())
train["prod_te_oof"] = oof_te(train, "product_id", m=20)
mp2, gm2 = smooth_te(train, "product_id", m=20); test["prod_te"] = test.product_id.map(mp2).fillna(gm2)
M["te"]["prod"] = dict(levels=int(train.product_id.nunique()), median_n=float(train.groupby("product_id").size().median()),
    auc_naive_train=roc_auc_score(train.repeat90, train.prod_te_naive), auc_oof_train=roc_auc_score(train.repeat90, train.prod_te_oof), auc_test=roc_auc_score(test.repeat90, test.prod_te))
# brand sample sizes
bs = train.groupby("brand").size(); M["te"]["brand_n_min"], M["te"]["brand_n_median"], M["te"]["brand_n_max"] = int(bs.min()), float(bs.median()), int(bs.max())

# --- encoding baselines
base_num = ["first_order_value", "discount_used", "n_items"]
def onehot(df, cols, ref=None):
    d = pd.get_dummies(df[cols].astype(str), dtype=float); return d
oh_cols = ["channel", "device", "category"]
all_oh = onehot(pd.concat([train, test]), oh_cols); oh_names = list(all_oh.columns)
def mk(df, groups):
    X = pd.DataFrame(index=df.index)
    X[base_num] = df[base_num].astype(float)
    X = X.join(all_oh.loc[df.index] if False else onehot(df, oh_cols).reindex(columns=oh_names, fill_value=0.0))
    if "transform" in groups: X["log_value"] = df.log_value; X["value_z_in_cat"] = df.value_z_in_cat; X["price_pct_in_cat"] = df.price_pct_in_cat; X["log_sessions"] = df.log_sessions
    if "interact" in groups: X["disc_x_paid"] = df.disc_x_paid; X["disc_x_depth_paid"] = df.disc_x_depth_paid; X["multi_item"] = df.multi_item; X["value_x_daily"] = df.value_x_daily; X["app"] = df.app
    if "dos" in groups: X["dos_feat"] = df.dos_feat; X["dos_le75"] = df.dos_le75; X["dos_le120"] = df.dos_le120; X["replen_due_in_window"] = df.replen_due_in_window
    if "time" in groups: X["hour_sin"] = df.hour_sin; X["hour_cos"] = df.hour_cos; X["is_weekend"] = df.is_weekend; X["promo_window"] = df.promo_window
    if "behav" in groups: X["log_lag"] = df.log_lag; X["lag_missing"] = df.lag_missing
    if "brand" in groups: X["brand_te"] = df.brand_te; X["is_premium"] = df.is_premium
    if "product" in groups: X["n_actives"] = df.n_actives; X["frag"] = df.frag; X["spf"] = df.spf
    if "review" in groups: X["has_review"] = df.has_review; X["rev_rating"] = df.rev_rating; X["rev_sent"] = df.rev_sent; X["rev_irr"] = df.rev_irr; X["rev_size"] = df.rev_size
    return X
def lift_at(y, p, frac=.1):
    k = int(len(y) * frac); o = np.argsort(-p)[:k]; return y[o].mean() / y.mean()
def fit_eval(groups, model="hgb", tr=train, te=test, seed=0):
    Xtr, Xte = mk(tr, groups), mk(te, groups); ytr, yte = tr.repeat90.values, te.repeat90.values
    if model == "lr":
        sc = StandardScaler().fit(Xtr); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), ytr); p = m.predict_proba(sc.transform(Xte))[:, 1]
    else:
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=.06, max_iter=250, l2_regularization=1.0, min_samples_leaf=60, random_state=seed).fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
    return dict(auc=roc_auc_score(yte, p), pr=average_precision_score(yte, p), brier=brier_score_loss(yte, p), lift10=lift_at(yte, p)), p, m, Xte

def boot_auc(y, p, B=300, seed=7, p2=None):
    r = np.random.default_rng(seed); a = []; d = []
    for _ in range(B):
        i = r.integers(0, len(y), len(y)); a.append(roc_auc_score(y[i], p[i]))
        if p2 is not None: d.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5]), (np.percentile(d, [2.5, 97.5]) if p2 is not None else None)

yte = test.repeat90.values
models = {}
res_b_lr, p_b_lr, _, _ = fit_eval([], "lr"); res_b_hgb, p_b_hgb, _, _ = fit_eval([], "hgb")
G0 = ["transform", "interact", "dos", "time", "behav", "brand", "product"]
res_e_lr, p_e_lr, _, _ = fit_eval(G0, "lr"); res_e_hgb, p_e_hgb, m_e, X_e = fit_eval(G0, "hgb")
for nm, r, p in [("Baseline LR", res_b_lr, p_b_lr), ("Baseline HGB", res_b_hgb, p_b_hgb), ("Engineered LR", res_e_lr, p_e_lr), ("Engineered HGB", res_e_hgb, p_e_hgb)]:
    ci, _ = boot_auc(yte, p, 200); r["auc_lo"], r["auc_hi"] = float(ci[0]), float(ci[1]); models[nm] = r
_, dci = boot_auc(yte, p_b_lr, 300, p2=p_e_lr); M["delta_lr_ci"] = [float(dci[0]), float(dci[1])]
_, dci2 = boot_auc(yte, p_b_hgb, 300, p2=p_e_hgb); M["delta_hgb_ci"] = [float(dci2[0]), float(dci2[1])]
M["models"] = models

# Day-14 model: only customers who have not already repeated by day 14
tr14, te14 = train[~(train.T_second <= 14)], test[~(test.T_second <= 14)]
M["n_test14"] = len(te14); M["day14_excluded"] = int(len(test) - len(te14))
r14_no, p14_no, _, _ = fit_eval(G0, "hgb", tr14, te14)
r14, p14, _, _ = fit_eval(G0 + ["review"], "hgb", tr14, te14)
ci, dci = boot_auc(te14.repeat90.values, p14_no, 300, p2=p14); r14["auc_lo"], r14["auc_hi"] = float(ci[0]), float(ci[1]); M["delta_day14_ci"] = [float(dci[0]), float(dci[1])]
M["day14_no_review"], M["day14_review"] = r14_no, r14

# incremental feature-group ablation (HGB)
steps = [("Baseline fields only", []), ("+ transforms (log, in-category z, price percentile)", ["transform"]), ("+ interactions (discount x paid social, multi-item, app)", ["transform", "interact"]),
         ("+ days-of-supply features", ["transform", "interact", "dos"]), ("+ time and promo-window features", ["transform", "interact", "dos", "time"]),
         ("+ consideration behaviour", ["transform", "interact", "dos", "time", "behav"]), ("+ brand target encoding and tier", ["transform", "interact", "dos", "time", "behav", "brand"]),
         ("+ product attributes (actives, fragrance, SPF)", G0)]
abl = []
for nm, gp in steps:
    r, p, _, _ = fit_eval(gp, "hgb"); abl.append(dict(step=nm, auc=r["auc"], pr=r["pr"], lift10=r["lift10"], n_feat=int(mk(test, gp).shape[1])))
M["ablation"] = abl
# leave-one-group-out from the full day-0 set
logo = []
for gp in G0:
    r, _, _, _ = fit_eval([x for x in G0 if x != gp], "hgb"); logo.append(dict(group=gp, auc_without=r["auc"], drop=res_e_hgb["auc"] - r["auc"]))
M["logo"] = logo
# oracle ceiling (true generating probability)
c["oracle_p90"] = c.true_p_ever * stats.norm.cdf(np.log(100 / c.dos_true) / 0.5)
test["oracle_p90"] = c.loc[test.index, "oracle_p90"]
M["oracle_auc"] = roc_auc_score(yte, test.oracle_p90)

# permutation importance
sub = test.sample(6000, random_state=3); Xs = mk(sub, G0)
pi = permutation_importance(m_e, Xs, sub.repeat90, scoring="roc_auc", n_repeats=5, random_state=0)
imp = pd.Series(pi.importances_mean, index=Xs.columns).sort_values(ascending=False); M["perm_imp"] = imp.head(12).round(4).to_dict()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
top = imp.head(10)[::-1]; ax[0].barh(top.index, top.values, color=TEAL); ax[0].set_title("Permutation importance (drop in AUC)"); ax[0].tick_params(axis="y", labelsize=8)
ab = pd.DataFrame(abl); ax[1].plot(range(len(ab)), ab.auc, marker="o", color=ROSE, lw=2); ax[1].set_xticks(range(len(ab))); ax[1].set_xticklabels(["base", "+transf.", "+interact.", "+supply", "+time", "+behav.", "+brand", "+product"], rotation=35, fontsize=8)
ax[1].set_title("Test AUC as feature groups are added"); ax[1].set_ylabel("ROC-AUC")
for i, vv in enumerate(ab.auc): ax[1].text(i, vv + .0015, f"{vv:.3f}", ha="center", fontsize=7)
plt.tight_layout(); plt.savefig("figs/f9_features.png"); plt.close()

# gains/lift
def gain(y, p):
    o = np.argsort(-p); cs = np.cumsum(y[o]) / y.sum(); return np.arange(1, len(y) + 1) / len(y), cs
fig, ax = plt.subplots(figsize=(5.2, 3.8))
for nm, p, col in [("Baseline LR", p_b_lr, GREY), ("Engineered HGB", p_e_hgb, ROSE)]:
    xg, yg = gain(yte, p); ax.plot(xg, yg, color=col, lw=2, label=nm)
ax.plot([0, 1], [0, 1], color=NAVY, ls=":", label="Random"); ax.set_xlabel("share of customers contacted (highest score first)"); ax.set_ylabel("share of repeaters captured"); ax.legend(frameon=False); ax.set_title("Cumulative gains (test set)")
plt.tight_layout(); plt.savefig("figs/f10_gains.png"); plt.close()
M["gain20"] = {nm: float(gain(yte, p)[1][int(.2 * len(yte)) - 1]) for nm, p in [("base", p_b_lr), ("eng", p_e_hgb)]}
M["gain30"] = {nm: float(gain(yte, p)[1][int(.3 * len(yte)) - 1]) for nm, p in [("base", p_b_lr), ("eng", p_e_hgb)]}

# calibration by decile
dec = pd.qcut(pd.Series(p_e_hgb).rank(method="first"), 10, labels=False)
cal = pd.DataFrame({"p": p_e_hgb, "y": yte, "d": dec}).groupby("d").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")); M["calibration"] = cal.round(4).to_dict("index")
M["ece"] = float((cal.n * (cal.pred - cal.obs).abs()).sum() / cal.n.sum())

# business scenario: replenishment reminder (assumption-labelled)
A = dict(budget_frac=.20, relative_uplift=.15, margin=12.0, cost=.30)
k = int(A["budget_frac"] * len(yte)); N_test = len(yte)
def scen(p, rule):
    o = rng_local.permutation(N_test)[:k] if rule == "random" else np.argsort(-p)[:k]
    inc = (test.oracle_p90.values[o] * A["relative_uplift"]).sum()  # expected extra repeat orders, judged against the simulation's true probabilities
    return dict(contacted=int(k), inc_orders=float(inc), net=float(inc * A["margin"] - k * A["cost"]))
rng_local = np.random.default_rng(5)
# 'p' used as the best available estimate of each customer's true probability
M["scenario"] = dict(assump=A, random=scen(p_e_hgb, "random"), model=scen(p_e_hgb, "model"))
# reminder timing: best moment = 0.8 * dos
M["reminder_day_by_cat"] = {k_: float(np.round(v_ * .8)) for k_, v_ in prod.groupby("category").dos_nominal.median().items()}

json.dump(M, open("metrics.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print(json.dumps({k: M[k] for k in ["n_customers", "n_mature", "repeat_mature", "repeat_ci", "models", "oracle_auc", "disc", "logrank_disc", "logrank_type", "te", "delta_lr_ci", "delta_hgb_ci", "day14_no_review", "day14_review", "delta_day14_ci", "scenario"]}, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
print(pd.DataFrame(abl)); print(pd.DataFrame(logo))
