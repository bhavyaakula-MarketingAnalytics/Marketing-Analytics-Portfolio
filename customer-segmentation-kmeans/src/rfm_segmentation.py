"""Customer segmentation and out-of-time validation on the public UCI Online Retail data.

Usage: python rfm_segmentation.py <path to "Online Retail.xlsx"> <output dir>
Data: UCI Machine Learning Repository, Online Retail (UK gift retailer, 2010-12-01 to 2011-12-09).
Public data, no employer information.
"""
import sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

SRC, OUT = sys.argv[1], sys.argv[2]
SEED = 42
stats = {}

# ---------- 1. Load and clean ----------
raw = pd.read_excel(SRC, engine="openpyxl")
stats["raw_rows"] = len(raw)
stats["raw_missing_customer_id"] = int(raw.CustomerID.isna().sum())
df = raw.dropna(subset=["CustomerID"]).copy()
df["CustomerID"] = df.CustomerID.astype(int)
n0 = len(df)
df = df.drop_duplicates()
stats["rows_with_id"] = n0
stats["exact_duplicates_removed"] = n0 - len(df)
df["InvoiceNo"] = df.InvoiceNo.astype(str)
df["is_cancel"] = df.InvoiceNo.str.startswith("C")
# keep real products only (5-digit stock codes, optional letter suffix); drops POST, D, M, DOT, BANK CHARGES, etc.
prod = df.StockCode.astype(str).str.match(r"^\d{5}[A-Za-z]*$")
stats["non_product_lines_removed"] = int((~prod).sum())
df = df[prod]
df = df[df.UnitPrice > 0]
df["Revenue"] = df.Quantity * df.UnitPrice
sales = df[(~df.is_cancel) & (df.Quantity > 0)].copy()
returns = df[df.is_cancel].copy()
stats["sales_lines"] = len(sales)
stats["cancellation_lines"] = len(returns)
stats["customers_with_sales"] = int(sales.CustomerID.nunique())
stats["first_date"] = str(sales.InvoiceDate.min())
stats["last_date"] = str(sales.InvoiceDate.max())

# ---------- 2. RFM ----------
def rfm_table(s, snapshot):
    s = s[s.InvoiceDate < snapshot]
    g = s.groupby("CustomerID")
    t = pd.DataFrame({
        "Recency": (snapshot - g.InvoiceDate.max()).dt.days,
        "Frequency": g.InvoiceNo.nunique(),          # distinct invoices, not line items
        "Tenure": (snapshot - g.InvoiceDate.min()).dt.days,
    })
    # Monetary = NET spend: sales minus cancelled/returned lines dated before the snapshot
    a = df[df.InvoiceDate < snapshot].groupby("CustomerID").Revenue.sum()
    t["Monetary"] = a.reindex(t.index).fillna(0.0).round(2)   # round to pence so float residue (e.g. 1e-13) from fully returned orders counts as zero
    return t[t.Monetary > 0]                         # drop customers who net to zero or less (returned everything)

def qscore(s):
    """1-4 score from the 25th/50th/75th percentile cut points. Tied values always land in the same bin
    (a tie at a cut point goes to the lower bin), so bins are not exactly equal in size."""
    q1, q2, q3 = s.quantile([0.25, 0.5, 0.75])
    return 1 + (s > q1).astype(int) + (s > q2).astype(int) + (s > q3).astype(int)

def score(t):
    t = t.copy()
    t["R"] = 5 - qscore(t.Recency)       # fewer days since last order = higher score (4 = most recent)
    t["F"] = qscore(t.Frequency)
    t["M"] = qscore(t.Monetary)
    return t

def segment(r, f):
    if r >= 4 and f >= 4: return "Champions"
    if r >= 3 and f >= 3: return "Loyal"
    if r >= 4 and f <= 2: return "Recent"
    if r <= 2 and f >= 3: return "At Risk"
    if r <= 2 and f <= 2: return "Hibernating"
    return "Needs Attention"

SEG_ORDER = ["Champions", "Loyal", "Recent", "Needs Attention", "At Risk", "Hibernating"]
snap_final = sales.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
_t = rfm_table(sales, snap_final)
stats["customers_excluded_net_spend_zero_or_less"] = int(sales.CustomerID.nunique() - len(_t))
rfm = score(_t)
rfm["Segment"] = [segment(r, f) for r, f in zip(rfm.R, rfm.F)]
stats["customers_segmented"] = len(rfm)
stats["snapshot_date"] = str(snap_final.date())
seg = rfm.groupby("Segment").agg(Customers=("R", "size"), Median_Recency_days=("Recency", "median"),
        Median_Frequency=("Frequency", "median"), Median_Monetary=("Monetary", "median"),
        Revenue=("Monetary", "sum")).reindex(SEG_ORDER)
seg["Pct_Customers"] = (100 * seg.Customers / seg.Customers.sum()).round(1)
seg["Pct_Revenue"] = (100 * seg.Revenue / seg.Revenue.sum()).round(1)
seg.round(1).to_csv(f"{OUT}/segment_summary.csv")
rfm.reset_index().to_csv(f"{OUT}/customer_rfm_segments.csv", index=False)

# ---------- 3. K-Means on log-scaled RFM, k chosen from a silhouette scan ----------
X = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].clip(lower=0))
Xs = StandardScaler().fit_transform(X)
scan = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
    scan.append({"k": k, "silhouette": round(float(silhouette_score(Xs, km.labels_)), 3), "inertia": round(float(km.inertia_), 1)})
scan = pd.DataFrame(scan)
scan.to_csv(f"{OUT}/kmeans_silhouette_scan.csv", index=False)
K = int(scan.loc[scan[scan.k >= 3].silhouette.idxmax(), "k"])   # best silhouette among k>=3 (k=2 is too coarse to act on)
assert K == 3, "cluster names below assume k=3"
km = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(Xs)

def name_clusters(t, labels):
    """Name the k=3 clusters from their profile: highest median spend, longest-lapsed, and the rest."""
    g = t.assign(L=labels).groupby("L").agg(Rec=("Recency", "median"), Mon=("Monetary", "median"))
    top, lapsed = g.Mon.idxmax(), g.Rec.idxmax()
    assert top != lapsed
    return {c: ("Core buyers" if c == top else "Lapsed low-spend" if c == lapsed else "Mid-value regulars") for c in g.index}
CL_ORDER = ["Core buyers", "Mid-value regulars", "Lapsed low-spend"]
cmap = name_clusters(rfm, km.labels_)
rfm["Cluster"] = km.labels_
rfm["Cluster_name"] = rfm.Cluster.map(cmap)
cl = rfm.groupby("Cluster_name").agg(Customers=("R", "size"), Median_Recency_days=("Recency", "median"),
        Median_Frequency=("Frequency", "median"), Median_Monetary=("Monetary", "median"),
        Revenue=("Monetary", "sum")).reindex(CL_ORDER)
cl["Pct_Customers"] = (100 * cl.Customers / cl.Customers.sum()).round(1)
cl["Pct_Revenue"] = (100 * cl.Revenue / cl.Revenue.sum()).round(1)
cl.round(1).to_csv(f"{OUT}/cluster_summary.csv")
stats["kmeans_k"] = K
stats["kmeans_silhouette"] = float(scan.loc[scan.k == K, "silhouette"].iloc[0])
rfm.reset_index().to_csv(f"{OUT}/customer_rfm_segments.csv", index=False)

# cluster profile (mean standardised log RFM) and agreement with the rule-based RFM segments
prof = pd.DataFrame(Xs, index=rfm.index, columns=["Recency", "Frequency", "Monetary"]).groupby(rfm.Cluster_name).mean().reindex(CL_ORDER)
prof.round(2).to_csv(f"{OUT}/kmeans_cluster_profile_zscores.csv")
xw = (100 * pd.crosstab(rfm.Segment, rfm.Cluster_name, normalize="index")).reindex(index=SEG_ORDER, columns=CL_ORDER).round(1)
xw.to_csv(f"{OUT}/rfm_segment_vs_kmeans_cluster_pct.csv")

# stability: same data with different seeds, and 80% subsamples used to re-fit then assign every customer
from sklearn.metrics import adjusted_rand_score
rs = np.random.default_rng(SEED)
ari_seed = [adjusted_rand_score(km.labels_, KMeans(n_clusters=K, n_init=10, random_state=s).fit(Xs).labels_) for s in range(100, 120)]
ari_sub = []
for _ in range(100):
    sub = rs.choice(len(Xs), int(0.8 * len(Xs)), replace=False)
    ks = KMeans(n_clusters=K, n_init=10, random_state=int(rs.integers(1e6))).fit(Xs[sub])
    ari_sub.append(adjusted_rand_score(km.labels_, ks.predict(Xs)))
stats["kmeans_ari_across_seeds_min"] = round(float(np.min(ari_seed)), 3)
stats["kmeans_ari_80pct_subsample_mean"] = round(float(np.mean(ari_sub)), 3)
stats["kmeans_ari_80pct_subsample_min"] = round(float(np.min(ari_sub)), 3)

# ---------- 4. Out-of-time validation ----------
H = 90
def snapshot_frame(snapshot):
    t = score(rfm_table(sales, snapshot))
    t["Segment"] = [segment(r, f) for r, f in zip(t.R, t.F)]
    end = snapshot + pd.Timedelta(days=H)
    fut_sales = sales[(sales.InvoiceDate >= snapshot) & (sales.InvoiceDate < end)]
    fut_all = df[(df.InvoiceDate >= snapshot) & (df.InvoiceDate < end)]
    t["Future_Revenue"] = fut_all.groupby("CustomerID").Revenue.sum().reindex(t.index).fillna(0.0)   # net of returns
    t["Repurchased"] = t.index.isin(fut_sales.CustomerID.unique()).astype(int)                        # at least one purchase invoice
    return t
T1 = pd.Timestamp("2011-06-10")     # training snapshot
T2 = pd.Timestamp("2011-09-09")     # test snapshot (outcome window ends 2011-12-08, inside the data)
tr, te = snapshot_frame(T1), snapshot_frame(T2)
stats["train_snapshot"], stats["test_snapshot"] = str(T1.date()), str(T2.date())
stats["train_customers"], stats["test_customers"] = len(tr), len(te)
stats["train_repurchase_rate"] = round(float(tr.Repurchased.mean()), 3)
stats["test_repurchase_rate"] = round(float(te.Repurchased.mean()), 3)

bt = te.groupby("Segment").agg(Customers=("R", "size"), Repurchase_Rate=("Repurchased", "mean"),
        Avg_Future_Revenue=("Future_Revenue", "mean"), Total_Future_Revenue=("Future_Revenue", "sum")).reindex(SEG_ORDER)
bt["Repurchase_Rate"] = (100 * bt.Repurchase_Rate).round(1)
bt["Pct_Future_Revenue"] = (100 * bt.Total_Future_Revenue / bt.Total_Future_Revenue.sum()).round(1)
bt.round(1).to_csv(f"{OUT}/backtest_by_segment.csv")

# ---- 4b. K-Means out of time: fit scaler + K-Means on the training snapshot only, then assign the test-snapshot customers
def km_X(t): return np.log1p(t[["Recency", "Frequency", "Monetary"]].clip(lower=0))
sc_km = StandardScaler().fit(km_X(tr))
km_tr = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(sc_km.transform(km_X(tr)))
cmap_tr = name_clusters(tr, km_tr.labels_)
tr["Cluster_name"] = pd.Series(km_tr.labels_, index=tr.index).map(cmap_tr)
te["Cluster_name"] = pd.Series(km_tr.predict(sc_km.transform(km_X(te))), index=te.index).map(cmap_tr)
bk = te.groupby("Cluster_name").agg(Customers=("R", "size"), Repurchase_Rate=("Repurchased", "mean"),
        Avg_Future_Revenue=("Future_Revenue", "mean"), Total_Future_Revenue=("Future_Revenue", "sum")).reindex(CL_ORDER)
bk["Repurchase_Rate"] = (100 * bk.Repurchase_Rate).round(1)
bk["Pct_Future_Revenue"] = (100 * bk.Total_Future_Revenue / bk.Total_Future_Revenue.sum()).round(1)
bk.round(1).to_csv(f"{OUT}/backtest_by_kmeans_cluster.csv")

feats = ["Recency", "Frequency", "Monetary", "Tenure"]
def prep(t): return np.log1p(t[feats].clip(lower=0))
y = te.Repurchased.values
sc = StandardScaler().fit(prep(tr))
lr = LogisticRegression(max_iter=1000).fit(sc.transform(prep(tr)), tr.Repurchased)
gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED).fit(prep(tr), tr.Repurchased)
tr_rate_cl = tr.groupby("Cluster_name").Repurchased.mean(); tr_rate_seg = tr.groupby("Segment").Repurchased.mean()
scores = {"Recency only (baseline)": -te.Recency.values,
          "K-Means cluster (3 levels, ranked on training repurchase rate)": te.Cluster_name.map(tr_rate_cl).values.astype(float),
          "RFM segment (6 levels, ranked on training repurchase rate)": te.Segment.map(tr_rate_seg).values.astype(float),
          "Logistic regression (RFM + tenure)": lr.predict_proba(sc.transform(prep(te)))[:, 1],
          "Gradient boosting (RFM + tenure)": gb.predict_proba(prep(te))[:, 1]}
rng = np.random.default_rng(SEED)
B = 1000
idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
rows = []
boot = {k: np.array([roc_auc_score(y[i], v[i]) for i in idx]) for k, v in scores.items()}
for k, v in scores.items():
    lo, hi = np.percentile(boot[k], [2.5, 97.5])
    rows.append({"Model": k, "AUC_out_of_time": round(roc_auc_score(y, v), 3), "CI95_low": round(lo, 3), "CI95_high": round(hi, 3)})
for k in [x for x in scores if not x.startswith("Recency")]:
    d = boot[k] - boot["Recency only (baseline)"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append({"Model": f"{k} minus recency-only", "AUC_out_of_time": round(roc_auc_score(y, scores[k]) - roc_auc_score(y, scores["Recency only (baseline)"]), 3),
                 "CI95_low": round(lo, 3), "CI95_high": round(hi, 3)})
auc = pd.DataFrame(rows)
auc.to_csv(f"{OUT}/model_auc_out_of_time.csv", index=False)

# ---------- 5. Charts ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
seg.Pct_Customers.plot.bar(ax=ax[0], color="#4c78a8"); ax[0].set_title("Share of customers (%)"); ax[0].set_xlabel("")
seg.Pct_Revenue.plot.bar(ax=ax[1], color="#e45756"); ax[1].set_title("Share of revenue (%)"); ax[1].set_xlabel("")
for a in ax: a.tick_params(axis="x", rotation=35)
plt.tight_layout(); plt.savefig(f"{OUT}/chart_segments_customers_vs_revenue.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(6.5, 4))
bt.Repurchase_Rate.plot.bar(ax=ax, color="#59a14f"); ax.set_ylabel("% who bought in next 90 days"); ax.set_xlabel("")
ax.set_title("Out-of-time check: repurchase rate by segment"); ax.tick_params(axis="x", rotation=35)
plt.tight_layout(); plt.savefig(f"{OUT}/chart_backtest_repurchase_by_segment.png", dpi=150); plt.close()
CCOL = {"Core buyers": "#257de0", "Mid-value regulars": "#f47230", "Lapsed low-spend": "#00b894"}   # fixed colour per cluster
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc"})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(scan.k, scan.silhouette, marker="o", color=CCOL["Core buyers"], lw=2); ax[0].set_xlabel("k (number of clusters)"); ax[0].set_ylabel("Silhouette score")
ax[0].set_title("Silhouette by k (higher is better)", loc="left")
ax[1].plot(scan.k, scan.inertia, marker="o", color=CCOL["Core buyers"], lw=2); ax[1].set_xlabel("k (number of clusters)"); ax[1].set_ylabel("Within-cluster sum of squares")
ax[1].set_title("Elbow: inertia by k", loc="left")
for a in ax: a.axvline(K, color="#999999", lw=1, ls=":"); a.set_xticks(scan.k)
plt.tight_layout(); plt.savefig(f"{OUT}/chart_kmeans_silhouette.png", dpi=150); plt.close()

# cluster scatter: log recency vs log spend, coloured by cluster (frequency shown in the profile chart)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for n in CL_ORDER:
    m = rfm.Cluster_name == n
    ax.scatter(rfm.Recency[m] + 1, rfm.Monetary[m], s=9, alpha=0.55, color=CCOL[n], label=f"{n} ({m.sum():,})", edgecolors="none")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Days since last order (log scale)"); ax.set_ylabel("Net spend, GBP (log scale)")
ax.set_title("K-Means segments on recency and spend", loc="left"); ax.legend(frameon=False, markerscale=2)
plt.tight_layout(); plt.savefig(f"{OUT}/chart_kmeans_clusters_scatter.png", dpi=150); plt.close()

# cluster profile: mean standardised log recency, frequency, spend (0 = average customer)
fig, ax = plt.subplots(figsize=(7, 3.8))
w = 0.26
for i, n in enumerate(CL_ORDER):
    ax.bar(np.arange(3) + (i - 1) * (w + 0.02), prof.loc[n].values, width=w, color=CCOL[n], label=n)
ax.axhline(0, color="#999999", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels(["Recency (days since order)", "Frequency (orders)", "Spend (net GBP)"])
ax.set_ylabel("Standardised score (0 = average)"); ax.set_title("What defines each segment", loc="left"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/chart_kmeans_cluster_profile.png", dpi=150); plt.close()

# out-of-time repurchase by cluster
fig, ax = plt.subplots(figsize=(6, 3.8))
b = ax.bar(CL_ORDER, bk.Repurchase_Rate.values, color=[CCOL[n] for n in CL_ORDER], width=0.6)
for r, v in zip(b, bk.Repurchase_Rate.values): ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", color=INK)
ax.set_ylabel("% who bought in next 90 days"); ax.set_ylim(0, 105); ax.set_title("Out-of-time check: repurchase rate by K-Means segment", loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/chart_kmeans_backtest_repurchase.png", dpi=150); plt.close()

json.dump(stats, open(f"{OUT}/run_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=2)); print(seg.round(1)); print(scan); print(cl.round(1)); print(bt.round(1)); print(auc)
