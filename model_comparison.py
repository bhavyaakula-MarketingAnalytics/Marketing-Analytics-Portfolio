"""Do uplift models target better than a one-feature rule?

Two-model (T-learner) uplift with four base algorithm setups, 20 random 70/30 splits.
Every method e-mails the same share of held-out customers (half).
Qini: area between the Qini curve, Yt(k) - Yc(k) * Nt(k) / Nc(k), and the random-targeting line,
divided by the number of e-mailed customers, in percentage points.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NUM = ["recency", "history", "mens", "womens", "newbie"]
CAT = ["history_segment", "zip_code", "channel"]
MODELS = {
    "Logistic regression": lambda: LogisticRegression(max_iter=1000),
    "Logistic with interactions": lambda: make_pipeline(
        PolynomialFeatures(2, interaction_only=True, include_bias=False),
        LogisticRegression(C=0.1, max_iter=3000)),
    "Random forest": lambda: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=200, random_state=0, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=200, random_state=0),
}
RULE = "Past-purchase rule"
EMAILS = {"Womens E-Mail": "womens", "Mens E-Mail": "mens"}
GRID = np.linspace(0, 1, 101)

def build(estimator):
    pre = ColumnTransformer([("n", StandardScaler(), NUM),
                             ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return make_pipeline(pre, estimator)

def visit_lift(d):
    return d[d.t == 1].visit.mean() - d[d.t == 0].visit.mean()

def qini(test, score):
    order = np.argsort(-score, kind="stable")
    t, y = test.t.values[order], test.visit.values[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    curve = np.cumsum(y * t) - np.cumsum(y * (1 - t)) * nt / np.maximum(nc, 1)
    n = len(curve)
    area = curve.mean() - curve[-1] * (n + 1) / (2 * n)
    points = np.interp(GRID, np.arange(n + 1) / n, np.r_[0, curve]) / t.sum() * 100
    return area / t.sum() * 100, points

def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "hillstrom.csv")
    rows, curves = [], {}
    for email, past in EMAILS.items():
        arm = d[d.segment.isin([email, "No E-Mail"])].copy()
        arm["t"] = (arm.segment == email).astype(int)
        for seed in range(20):
            train, test = train_test_split(arm, test_size=0.3, random_state=seed,
                                           stratify=arm[["t", "visit"]])
            scores = {}
            for name, make in MODELS.items():
                fits = [build(make()).fit(x[NUM + CAT], x.visit)
                        for x in (train[train.t == 1], train[train.t == 0])]
                p1, p0 = [f.predict_proba(test[NUM + CAT])[:, 1] for f in fits]
                scores[name] = p1 - p0
            # past buyers first, in random order within each group
            scores[RULE] = test[past].values + np.random.default_rng(seed).random(len(test)) * 0.5
            for name, score in scores.items():
                top = test.iloc[np.argsort(-score, kind="stable")[:len(test) // 2]]
                q, points = qini(test, score)
                rows.append(dict(email=email, method=name, split=seed,
                                 top_half_lift_pts=visit_lift(top) * 100, qini=q))
                if email == "Womens E-Mail":
                    curves.setdefault(name, []).append(points)
    r = pd.DataFrame(rows)
    rule = r[r.method == RULE].set_index(["email", "split"])
    joined = r.join(rule[["qini", "top_half_lift_pts"]], on=["email", "split"], rsuffix="_rule")
    joined["beats_rule_qini"] = joined.qini > joined.qini_rule
    joined["beats_rule_lift"] = joined.top_half_lift_pts > joined.top_half_lift_pts_rule
    summary = joined.groupby(["email", "method"])[["top_half_lift_pts", "qini"]].mean()
    summary = summary.join(joined.groupby(["email", "method"])[["beats_rule_qini", "beats_rule_lift"]].sum())
    summary.round(3).to_csv(OUT / "model_comparison.csv")
    print(summary.round(3).to_string())

    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, c in curves.items():
        ax.plot(GRID * 100, np.mean(c, axis=0), label=name, lw=3 if name == RULE else 1.4,
                color="#15151a" if name == RULE else None)
    end = np.mean(curves[RULE], axis=0)[-1]
    ax.plot([0, 100], [0, end], "--", color="grey", label="Random targeting")
    ax.set_xlabel("Share of customers e-mailed (%)")
    ax.set_ylabel("Extra visits per 100 e-mailed-group customers")
    ax.set_title("Women's e-mail Qini curves, average of 20 holdouts")
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "chart_qini.png", dpi=160); plt.close(fig)

if __name__ == "__main__":
    main()
