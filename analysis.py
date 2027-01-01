"""Incrementality analysis of the Hillstrom MineThatData e-mail test."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CONTROL, MENS, WOMENS = "No E-Mail", "Mens E-Mail", "Womens E-Mail"
NUM = ["recency", "history", "mens", "womens", "newbie"]

def lift(d, arm, metric):
    t, c = d.loc[d.segment == arm, metric], d.loc[d.segment == CONTROL, metric]
    diff = t.mean() - c.mean()
    half = 1.96 * np.sqrt(t.var() / len(t) + c.var() / len(c))
    return dict(email=arm, metric=metric, email_rate=t.mean(), no_email_rate=c.mean(),
                lift=diff, low95=diff - half, high95=diff + half, n_email=len(t), n_control=len(c))

def past_buyer_group(d):
    return np.select([(d.mens == 1) & (d.womens == 1), d.mens == 1], ["Both", "Men's only"], "Women's only")

def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "hillstrom.csv")
    balance = d.groupby("segment")[NUM].mean()
    balance.round(3).to_csv(OUT / "randomisation_check.csv")
    overall = pd.DataFrame([lift(d, a, m) for a in (MENS, WOMENS) for m in ("visit", "conversion", "spend")])
    overall.round(5).to_csv(OUT / "lift_overall.csv", index=False)
    d["past_buyer"] = past_buyer_group(d)
    seg = pd.DataFrame([dict(group=g, **lift(x, a, m)) for g, x in d.groupby("past_buyer")
                        for a in (MENS, WOMENS) for m in ("visit", "spend")])
    seg.round(5).to_csv(OUT / "lift_by_past_purchase.csv", index=False)
    print(balance.round(3).T, overall.round(4).to_string(), seg.round(4).to_string(), sep="\n")
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = ["Men's only", "Women's only", "Both"]
    for i, (a, col) in enumerate([(MENS, "#2f6fbd"), (WOMENS, "#c2367f")]):
        s = seg[(seg.email == a) & (seg.metric == "visit")].set_index("group").loc[groups]
        ax.bar(np.arange(3) + (i - .5) * .38, s.lift * 100, .38, yerr=(s.high95 - s.lift) * 100,
               capsize=3, color=col, label=a.replace("Mens", "Men's").replace("Womens", "Women's"))
    ax.set_xticks(range(3), groups); ax.set_xlabel("What the customer bought before")
    ax.set_ylabel("Extra site visits (percentage points)"); ax.axhline(0, color="#15151a", lw=1)
    ax.set_title("Lift over no e-mail, 95% interval"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "chart_lift_by_past_purchase.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    s = overall[overall.metric == "spend"]
    ax.bar(["Men's e-mail", "Women's e-mail"], s.lift, yerr=s.high95 - s.lift, capsize=4, color=["#2f6fbd", "#c2367f"])
    ax.set_ylabel("Extra spend per customer e-mailed ($)"); ax.set_title("Incremental spend over two weeks, 95% interval")
    fig.tight_layout(); fig.savefig(OUT / "chart_incremental_spend.png", dpi=160); plt.close(fig)

if __name__ == "__main__":
    main()
