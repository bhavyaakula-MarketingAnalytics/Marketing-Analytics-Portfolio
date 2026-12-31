# Customer Segmentation Using K-Means Clustering: Online Retail

## Introduction

A retailer usually earns most of its money from a small share of customers, but which ones, and do the groups you define today still say something about what customers do next? This project groups the customers of a UK online gift retailer with K-Means clustering on recency, frequency and spend, compares the clusters with a rule-based RFM segmentation, and then tests both out of time: do the groups predict who buys again in the following 90 days?

## The data

- **Source:** UCI Machine Learning Repository, Online Retail dataset (https://archive.ics.uci.edu/dataset/352/online-retail). Public data, no employer data. Introductory paper: Chen, D., Sain, S. L. and Guo, K. (2012), *Journal of Database Marketing and Customer Strategy Management*, 19(3).
- **Content:** 541,909 invoice lines from 2010-12-01 to 2011-12-09, with prices in sterling.
- **Excluded:** 135,080 lines (about 25%) have no customer ID, so they cannot be tied to a customer. 5,225 exact duplicate lines, 1,915 non-product lines (postage, discounts, fees, manual entries) and lines with a zero price were removed.
- **Customers analysed:** 4,334 customers have at least one purchase. 14 of them returned everything (net spend of zero or less) and were left out, leaving **4,320 customers**.
- Many customers are wholesalers, so a few customers buy in very large quantities.

## Business questions

1. Which customers generate most of the revenue?
2. Can customers be grouped, from the data alone, in a way a marketing team could act on?
3. Are the clusters stable, and do they still behave differently in the next 90 days (out-of-time test)?
4. Does K-Means add anything over simple RFM rules, or over "most recent buyers are most likely to buy again"?

## Key findings

- **Three clusters emerge.** K-Means on log-scaled, standardised recency, frequency and spend gives:

| Cluster | Customers | Share of customers | Share of net revenue | Median days since last order | Median orders | Median net spend |
|---|---|---|---|---|---|---|
| Core buyers | 735 | 17.0% | 66.1% | 8 | 10 | £3,542 |
| Mid-value regulars | 1,682 | 38.9% | 26.0% | 31 | 3 | £984 |
| Lapsed low-spend | 1,903 | 44.1% | 7.9% | 154 | 1 | £286 |

![K-Means clusters on recency and spend](outputs/chart_kmeans_clusters_scatter.png)
![What defines each cluster](outputs/chart_kmeans_cluster_profile.png)

- **The clusters are stable.** Re-fitting on the same data with different random starts gives the same clusters (adjusted Rand index 1.0). Re-fitting on random 80% samples and assigning everyone gives an average index of 0.964 (lowest 0.883, 100 runs).
- **The clusters hold up out of time.** I fitted K-Means on a snapshot dated 2011-06-10, froze it, and assigned the 3,351 customers on a later snapshot (2011-09-09) to those clusters. In the next 90 days, 89.7% of Core buyers bought again, against 65.1% of Mid-value regulars and 38.1% of Lapsed low-spend customers. Core buyers made 63.4% of that period's revenue.

![Out-of-time repurchase by cluster](outputs/chart_kmeans_backtest_repurchase.png)

- **K-Means and the RFM rules agree.** 94.2% of RFM "Champions" fall in the Core buyers cluster and 92.0% of "Hibernating" customers fall in Lapsed low-spend (`outputs/rfm_segment_vs_kmeans_cluster_pct.csv`).
- **K-Means adds a small lift over recency, and no more than the RFM rules.** Ranking customers by their training-period repurchase rate, the AUC (a 0.5 to 1.0 ranking score) on the out-of-time test is 0.712 for the three K-Means clusters (95% bootstrap interval 0.697 to 0.728), 0.714 for the six RFM segments (0.699 to 0.730) and 0.685 for recency alone (0.668 to 0.704). The cluster improvement over recency is +0.027 (0.013 to 0.041). Logistic regression on recency, frequency, spend and tenure reaches 0.736 (0.721 to 0.753), a gain of +0.051 over recency (0.035 to 0.067). Gradient boosting reaches 0.728, no better than the simpler model.

### RFM segments, for comparison

Scores 1 to 4 from the 25th, 50th and 75th percentiles; cut points as of 2011-12-10: recency 4 = 0 to 17 days, 3 = 18 to 50, 2 = 51 to 142, 1 = 143 days or more; frequency 1 = 1 invoice, 2 = 2, 3 = 3 to 5, 4 = 6 or more. Champions: recency 4 and frequency 4. Loyal: recency 3 or 4 and frequency 3 or 4 (not Champions). Recent: recency 4 and frequency 1 or 2. At Risk: recency 1 or 2 and frequency 3 or 4. Hibernating: recency 1 or 2 and frequency 1 or 2. Needs Attention: the rest. Spend is not used in the rules.

| Segment | Customers | Share of customers | Share of net revenue | Bought again within 90 days (2011-09-09 snapshot) |
|---|---|---|---|---|
| Champions | 521 | 12.1% | 51.7% | 92.8% |
| Loyal | 918 | 21.2% | 24.1% | 76.3% |
| Recent | 258 | 6.0% | 1.5% | 53.6% |
| Needs Attention | 471 | 10.9% | 2.8% | 49.4% |
| At Risk | 559 | 12.9% | 11.2% | 64.0% |
| Hibernating | 1,593 | 36.9% | 8.7% | 38.4% |

## Recommendations and business impact

This is a public dataset, so the points below show what the segmentation would let a retailer decide. They are not measured results.

- **Protect the Core buyers cluster.** It is 17.0% of customers and 66.1% of net revenue, and 89.7% of its customers bought again within 90 days, against 38.1% for Lapsed low-spend customers. Losing one Core buyer costs far more than losing a typical customer, so early access and service perks are worth more here than anywhere else.
- **Match campaign spend to segment value.** Lapsed low-spend customers are 44.1% of the base and 7.9% of revenue. A single broad campaign spends most of its budget on the group that returns least, so keep outreach to them low-cost.
- **Win back repeat buyers who have gone quiet.** The RFM "At Risk" segment (median 4 orders, median 89 days since the last) holds 11.2% of revenue, and 64.0% still bought again in the test window. The clusters alone would hide this group inside Mid-value regulars (77.5% of it sits there), so the RFM rules add something the clusters do not.
- **Move Recent customers to a second order.** They have a median of 2 orders, and only 53.6% bought again in the test window.
- **Plan around concentration.** Champions and Loyal customers are 33.3% of customers and 75.8% of net revenue, so a small drop in their activity moves total revenue more than the same drop elsewhere.

### Validating with experiments

The out-of-time test shows that segments predict future behaviour. It does not show that acting on a segment changes behaviour. An experiment closes that gap:

- **Randomised holdout within each segment.** Contact most customers in a segment and hold a random share back. The difference in repurchase rate and revenue per customer between the two groups is the incremental effect of the campaign, not just the response rate.
- **Targeted against untargeted.** Compare segment-specific treatments with one message sent to everyone, to test whether segmenting beats not segmenting.
- **Fix the measure beforehand.** Use the same 90-day repurchase window and revenue per customer, and set the sample size per segment before launch. Small segments such as Recent (258 customers) need larger shares in the test group.
- **Cover the seasonal cycle.** The backtest window included the gifting season, so repeat the test outside it before generalising.

### Updating the segmentation

Segments are defined relative to a snapshot date, so customers move between them as time passes. To keep them current:

- **Refresh on a schedule.** Recompute recency, frequency and spend at each new snapshot, using a rolling window of recent history. The refresh interval is a business choice that I have not tested.
- **Decide between re-fitting and assigning.** Re-fitting K-Means picks up changes in customer behaviour but can shift cluster boundaries. Assigning customers to saved centroids keeps definitions stable but ages over time. The out-of-time test here uses the second approach, and the repurchase gap held up.
- **Monitor for drift.** Track cluster sizes, centroid positions, the share of customers who change cluster, the silhouette score and the repurchase rate by cluster. Re-run the k selection when these move.
- **Change in the code:** make the snapshot date a parameter, save the scaler and centroids so new customers can be assigned without re-fitting, and keep naming clusters by profile rather than by label number, as the script already does.
- **Add data if available.** Product category, channel or promotion exposure would give the model more to separate customers on. The dataset here has none of these.

## How I worked

**Data preparation.** Excluded lines without a customer ID, exact duplicates and non-product entries such as postage and fees. Returns were netted against each customer's spend, and customers whose net spend was zero or negative were removed.

**Features.** Three measures per customer at a fixed snapshot date: recency (days since last order), frequency (distinct invoices) and monetary value (net spend). I log-transformed and standardised them so a few very large wholesale accounts do not dominate the distance calculation.

**Clustering.** Ran K-Means for k = 2 to 8 and compared silhouette scores and the elbow curve. I chose k = 3 because two clusters only separate active from lapsed customers, and k = 3 and k = 4 score the same.

**Validation.** Checked stability across random initialisations and 100 random 80% subsamples. Compared the clusters with a rule-based RFM segmentation built on quartile scores.

**Out-of-time test.** Fitted the model on customer data as of 2011-06-10, froze it, assigned customers as of 2011-09-09, and measured whether each bought again in the following 90 days. Compared recency alone, the K-Means clusters, the RFM segments, logistic regression and gradient boosting, with bootstrap confidence intervals.

![Choosing k](outputs/chart_kmeans_silhouette.png)

## Repository structure

```
README.md
src/rfm_segmentation.py     full pipeline: python src/rfm_segmentation.py "Online Retail.xlsx" outputs
outputs/cluster_summary.csv
outputs/kmeans_silhouette_scan.csv
outputs/kmeans_cluster_profile_zscores.csv
outputs/backtest_by_kmeans_cluster.csv
outputs/rfm_segment_vs_kmeans_cluster_pct.csv
outputs/segment_summary.csv
outputs/backtest_by_segment.csv
outputs/model_auc_out_of_time.csv
outputs/customer_rfm_segments.csv   one row per customer: RFM scores, segment, cluster
outputs/run_stats.json
outputs/chart_*.png
```

The raw Excel file is not included; download it from the UCI repository. Run with Python 3.13 and pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2 and openpyxl 3.1.5, the versions used to produce the outputs here.

## Limitations

- **Cluster separation is modest.** The silhouette score at k = 3 is 0.339, so the clusters overlap at the edges. k = 2 scores higher (0.434) but only splits active from lapsed, which is too coarse to act on. k = 4 scores the same as k = 3 (0.338), so the choice of three is a judgement, not a clear optimum.
- **One year of data** from one retailer, with many wholesale buyers. Results may not transfer to a consumer brand.
- **Seasonality:** the test window runs from September to December, the gifting season. The repurchase rate was 56.7% in the test period against 47.7% in the training period, so absolute rates are inflated and only the comparison between groups is meaningful.
- **Clusters are not labelled by the data.** The names are my description of each cluster's profile.
- **No marketing data.** Without campaign or promotion exposure, group differences describe behaviour, not the effect of any action.
- **About 25% of lines have no customer ID** (probably guest checkouts) and are not in any group.
- **"Repurchase" means any purchase** in the next 90 days, regardless of value.
- **RFM rules are conventions.** The cut points and names are a common approach, not the only valid one. Many customers share the same invoice count, so the four frequency groups are not equal in size.
