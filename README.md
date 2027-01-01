# Email Campaign Incrementality and Uplift Modelling Using A/B Testing

## Introduction
Did the e-mails cause extra visits and sales, and who should get which one? This project measures the lift from a randomised e-mail test and turns it into a targeting rule.

## The data
**Data source:** [Kevin Hillstrom's MineThatData E-Mail Analytics Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html). Public data, no employer data.

64,000 customers who had bought within the past year were split at random into a men's merchandise e-mail, a women's merchandise e-mail or no e-mail. Visits, purchases and spend were tracked for two weeks.

## Business questions
1. Did each e-mail add visits, purchases and spend compared with sending nothing?
2. Which e-mail worked better?
3. Does what a customer bought before change who should get it?
4. Do uplift models pick recipients better than a one-feature rule?

## Key findings
| Per customer | No e-mail | Men's e-mail | Women's e-mail |
|---|---|---|---|
| Visited the site | 10.6% | 18.3% | 15.1% |
| Purchased | 0.57% | 1.25% | 0.88% |
| Average spend | $0.65 | $1.42 | $1.08 |

- **Both e-mails caused extra sales.** Spend rose by $0.77 per customer for the men's e-mail (95% interval $0.49 to $1.05) and $0.42 for the women's ($0.17 to $0.68).
- **The men's e-mail did better** on visits, purchases and spend.
- **The women's e-mail works mainly on past women's buyers.** It added 7.3 points of visits among them and 1.1 points among everyone else.
- **Uplift models showed no reliable gain over a one-feature rule.** Women's e-mail, half the audience targeted, average of 20 holdout splits:

| Method | Visit lift (points) | Qini | Splits beating the rule on Qini |
|---|---|---|---|
| Past-purchase rule | 7.40 | 0.785 | benchmark |
| Two-model, logistic regression | 7.38 | 0.757 | 10 of 20 |
| Two-model, random forest | 7.37 | 0.712 | 7 of 20 |
| Two-model, gradient boosting | 7.06 | 0.686 | 5 of 20 |
| Two-model, logistic with interactions | 6.81 | 0.640 | 2 of 20 |

On the men's e-mail some models scored slightly higher than the rule on Qini, but none in more than 11 of 20 splits. Full results: [model_comparison.csv](outputs/model_comparison.csv).

![Qini curves](outputs/chart_qini.png)

![Lift by past purchase](outputs/chart_lift_by_past_purchase.png)

![Incremental spend](outputs/chart_incremental_spend.png)

## Recommendations and business impact
1. **Make the men's e-mail the default.** It did at least about as well as the women's e-mail in every past-purchase group.
2. **When promoting women's merchandise, e-mail past women's buyers only.** That is 55% of the list and keeps about 89% of the extra visits.
3. **Target with the past-purchase rule for now.** The added model complexity gave no reliable gain and the rule is easier to run.

**How to validate:** run the new targeting against the current approach with a random holdout that receives nothing, and compare incremental spend.

**How to keep it updated:** keep a small random holdout in every campaign and re-check lift by past-purchase group each season.

## How I worked
**Checking the test.** Confirmed the three groups look alike on recency, past spend, past categories and new-customer share.

**Measuring lift.** Compared each e-mail group with the no-e-mail group, with 95% intervals.

**Segmenting.** Split results by what customers had bought before.

**Testing targeting.** Built two-model (T-learner) uplift estimates with four base algorithm setups: one model for e-mailed customers, one for the rest. Trained on 70%, scored the other 30%, over 20 random splits. Each method and the rule targeted the same half of the audience. Scored with top-half visit lift and a Qini coefficient (area between the Qini curve and random targeting, per e-mailed customer, in points).

**Tools.** Python 3.13.18, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, Matplotlib 3.11.2.

## Repository structure
```
email-campaign-incrementality/
├── README.md
├── requirements.txt
├── src/          analysis.py, model_comparison.py, comparisons.py
├── data/         download instructions
└── outputs/      tables (CSV) and charts (PNG)
```

## Limitations
- A public test released in 2008, from one retailer. The results are illustrative.
- Two weeks of tracking, so longer effects and unsubscribes are not measured.
- Models used fixed settings without tuning, and the comparison covers visits, not spend. Causal forests and other uplift approaches were not tested.
- No cost or margin data, so this measures extra spend, not profit.
- The past-purchase split was explored after the test and should be confirmed in a new one.
- Few customers purchase, so spend estimates are much less precise than visit estimates.
