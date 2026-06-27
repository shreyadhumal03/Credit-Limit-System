# Credit-Limit-System

This is an assignment solution of the CredServ case study. Given a buyer's business type and whatever data is available about them, this 
system outputs a recommended trade credit limit in Lakhs and explains how the specific number was reached. 

## How to Run

pip install -r requirements.txt
python main.py

This generates a fake dataset, trains the model, and runs for 3 example buyers. Output is stored in results_summary.csv.


## My Assumptions (synthetic/fake data)

Since no real repayment data was provided in the problem statement, I generated 300 fake buyers
across 5 business types (Public Limited, Private Limited, LLP, Partnership Firm, Proprietorship). 
I made complete data for bigger businesses and smaller ones have missing fields in the data. This is in comparison with real life scenarios as bigger companies keep records and files of everything, but small shopkeepers might have limited bank statements or any other data. 

The number of buyers per type are not equal, it reflects that Proprietorships
and Partnership Firms are far more common in real trade-credit portfolios
than Public Limited companies.

For each data field (revenue, bureau score, GST turnover, etc.), there's a
chance it's missing depending on the business type. Public Limited
companies almost always have complete data, while Proprietorships have
most fields missing most of the time, since they're informal and don't
file audited financials.

I also had to make up the "defaulted" label (did this buyer pay back on
time or not), since real outcomes weren't given either. A simple
rule is used: buyers with a low bureau score, high debt or a history of bounced
payments get a higher chance of being marked as defaulted. This is
the synthetic "ground truth" the model learns from.


## Parameter Architecture

I grouped the 12 data points into 5 categories, with the typical Indian
source for each:

| Category | Parameters | Where this data usually comes from in India |
|---|---|---|
| Financial | annual_revenue, net_worth, debt_to_equity, current_ratio | Audited financials, ITR, MCA/RoC filings |
| Banking / Behaviour | bank_monthly_credits, bank_avg_balance, bank_bounce_rate | Bank statements, UPI history |
| Bureau | bureau_score | Commercial bureau (CMR) or personal CIBIL |
| Compliance | gst_turnover, gst_filing_regularity | GST returns / GST portal |
| Relationship / Trade History | years_in_business, past_due_incidents | Internal company records, MCA incorporation date |

How much of this data is actually available drops as you go from Public
Limited down to Proprietorship. This is set in the `availability`
dictionary in data_generation.py.


## How Missing Data is Handled

If a field is missing for a buyer, adaptive_layer.py tries 3 things in
order:

1. Use a similar field instead - for example, if annual_revenue is
   missing, GST turnover is used because these two usually move together.
2. If that's also missing, use a typical value for that business type.
3. If nothing works at all then just skip that field instead of guesswork.

The system also keeps count of how many fields were real (not filled in)
out of the 12 total. Based on that count the buyer gets labeled RICH
(70%+ real data), MEDIUM (40-70%), or SPARSE (under 40%). This label
becomes a confidence score - less real data means lower confidence, which
means a smaller final credit limit. This way the system doesn't end up
overconfident about buyers it barely knows anything about.

## What the Model Is Actually Learning

A credit limit is a decision, not something that already exists in past
data, so I can't train a model to predict the limit directly. What I can
train it on is whether a buyer paid back on time or not - that part is
actually observable.

So learning_layer.py trains a Random Forest model to predict probability
of default (PD): basically, how likely is this buyer to not pay back on
time. This is the outcome the case study asked for.

I picked Random Forest because it deals with missing values reasonably
well, it shows which fields mattered most for its predictions, and it
works fine even on a small dataset like 300 rows.

My model scored an AUC of about 0.59 with cross-validation, and about
0.88 on a single test split. I'm showing both numbers because with only
300 rows, a single split can get lucky - cross-validation gives a more
honest picture of how well it actually generalizes.

## How the Limit Formula Works

credit_engine.py combines two opinions on risk: the rule-based score from
adaptive_layer.py, and the ML-predicted default probability from
learning_layer.py. How much weight each one gets depends on data density
- when data is RICH, the ML model gets 70% of the weight since it's more
reliable with full data. When data is SPARSE, the rule-based score gets
70% weight instead, since the ML model doesn't have much to work with.

Final Limit = Annual Revenue x 15% (how much credit we're willing to give)
            x Risk Adjustment (shrinks the limit if risk is high)
            x Confidence (shrinks it more if data was sparse)

There's also a hard cap per business type so the number never gets too
large. And if the final number comes out too small, the system just
declines instead of giving a tiny, pointless limit.

## Examples Tested

Test on 3 different buyers through main.py:

1. A Private Limited buyer with strong, complete data -> got a real
   limit of ₹27.6L
2. A Proprietorship with barely any data and weak signals -> got
   declined (the calculated limit came out below ₹1L)
3. A risky Partnership Firm with a few red flags (low bureau score, high
   bounce rate, past late payments) hence got a very small limit of ₹1.1L
   instead of being declined outright

The full output and explanation for each one prints when you run main.py,
and also gets saved to results_summary.csv.

## Next Steps With More Time

- Use real repayment data instead of made-up outcomes
- Add different risk rules for different industries (a paints distributor
  and an agriculture buyer probably carry different risk even with
  similar financials)
- Retrain the model regularly as new outcomes come in, instead of just once
- Make individual predictions easier to explain, not just which features
  mattered overall
