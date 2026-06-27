# main.py: entire pipeline end-to-end
# steps: data generation - adaptive scoring - model training - testing 

import warnings
warnings.filterwarnings("ignore")

from data_generation import generate_dataset
from adaptive_layer import compute_risk_score
from learning_layer import train_model
from credit_engine import recommend_credit_limit

import pandas as pd

def generate_data():
    df = generate_dataset()
    df.to_csv("synthetic_buyers.csv", index=False)
    return df


def adaptive_layer():
    # check before training: one rich buyer, one sparse one
    print("rich data buyer:")
    compute_risk_score({
        "annual_revenue": 300, "net_worth": 180, "debt_to_equity": 0.9,
        "bureau_score": 740, "bank_bounce_rate": 0.02,
        "years_in_business": 9, "past_due_incidents": 0,
    }, "Private Limited", verbose=True)

    print("\nsparse data buyer:")
    compute_risk_score({
        "gst_turnover": 28, "bank_bounce_rate": 0.15, "bureau_score": 580,
    }, "Proprietorship", verbose=True)


def run_training():
    return train_model("synthetic_buyers.csv")


def example_run(pipeline, feature_names):
    examples = [
        {
            "name": "Data-rich Private Limited",
            "entity_type": "Private Limited",
            "data": {
                "annual_revenue": 300, "net_worth": 180, "debt_to_equity": 0.9,
                "current_ratio": 2.1, "bureau_score": 740, "gst_turnover": 290,
                "gst_filing_regularity": 0.95, "bank_monthly_credits": 100,
                "bank_avg_balance": 40, "bank_bounce_rate": 0.02,
                "years_in_business": 9, "past_due_incidents": 0,
            },
        },
        {
            "name": "Data-sparse Proprietorship",
            "entity_type": "Proprietorship",
            "data": {
                "gst_turnover": 28, "gst_filing_regularity": 0.72,
                "bank_monthly_credits": 10, "bank_avg_balance": 2.5,
                "bank_bounce_rate": 0.15, "bureau_score": 580,
            },
        },
        {
            #edge case - low bureau score plus multiple past dues
            "name": "Risky Partnership Firm",
            "entity_type": "Partnership Firm",
            "data": {
                "gst_turnover": 60, "gst_filing_regularity": 0.60,
                "bank_monthly_credits": 22, "bank_bounce_rate": 0.28,
                "bureau_score": 490, "years_in_business": 3,
                "past_due_incidents": 5,
            },
        },
    ]

    results = []
    for ex in examples:
        print(f"\n--- {ex['name']} ---")
        result = recommend_credit_limit(ex["data"], ex["entity_type"], pipeline, feature_names)
        results.append({
            "Buyer": ex["name"],
            "Entity Type": result["entity_type"],
            "Data Density": result["data_density"],
            "Blended Risk": f"{result['blended_risk']:.1%}",
            "Recommended Limit (₹L)": result["recommended_limit"],
        })
    return results

def summary_table(results):
    # prints the final comparison table and saves it to csv
    print("\n--- summary ---")
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv("results_summary.csv", index=False)
 
if __name__ == "__main__":
    df = generate_data()
    print(f"generated {len(df)} fake buyers -> synthetic_buyers.csv")
 
    adaptive_layer()
 
    pipeline, feature_names = train_model()
    results = example_run(pipeline, feature_names)
    summary_table(results)
 
    print("\ndone, check results_summary.csv for the output")