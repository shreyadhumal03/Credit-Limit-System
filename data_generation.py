import pandas as pd
import numpy as np

np.random.seed(42)

# no. of buyers of each business type to create
entity_counts = {
    "Public Limited": 30,
    "Private Limited": 90,
    "LLP": 45,
    "Partnership Firm": 75,
    "Proprietorship": 60
}

fields = ["annual_revenue", "net_worth", "debt_to_equity", "current_ratio",
          "bureau_score", "gst_turnover", "gst_filing_regularity",
          "bank_monthly_credits", "bank_avg_balance", "bank_bounce_rate",
          "years_in_business", "past_due_incidents"]

# availability of a particular field, order = [Public Ltd, Private Ltd, LLP, Partnership, Proprietorship]
availability = {
    "annual_revenue":        [1.00, 0.95, 0.80, 0.60, 0.40],
    "net_worth":              [1.00, 0.90, 0.70, 0.50, 0.30],
    "debt_to_equity":         [1.00, 0.90, 0.70, 0.40, 0.20],
    "current_ratio":          [1.00, 0.85, 0.65, 0.35, 0.15],
    "bureau_score":           [1.00, 0.85, 0.60, 0.40, 0.50],
    "gst_turnover":           [0.95, 0.90, 0.85, 0.75, 0.70],
    "gst_filing_regularity":  [0.95, 0.90, 0.85, 0.75, 0.70],
    "bank_monthly_credits":   [0.80, 0.85, 0.85, 0.80, 0.85],
    "bank_avg_balance":       [0.80, 0.85, 0.85, 0.80, 0.85],
    "bank_bounce_rate":       [0.75, 0.80, 0.80, 0.75, 0.80],
    "years_in_business":     [1.00, 0.95, 0.90, 0.85, 0.80],
    "past_due_incidents":     [0.70, 0.65, 0.55, 0.50, 0.45]
}

entity_list = list(entity_counts.keys())


def get_random_value(field, entity_type, n=1):
    scale = {
        "Public Limited": 5.0,
        "Private Limited": 2.0,
        "LLP": 1.2,
        "Partnership Firm": 0.8,
        "Proprietorship": 0.4
    }[entity_type]

    if field == "annual_revenue":
        val = np.random.uniform(20, 100, n) * scale
        return np.clip(val, 5, 10000)

    elif field == "net_worth":
        val = np.random.uniform(10, 80, n) * scale
        return np.clip(val, 2, 5000)

    elif field == "debt_to_equity":
        val = np.random.uniform(0.3, 2.5, n) / scale
        return np.clip(val, 0.1, 5.0)

    elif field == "current_ratio":
        val = np.random.uniform(0.8, 2.5, n) * (scale ** 0.3)
        return np.clip(val, 0.5, 4.0)

    elif field == "bureau_score":
        val = np.random.normal(650 + scale * 30, 80, n)
        return np.clip(val, 300, 900).astype(int)

    elif field == "gst_turnover":
        val = np.random.uniform(15, 90, n) * scale
        return np.clip(val, 5, 10000)

    elif field == "gst_filing_regularity":
        val = np.random.uniform(0.5, 1.0, n) * (scale ** 0.1)
        return np.clip(val, 0.2, 1.0)

    elif field == "bank_monthly_credits":
        val = np.random.uniform(5, 50, n) * scale
        return np.clip(val, 1, 2000)

    elif field == "bank_avg_balance":
        val = np.random.uniform(1, 20, n) * scale
        return np.clip(val, 0.5, 500)

    elif field == "bank_bounce_rate":
        val = np.random.uniform(0.0, 0.3, n) / (scale ** 0.5)
        return np.clip(val, 0.0, 0.8)

    elif field == "years_in_business":
        val = np.random.uniform(1, 5, n) + scale * 2
        return np.clip(val, 0.5, 40).astype(int)

    elif field == "past_due_incidents":
        val = np.random.poisson(1.5 / scale, n)
        return np.clip(val, 0, 10)

    # field name doesnt match - return zeros instead of crashing
    return np.zeros(n)


def pay_back_default(row):
    # decides if this fake buyer defaulted (1) or paid back fine (0) - just assumption
    risk = 0.08 k

    if pd.notna(row.get("bureau_score")):
        if row["bureau_score"] < 500:
            risk += 0.45
        elif row["bureau_score"] < 600:
            risk += 0.30
        elif row["bureau_score"] < 700:
            risk += 0.12
        else:
            risk -= 0.04

    if pd.notna(row.get("debt_to_equity")):
        if row["debt_to_equity"] > 2.5:
            risk += 0.25
        elif row["debt_to_equity"] > 1.5:
            risk += 0.10

    if pd.notna(row.get("bank_bounce_rate")):
        risk += row["bank_bounce_rate"] * 0.6

    if pd.notna(row.get("past_due_incidents")):
        risk += row["past_due_incidents"] * 0.08

    if pd.notna(row.get("gst_filing_regularity")) and row["gst_filing_regularity"] < 0.6:
        risk += 0.10

    if pd.notna(row.get("years_in_business")) and row["years_in_business"] < 2:
        risk += 0.08

    risk = np.clip(risk, 0.02, 0.92)  # risk not -ve, not more than 1

    return int(np.random.random() < risk)


def generate_dataset():
    rows = []

    for entity_type, count in entity_counts.items():
        for i in range(count):
            buyer = {"entity_type": entity_type}

            for f in fields:
                idx = entity_list.index(entity_type)
                chance = availability[f][idx]

                v = get_random_value(f, entity_type, 1)[0]

                # randomly blank this value out to mimic missing data
                if np.random.random() > chance:
                    v = np.nan

                buyer[f] = v

            rows.append(buyer)

    df = pd.DataFrame(rows)
    df.insert(0, "buyer_id", ["BUY" + str(i + 1).zfill(3) for i in range(len(df))])

    df["defaulted"] = df.apply(pay_back_default, axis=1)

    return df


if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("synthetic_buyers.csv", index=False)

    print("done! created synthetic_buyers.csv with", len(data), "buyers")
    print()
    print("count per entity type:")
    print(data["entity_type"].value_counts())
    print()
    print("default rate overall:", round(data["defaulted"].mean() * 100, 1), "%")
