import numpy as np

# +ve higher value: risk and -ve higher value: good
weights = {
    "annual_revenue": -0.10,
    "net_worth": -0.12,
    "debt_to_equity": 0.15,
    "current_ratio": -0.10,
    "bank_monthly_credits": -0.10,
    "bank_avg_balance": -0.08,
    "bank_bounce_rate": 0.18,
    "bureau_score": -0.15,
    "gst_turnover": -0.06,
    "gst_filing_regularity": -0.10,
    "years_in_business": -0.06,
    "past_due_incidents": 0.15
}

# min/max for each field, used to scale everything into a 0-1 range
norm_range = {
    "annual_revenue": (5, 10000),
    "net_worth": (2, 5000),
    "debt_to_equity": (0.1, 5.0),
    "current_ratio": (0.5, 4.0),
    "bank_monthly_credits": (1, 2000),
    "bank_avg_balance": (0.5, 500),
    "bank_bounce_rate": (0.0, 0.8),
    "bureau_score": (300, 900),
    "gst_turnover": (5, 10000),
    "gst_filing_regularity": (0.2, 1.0),
    "years_in_business": (0.5, 40),
    "past_due_incidents": (0, 10)
}

# if a field is missing then try related field instead
proxy_fields = {
    "annual_revenue": "gst_turnover",
    "gst_turnover": "annual_revenue",
    "net_worth": "bank_avg_balance",
    "bank_monthly_credits": "gst_turnover"
}

typical_values = {
    "Public Limited": {"annual_revenue": 500, "net_worth": 300, "debt_to_equity": 0.8,
                        "current_ratio": 2.0, "bureau_score": 750, "gst_turnover": 480,
                        "gst_filing_regularity": 0.95, "bank_monthly_credits": 200,
                        "bank_avg_balance": 80, "bank_bounce_rate": 0.02,
                        "years_in_business": 15, "past_due_incidents": 0},

    "Private Limited": {"annual_revenue": 180, "net_worth": 100, "debt_to_equity": 1.0,
                         "current_ratio": 1.6, "bureau_score": 700, "gst_turnover": 170,
                         "gst_filing_regularity": 0.90, "bank_monthly_credits": 80,
                         "bank_avg_balance": 30, "bank_bounce_rate": 0.04,
                         "years_in_business": 8, "past_due_incidents": 1},

    "LLP": {"annual_revenue": 100, "net_worth": 60, "debt_to_equity": 1.2,
            "current_ratio": 1.4, "bureau_score": 670, "gst_turnover": 95,
            "gst_filing_regularity": 0.85, "bank_monthly_credits": 45,
            "bank_avg_balance": 18, "bank_bounce_rate": 0.06,
            "years_in_business": 5, "past_due_incidents": 1},

    "Partnership Firm": {"annual_revenue": 60, "net_worth": 30, "debt_to_equity": 1.5,
                          "current_ratio": 1.2, "bureau_score": 640, "gst_turnover": 55,
                          "gst_filing_regularity": 0.78, "bank_monthly_credits": 25,
                          "bank_avg_balance": 8, "bank_bounce_rate": 0.09,
                          "years_in_business": 4, "past_due_incidents": 2},

    "Proprietorship": {"annual_revenue": 25, "net_worth": 12, "debt_to_equity": 2.0,
                        "current_ratio": 1.0, "bureau_score": 620, "gst_turnover": 22,
                        "gst_filing_regularity": 0.70, "bank_monthly_credits": 10,
                        "bank_avg_balance": 3, "bank_bounce_rate": 0.12,
                        "years_in_business": 3, "past_due_incidents": 2}
}

all_fields = list(weights.keys())


def scale_to_zero_one(value, field):
    lo, hi = norm_range[field]
    return np.clip((value - lo) / (hi - lo), 0.0, 1.0)


def is_empty(val):
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    return False


def find_best_value(field, buyer, entity_type):
    actual = buyer.get(field)
    if not is_empty(actual):
        return float(actual), "actual"

    proxy = proxy_fields.get(field)
    if proxy:
        proxy_val = buyer.get(proxy)
        if not is_empty(proxy_val):
            return float(proxy_val), "proxy(" + proxy + ")"

    fallback = typical_values.get(entity_type, {}).get(field)
    if fallback is not None:
        return float(fallback), "typical value"

    return None, "missing"


def get_density_level(real_count, total=len(all_fields)):
    pct = real_count / total
    if pct >= 0.70:
        return "RICH"
    elif pct >= 0.40:
        return "MEDIUM"
    else:
        return "SPARSE"


def get_confidence_value(level):
    if level == "RICH":
        return 1.0
    elif level == "MEDIUM":
        return 0.75
    else:
        return 0.50


def compute_risk_score(buyer_data, entity_type, verbose=False):

    real_data_count = 0
    total_weighted = 0.0
    total_weight = 0.0

    for f in all_fields:
        value, source = find_best_value(f, buyer_data, entity_type)

        if value is None:
            continue  
        if source == "actual":
            real_data_count += 1

        norm_val = scale_to_zero_one(value, f)
        w = weights[f]

        # positive weight: higher value adds more risk
        # negative weight: higher value reduces risk (so we flip it)
        if w > 0:
            contrib = norm_val * w
        else:
            contrib = (1 - norm_val) * abs(w)

        total_weighted += contrib
        total_weight += abs(w)

        if verbose:
            print(f"  {f:<25} value={round(value,2):<10} source={source:<20} contributes={round(contrib,4)}")

    score = total_weighted / total_weight if total_weight > 0 else 0.5
    density = get_density_level(real_data_count)
    conf = get_confidence_value(density)

    if verbose:
        print()
        print(f"  Real fields available: {real_data_count}/{len(all_fields)}")
        print(f"  Data density: {density}  |  Confidence: {conf:.0%}")
        print(f"  FINAL RISK SCORE: {score:.3f} (0=safe, 1=risky)")

    return score, density, conf


if __name__ == "__main__":
    print("TEST 1: A data-rich Private Limited company")
    compute_risk_score({
        "annual_revenue": 300, "net_worth": 180, "debt_to_equity": 0.9,
        "bureau_score": 740, "bank_bounce_rate": 0.02, "years_in_business": 9,
        "past_due_incidents": 0,
    }, "Private Limited", verbose=True)

    print("\nTEST 2: A data-sparse Proprietorship")
    compute_risk_score({
        "gst_turnover": 28, "bank_bounce_rate": 0.15, "bureau_score": 580,
    }, "Proprietorship", verbose=True)