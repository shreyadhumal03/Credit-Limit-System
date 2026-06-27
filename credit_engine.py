import numpy as np
from adaptive_layer import compute_risk_score
from learning_layer import predict_default_probability, load_model

exposure_rate = 0.15

max_limit = {
    "Public Limited": 2000,
    "Private Limited": 500,
    "LLP": 200,
    "Partnership Firm": 100,
    "Proprietorship": 30
}

min_limit = 1.0  

ml_trust = {
    "RICH": 0.70,    # rich data (trust ML model more)
    "MEDIUM": 0.50,
    "SPARSE": 0.30   # sparse data (trust simple rules more)
}


def get_revenue_estimate(buyer, entity_type):
   

    for field in ["annual_revenue", "gst_turnover"]:
        v = buyer.get(field)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return float(v)

    monthly = buyer.get("bank_monthly_credits")
    if monthly is not None and not (isinstance(monthly, float) and np.isnan(monthly)):
        return float(monthly) * 12  

    rough_guess = {
        "Public Limited": 500, "Private Limited": 150, "LLP": 80,
        "Partnership Firm": 50, "Proprietorship": 20
    }
    return rough_guess.get(entity_type, 30)


def recommend_credit_limit(buyer_data, entity_type, pipeline, feature_names, verbose=True):
    # main function of the whole project

    # step 1: rule based risk score
    rule_score, density, confidence = compute_risk_score(buyer_data, entity_type)

    # step 2: ML predicted default probability
    ml_score = predict_default_probability(buyer_data, entity_type, pipeline, feature_names)

    # step 3: blend both scores based on data density
    ml_w = ml_trust[density]
    rule_w = 1 - ml_w
    blended_risk = (ml_w * ml_score) + (rule_w * rule_score)

    # step 4: revenue and base limit
    revenue = get_revenue_estimate(buyer_data, entity_type)
    base_limit = revenue * exposure_rate

    # step 5: risk adjustment, power of 1.5 so high risk shrinks the limit a lot more
    risk_multiplier = (1 - blended_risk) ** 1.5

    # step 6: apply confidence (penalize sparse data buyers more)
    limit_after_conf = base_limit * risk_multiplier * confidence

    # step 7: apply cap for safety
    cap = max_limit.get(entity_type, 50)
    final_limit = min(limit_after_conf, cap)
    final_limit = max(final_limit, 0)  
    
    declined = final_limit < min_limit
    if declined:
        final_limit = 0

    rationale = build_rationale(entity_type, density, blended_risk, ml_score, rule_score,
                                 revenue, base_limit, confidence, risk_multiplier,
                                 final_limit, declined)

    result = {
        "entity_type": entity_type,
        "data_density": density,
        "confidence": confidence,
        "rule_risk_score": round(rule_score, 3),
        "ml_default_probability": round(ml_score, 3),
        "blended_risk": round(blended_risk, 3),
        "estimated_revenue": round(revenue, 1),
        "base_limit": round(base_limit, 1),
        "recommended_limit": round(final_limit, 1),
        "declined": declined,
        "rationale": rationale
    }

    if verbose:
        show_result(result)

    return result


def build_rationale(entity_type, density, blended_risk, ml_score, rule_score,
                     revenue, base_limit, confidence, risk_multiplier,
                     final_limit, declined):

    if blended_risk < 0.15:
        risk_word = "LOW"
    elif blended_risk < 0.30:
        risk_word = "MEDIUM"
    elif blended_risk < 0.50:
        risk_word = "HIGH"
    else:
        risk_word = "VERY HIGH"

    text = entity_type + " buyer with " + density.lower() + " data availability. "
    text += "Estimated default risk: " + str(round(blended_risk * 100, 1)) + "% (" + risk_word + "). "
    text += "[ML said " + str(round(ml_score * 100, 1)) + "%, rules said " + str(round(rule_score * 100, 1)) + "%] "

    if declined:
        text += "DECISION: Declined - the calculated limit was too small to be worth giving."
    else:
        text += ("Revenue estimate ₹" + str(round(revenue)) + "L x 15% exposure rate = base limit ₹"
                 + str(round(base_limit, 1)) + "L. ")
        text += ("After risk adjustment (" + str(round(risk_multiplier, 2)) + "x) and confidence ("
                 + str(round(confidence * 100)) + "%), final limit = ₹" + str(round(final_limit, 1)) + "L.")

    return text


def show_result(r):
  
    print()
    print(" CREDIT LIMIT RESULT ")
    print("Entity Type:", r["entity_type"])
    print("Data Density:", r["data_density"])
    print("Blended Risk:", str(round(r["blended_risk"] * 100, 1)) + "%")
    print("Estimated Revenue: ₹" + str(r["estimated_revenue"]) + "L")

    if r["declined"]:
        print("DECISION: DECLINED")
    else:
        print("RECOMMENDED LIMIT: ₹" + str(r["recommended_limit"]) + "L")

    print()
    print("Rationale:", r["rationale"])
  
if __name__ == "__main__":
    pipeline, feature_names = load_model()

    print("### EXAMPLE 1 - Private Limited with good data ###")
    buyer1 = {
        "annual_revenue": 300, "net_worth": 180, "debt_to_equity": 0.9,
        "current_ratio": 2.1, "bureau_score": 740, "gst_turnover": 290,
        "gst_filing_regularity": 0.95, "bank_monthly_credits": 100,
        "bank_avg_balance": 40, "bank_bounce_rate": 0.02,
        "years_in_business": 9, "past_due_incidents": 0
    }
    recommend_credit_limit(buyer1, "Private Limited", pipeline, feature_names)

    print()
    print("### EXAMPLE 2 - Proprietorship with barely any data ###")
    buyer2 = {
        "gst_turnover": 28, "gst_filing_regularity": 0.72,
        "bank_monthly_credits": 10, "bank_avg_balance": 2.5,
        "bank_bounce_rate": 0.15, "bureau_score": 580
    }
    recommend_credit_limit(buyer2, "Proprietorship", pipeline, feature_names)