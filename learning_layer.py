# predicting whether the buyer will be default or not (probability 0 to 1)
# model job - learn default rate

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

feature_cols = [
    "annual_revenue", "net_worth", "debt_to_equity", "current_ratio",
    "bureau_score", "gst_turnover", "gst_filing_regularity",
    "bank_monthly_credits", "bank_avg_balance", "bank_bounce_rate",
    "years_in_business", "past_due_incidents"
]

target_col = "defaulted"

# 1: most data available, 5: least available (scale based)
entity_to_num = {
    "Public Limited": 1,
    "Private Limited": 2,
    "LLP": 3,
    "Partnership Firm": 4,
    "Proprietorship": 5
}


def prepare_features(df):

    X = df[feature_cols].copy()

    X["entity_ordinal"] = df["entity_type"].map(entity_to_num).fillna(3)

    X["data_completeness"] = df[feature_cols].notna().mean(axis=1)

    return X


def train_model(data_path="synthetic_buyers.csv"):

    print("loading data from", data_path)
    df = pd.read_csv(data_path)
    print("loaded", len(df), "buyers. default rate:", round(df[target_col].mean() * 100, 1), "%")
    print()

    X = prepare_features(df)
    y = df[target_col]
    feat_names = list(X.columns)

    # split 80% train and 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # pipeline: fills missing values with median, scale numbers, random forest
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced", 
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    print("cross validation AUC (avg of 5 splits):", round(cv_scores.mean(), 3))

    preds = model.predict(X_test)
    pred_probs = model.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, pred_probs)

    print("test set AUC:", round(auc_score, 3))
    print("(0.5 = random guessing, 1.0 = perfect model. anything above 0.65 is decent here)")
    print()
    print(classification_report(y_test, preds, target_names=["Paid", "Defaulted"]))

    importance = model.named_steps["rf"].feature_importances_
    imp_table = pd.DataFrame({"feature": feat_names, "importance": importance})
    imp_table = imp_table.sort_values("importance", ascending=False)
    print("top 5 important features:")
    print(imp_table.head(5).to_string(index=False))

    with open("trained_model.pkl", "wb") as f:
        pickle.dump({"pipeline": model, "feature_names": feat_names}, f)
    print()
    print("model saved as trained_model.pkl")

    return model, feat_names


def load_model(path="trained_model.pkl"):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["pipeline"], d["feature_names"]


def predict_default_probability(buyer_data, entity_type, model, feat_names):

    row = {}
    for feat in feat_names:
        if feat == "entity_ordinal":
            row[feat] = entity_to_num.get(entity_type, 3)

        elif feat == "data_completeness":
            filled = 0
            for f in feature_cols:
                v = buyer_data.get(f)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    filled += 1
            row[feat] = filled / len(feature_cols)

        else:
            row[feat] = buyer_data.get(feat, np.nan)

    input_df = pd.DataFrame([row])[feat_names]
    prob = model.predict_proba(input_df)[0][1]  

    return round(prob, 4)

if __name__ == "__main__":
    import os
    if not os.path.exists("synthetic_buyers.csv"):
        print("no data file found, generating one first...")
        from data_generation import generate_dataset
        generate_dataset().to_csv("synthetic_buyers.csv", index=False)

    model, feat_names = train_model()

    print()
    print("--- testing on 2 sample buyers ---")

    safe_buyer = {"annual_revenue": 300, "bureau_score": 740, "bank_bounce_rate": 0.02,
                  "past_due_incidents": 0, "years_in_business": 9}
    p1 = predict_default_probability(safe_buyer, "Private Limited", model, feat_names)
    print("safe buyer default probability:", p1)

    risky_buyer = {"bureau_score": 480, "bank_bounce_rate": 0.30, "past_due_incidents": 4}
    p2 = predict_default_probability(risky_buyer, "Proprietorship", model, feat_names)
    print("risky buyer default probability:", p2)