"""
model.py — Train & Save Model
==============================
Run this script to retrain the model and generate:
  - model.pkl
  - scaler.pkl
  - feature_names.json

Usage:
    python model.py

Make sure 'default_of_credit_card_clients.csv' is in the same folder.
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

print("=" * 55)
print("  Credit Card Default — Model Training Script")
print("=" * 55)

# ── 1. Load Data ──────────────────────────────────────────
CSV_FILE = "default_of_credit_card_clients.csv"

if not os.path.exists(CSV_FILE):
    print(f"\n❌ ERROR: '{CSV_FILE}' not found in current folder.")
    print("   Place the CSV file here and re-run this script.")
    exit()

df = pd.read_csv(CSV_FILE)
df.drop(columns=["ID"], inplace=True, errors="ignore")
print(f"\n✅ Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 2. Clean Data ─────────────────────────────────────────
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"]  = df["MARRIAGE"].replace({0: 3})
print("✅ Data cleaned")

# ── 3. Feature Engineering ────────────────────────────────
bill_cols       = [f"BILL_AMT{i}" for i in range(1, 7)]
pay_amt_cols    = [f"PAY_AMT{i}"  for i in range(1, 7)]
pay_status_cols = [f"PAY_{i}"     for i in range(1, 7)]

df["AVG_BILL_AMT"]   = df[bill_cols].mean(axis=1)
df["AVG_PAY_AMT"]    = df[pay_amt_cols].mean(axis=1)
df["UTILIZATION"]    = df["AVG_BILL_AMT"] / (df["LIMIT_BAL"] + 1)
df["AVG_PAY_STATUS"] = df[pay_status_cols].mean(axis=1)
df["MAX_PAY_DELAY"]  = df[pay_status_cols].max(axis=1)
df["TOTAL_BILL"]     = df[bill_cols].sum(axis=1)
df["TOTAL_PAY"]      = df[pay_amt_cols].sum(axis=1)
df["PAY_RATIO"]      = df["TOTAL_PAY"] / (df["TOTAL_BILL"] + 1)
print("✅ Feature engineering done (8 new features added)")

# ── 4. Split & Scale ──────────────────────────────────────
X = df.drop(columns=["dpnm"])
y = df["dpnm"]
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"✅ Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# ── 5. Train Model ────────────────────────────────────────
print("\n⏳ Training Gradient Boosting model (takes ~1 min)...")
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)
model.fit(X_train_sc, y_train)
print("✅ Model trained!")

# ── 6. Evaluate ───────────────────────────────────────────
y_pred = model.predict(X_test_sc)
y_prob = model.predict_proba(X_test_sc)[:, 1]

print("\n── Model Performance ──")
print(f"   AUC-ROC  : {roc_auc_score(y_test, y_prob):.4f}")
print(f"   Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"   F1-Score : {f1_score(y_test, y_pred):.4f}")

# ── 7. Save Artifacts ─────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("feature_names.json", "w") as f:
    json.dump(feature_names, f)

print("\n✅ Files saved:")
print("   → model.pkl")
print("   → scaler.pkl")
print("   → feature_names.json")
print("\n🚀 Now run:  streamlit run app.py")
print("=" * 55)
