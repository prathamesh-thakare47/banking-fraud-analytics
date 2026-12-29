"""
Banking Fraud Analytics System - End-to-End Python Pipeline
1. Loads & cleans creditcard.csv
2. Creates Hour & Amount_Bin features
3. Saves EDA charts to outputs/
4. Handles extreme class imbalance with SMOTE (training set only)
5. Trains & compares Logistic Regression vs Random Forest
6. Exports predictions & risk scores to outputs/fraud_predictions_for_powerbi.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    auc,
)
from imblearn.over_sampling import SMOTE

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not DATA_PATH.exists():
        print(f"[!] Dataset not found at: {DATA_PATH}")
        print("Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("and place it inside the data/ folder, then run this script again.")
        return

    print("1. Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"   Shape: {df.shape}")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    df = df.drop_duplicates().copy()
    print(f"   Shape after dropping duplicates: {df.shape}")

    # Feature Engineering
    df["Hour"] = (df["Time"] // 3600) % 24
    df["Amount_Bin"] = pd.cut(
        df["Amount"],
        bins=[-0.01, 50, 200, 1000, float("inf")],
        labels=["Low (0-50)", "Medium (50-200)", "High (200-1000)", "Very High (1000+)"],
    )

    fraud_rate = df["Class"].mean() * 100
    print(f"   Fraud count: {df['Class'].sum()} | Fraud rate: {fraud_rate:.4f}%")

    # Save EDA Charts
    print("2. Generating EDA charts...")
    sns.set_style("whitegrid")

    plt.figure(figsize=(8, 4))
    hourly = df[df["Class"] == 1].groupby("Hour").size()
    hourly.plot(kind="bar", color="#d62728")
    plt.title("Fraud Transactions by Hour of Day")
    plt.xlabel("Hour of Day")
    plt.ylabel("Fraud Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fraud_by_hour.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.countplot(x="Amount_Bin", hue="Class", data=df)
    plt.title("Transactions by Amount Bin (0 = Normal, 1 = Fraud)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "transactions_by_amount_bin.png", dpi=150)
    plt.close()

    # Prepare features for ML
    print("3. Scaling features & splitting train/test...")
    scaler = StandardScaler()
    df_model = df.copy()
    df_model["scaled_amount"] = scaler.fit_transform(df_model[["Amount"]])
    df_model["scaled_time"] = scaler.fit_transform(df_model[["Time"]])

    feature_cols = [c for c in df_model.columns if c.startswith("V")] + [
        "scaled_amount",
        "scaled_time",
        "Hour",
    ]
    X = df_model[feature_cols]
    y = df_model["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Handle imbalance on TRAINING SET ONLY
    print("4. Applying SMOTE to training set...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"   Resampled training set shape: {X_train_res.shape}")

    # Model 1: Logistic Regression
    print("\n5. Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_res, y_train_res)
    lr_preds = lr.predict(X_test)
    lr_probs = lr.predict_proba(X_test)[:, 1]
    print("--- Logistic Regression Report ---")
    print(classification_report(y_test, lr_preds, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, lr_preds))

    # Model 2: Random Forest
    print("\n6. Training Random Forest (this may take a moment)...")
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"
    )
    rf.fit(X_train_res, y_train_res)
    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    print("--- Random Forest Report ---")
    print(classification_report(y_test, rf_preds, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, rf_preds))

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, rf_probs)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, label=f"Random Forest (PR-AUC = {pr_auc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Fraud Detection)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "precision_recall_curve.png", dpi=150)
    plt.close()

    # Export predictions for Power BI & SQL
    print("\n7. Exporting Power BI CSV...")
    export_df = df.loc[X_test.index, ["Time", "Hour", "Amount", "Amount_Bin", "Class"]].copy()
    export_df["Fraud_Probability"] = np.round(rf_probs, 4)
    export_df["Predicted_Class"] = rf_preds
    export_df["Risk_Level"] = pd.cut(
        export_df["Fraud_Probability"],
        bins=[-0.01, 0.3, 0.7, 1.01],
        labels=["Low", "Medium", "High"],
    )
    out_csv = OUTPUT_DIR / "fraud_predictions_for_powerbi.csv"
    export_df.to_csv(out_csv, index=False)
    print(f"   Saved: {out_csv}")
    print("\nDone! Charts and CSV are ready inside the outputs/ folder.")


if __name__ == "__main__":
    main()
