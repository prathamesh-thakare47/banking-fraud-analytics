# Banking Fraud Analytics System

End-to-end **Banking & Payments Fraud Detection** project using **SQL, Python (ML & Anomaly Detection), and Power BI**.

## Folder Structure

```text
banking-fraud-analytics/
├── data/                # Put creditcard.csv here (from Kaggle)
├── sql/                 # SQL analysis queries
│   └── fraud_queries.sql
├── src/                 # Python EDA & ML pipeline
│   └── fraud_analytics.py
├── outputs/             # Generated charts & Power BI export CSV
├── dashboard/           # Save your Power BI (.pbix) file here
└── README.md
```

## Quick Start

1. **Download the dataset** from Kaggle (free login required):
   - https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
   - Save `creditcard.csv` inside the `data/` folder.

2. **Install Python libraries**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
   ```

3. **Run the Python pipeline**:
   ```bash
   python src/fraud_analytics.py
   ```
   This will:
   - Clean the data and create `Hour` and `Amount_Bin` features
   - Save EDA charts inside `outputs/`
   - Train **Logistic Regression** and **Random Forest** models (with SMOTE on training set only)
   - Print **Precision, Recall, F1-Score** and Confusion Matrix
   - Export `outputs/fraud_predictions_for_powerbi.csv` for Power BI

4. **Load into SQL & Power BI**:
   - Use `sql/fraud_queries.sql` with SQLite / MySQL / PostgreSQL.
   - Import `outputs/fraud_predictions_for_powerbi.csv` into Power BI and build your 1-page dashboard.
