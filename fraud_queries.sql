-- ============================================
-- Banking Fraud Analytics System - SQL Queries
-- Table: transactions
-- Columns: Time, Amount, Class (0=Normal, 1=Fraud), Hour, Amount_Bin, Fraud_Probability, Risk_Level
-- ============================================

-- 1. Overall KPIs: Total Transactions, Fraud Count, Fraud %, Amount at Risk
SELECT
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) / COUNT(*), 4) AS fraud_rate_pct,
    ROUND(SUM(Amount), 2) AS total_amount,
    ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2) AS amount_at_risk
FROM transactions;

-- 2. Fraud Count and Rate by Hour of Day
SELECT
    Hour,
    COUNT(*) AS total_txns,
    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS fraud_txns,
    ROUND(100.0 * SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) / COUNT(*), 4) AS fraud_rate_pct,
    ROUND(AVG(CASE WHEN Class = 1 THEN Amount END), 2) AS avg_fraud_amount
FROM transactions
GROUP BY Hour
ORDER BY Hour;

-- 3. Top 5 Riskiest Hours (Highest Fraud Count)
SELECT
    Hour,
    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS fraud_txns,
    ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2) AS fraud_amount
FROM transactions
GROUP BY Hour
ORDER BY fraud_txns DESC
LIMIT 5;

-- 4. Fraud Analysis by Amount Bin
SELECT
    Amount_Bin,
    COUNT(*) AS total_txns,
    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS fraud_txns,
    ROUND(100.0 * SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) / COUNT(*), 4) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2) AS fraud_amount
FROM transactions
GROUP BY Amount_Bin
ORDER BY fraud_rate_pct DESC;

-- 5. Average, Min, Max Transaction Amount: Fraud vs Normal
SELECT
    CASE WHEN Class = 1 THEN 'Fraud' ELSE 'Normal' END AS txn_type,
    COUNT(*) AS txn_count,
    ROUND(AVG(Amount), 2) AS avg_amount,
    ROUND(MIN(Amount), 2) AS min_amount,
    ROUND(MAX(Amount), 2) AS max_amount
FROM transactions
GROUP BY Class;

-- 6. Risk Level Summary (from ML Model Predictions)
SELECT
    Risk_Level,
    COUNT(*) AS total_txns,
    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS actual_frauds,
    ROUND(SUM(Amount), 2) AS total_amount_flagged
FROM transactions
GROUP BY Risk_Level
ORDER BY total_txns DESC;

-- 7. Top 20 High-Risk Suspicious Transactions (Alert List)
SELECT
    Time,
    Hour,
    Amount,
    Amount_Bin,
    ROUND(Fraud_Probability * 100, 2) AS risk_score_pct,
    Risk_Level,
    Class AS actual_label
FROM transactions
WHERE Risk_Level = 'High'
ORDER BY Fraud_Probability DESC, Amount DESC
LIMIT 20;

-- 8. High-Value Fraud Transactions (Amount >= 500)
SELECT
    Hour,
    Amount,
    ROUND(Fraud_Probability * 100, 2) AS risk_score_pct
FROM transactions
WHERE Class = 1 AND Amount >= 500
ORDER BY Amount DESC;

-- 9. Percentage of Total Fraud Value in Each Amount Bin (Window Function)
SELECT
    Amount_Bin,
    ROUND(SUM(Amount), 2) AS fraud_amount,
    ROUND(100.0 * SUM(Amount) / SUM(SUM(Amount)) OVER (), 2) AS pct_of_total_fraud_value
FROM transactions
WHERE Class = 1
GROUP BY Amount_Bin
ORDER BY fraud_amount DESC;

-- 10. Cumulative Fraud Count by Hour (Window Function)
WITH hourly_fraud AS (
    SELECT
        Hour,
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END) AS fraud_txns
    FROM transactions
    GROUP BY Hour
)
SELECT
    Hour,
    fraud_txns,
    SUM(fraud_txns) OVER (ORDER BY Hour) AS cumulative_fraud_txns
FROM hourly_fraud
ORDER BY Hour;
