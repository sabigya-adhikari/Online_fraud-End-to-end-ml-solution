# Online Payment Fraud Detection

A Streamlit app for predicting online payment fraud from uploaded CSV data.

The trained model artifacts in this repository were produced from [Online_fraud.ipynb](E:/ai_ml_theory/online_payment_fraud/Online_fraud.ipynb), which contains full EDA, feature engineering, model selection, and threshold tuning.

## Project Structure

- `app.py` — Streamlit UI for file upload and prediction output
- `train.py` — `FraudDetector` class with production feature engineering and inference
- `Online_fraud.ipynb` — end-to-end experimentation notebook (data prep, EDA, model comparison, evaluation)
- `best_pipe.joblib` — trained pipeline used for predictions
- `metadata.json` — model metadata (threshold, metrics, and expected features)
- `style.css` — custom Streamlit styling
- `sample.csv` — sample input file

## Requirements

- Python 3.10+
- Streamlit
- pandas
- numpy
- joblib
- scikit-learn
- imbalanced-learn
- xgboost
- lightgbm
- matplotlib
- seaborn

Install dependencies:

```bash
pip install streamlit pandas numpy joblib scikit-learn imbalanced-learn xgboost lightgbm matplotlib seaborn
```

## Run the App

From the project directory:

```bash
streamlit run app.py
```

Then upload a CSV file with the expected transaction columns.

## Notebook Workflow Summary

The notebook [Online_fraud.ipynb](E:/ai_ml_theory/online_payment_fraud/Online_fraud.ipynb) follows this workflow:

1. Loads transaction data from `data/data.csv` (~6.36M rows, 10 columns).
2. Performs data quality checks (types, nulls, unique counts, duplicates).
3. Explores class imbalance and temporal behavior of fraud transactions.
4. Engineers model features:
   - log transforms for amount and balance fields
   - `step_group` bins (`Very Early`, `Early`, `Mid`, `Late`, `Very Late`)
   - one-hot encoding for transaction `type` and `step_group`
5. Splits data with stratification (`train_test_split`).
6. Compares models using 3-fold `StratifiedKFold` and F-beta (`beta=3`) scoring:
   - Logistic Regression + SMOTE
   - XGBoost (selected)
7. Tunes decision threshold from precision-recall behavior.
8. Exports:
   - `best_pipe.joblib`
   - `metadata.json`

### Selected Model and Stored Metrics

From `metadata.json`:

- model: `XgBoost`
- best threshold: `0.4728453755378723`
- ROC-AUC: `0.9997456406232471`
- PR-AUC: `0.9641260914911245`
- fraud recall: `0.9555690809494827`
- false alarm rate: `0.00042096781681369064`

## Input Columns

Expected input columns (from `metadata.json`):

- `step`
- `type`
- `amount`
- `nameOrig`
- `oldbalanceOrg`
- `newbalanceOrig`
- `nameDest`
- `oldbalanceDest`
- `newbalanceDest`

## Output

The app returns:

- `fraud_probability` — probability score
- `label` — predicted class (`1` = fraud, `0` = non-fraud)
- `risk` — risk band (`Low`, `Medium`, `High`)

## Notes

- `train.py` is currently used for inference logic in the app.
- The notebook is the source of training/evaluation steps used to create the model artifacts.
- Keep `best_pipe.joblib` and `metadata.json` in sync if you retrain the model.

