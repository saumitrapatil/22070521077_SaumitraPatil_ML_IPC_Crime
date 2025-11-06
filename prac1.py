import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.stats.stattools as sm_stattools
import json

print("--- Practical 1: The Baseline Model ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    # Exit or handle the error as appropriate
    exit()

# --- 1. Define target (Y) and features (X) ---
y = ipc_df["Other Ipc Crimes (other_ipc_crimes)"]
X_all = ipc_df.drop(columns=["Other Ipc Crimes (other_ipc_crimes)"])

# --- 2. Select features (from notebook cell 4) ---
selected_features = [
    "Murder (murder)",
    "Hit And Run (hit_and_run)",
    "Arson (arson)",
    "Criminal Trespass (criminal_trespass)",
    "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)",
    "Criminal Intimidation (criminal_intimidation)",
    "Offences Related To Mischief (ofnc_mischief)",
    "Culpable Homicide Not Amounting To Murder (clpbl_hmcrd_not_amt_murder)"
]

# Verify columns exist before proceeding
missing_cols = [col for col in selected_features if col not in X_all.columns]
if missing_cols:
    print(f"Error: The following feature columns were not found in the CSV: {missing_cols}")
    exit()

X = X_all[selected_features]


# --- 3. Simple Linear Regression (from notebook cell 6) ---
print("\n--- Running Simple Linear Regression (SLR) ---")
X_slr = ipc_df[["Murder (murder)"]]
X_train_slr, X_test_slr, y_train_slr, y_test_slr = train_test_split(X_slr, y, test_size=0.2, random_state=42)

slr = LinearRegression()
slr.fit(X_train_slr, y_train_slr)
y_pred_slr = slr.predict(X_test_slr)

slr_result = {
    "Model Type": "Simple Linear Regression",
    "Feature": "Murder (murder)",
    "R2": r2_score(y_test_slr, y_pred_slr),
    "MSE": mean_squared_error(y_test_slr, y_pred_slr)
}
print(json.dumps(slr_result, indent=2))


# --- 4. Multiple Linear Regression (from notebook cell 7) ---
print("\n--- Running Multiple Linear Regression (MLR) ---")
X_train_mlr, X_test_mlr, y_train_mlr, y_test_mlr = train_test_split(X, y, test_size=0.2, random_state=42)

mlr = LinearRegression()
mlr.fit(X_train_mlr, y_train_mlr)
y_pred_mlr = mlr.predict(X_test_mlr)

mlr_result = {
    "Model Type": "Multiple Linear Regression",
    "R2": r2_score(y_test_mlr, y_pred_mlr),
    "MSE": mean_squared_error(y_test_mlr, y_pred_mlr),
}
print(json.dumps(mlr_result, indent=2))


# --- 5. OLS (statsmodels) (from notebook cell 8) ---
print("\n--- Running OLS (statsmodels) ---")
X_ols = sm.add_constant(X) # Add constant for intercept
ols_model = sm.OLS(y, X_ols).fit()

# Get diagnostics for Skew and Kurtosis from the residuals
jb_stat, jb_pvalue, skew, kurtosis = sm_stattools.jarque_bera(ols_model.resid)

ols_summary_result = {
    "Model Type": "OLS (statsmodels)",
    "R-squared": ols_model.rsquared,
    "Adj. R-squared": ols_model.rsquared_adj,
    "Diagnostics": {
        "Skew (from residuals)": skew,
        "Kurtosis (from residuals)": kurtosis
    },
    "P-values (Coefficients)": ols_model.pvalues.to_dict()
}

print(json.dumps(ols_summary_result, indent=2))
print("\nNote: OLS P-values > 0.05 suggest the feature is not a significant predictor.")
print("\n--- Practical 1 Complete ---")