import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

print("--- Practical 9: Non-Linear Modeling (Random Forest) ---")

# --- Load Data ---
try:
    ipc_df = pd.read_csv("Districtwise IPC crimes 2017 onwards_Sample_Data.csv")
except FileNotFoundError:
    print("Error: The file 'Districtwise IPC crimes 2017 onwards_Sample_Data.csv' was not found.")
    # Exit or handle the error as appropriate
    exit()

# --- 1. Define target (Y) and features (X) ---
y_raw = ipc_df["Other Ipc Crimes (other_ipc_crimes)"]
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
missing_cols = [col for col in selected_features if col not in ipc_df.columns]
if missing_cols:
    print(f"Error: The following feature columns were not found in the CSV: {missing_cols}")
    # Attempt to find the correct column name for 'Cruelty' if it failed
    if "Cruelty By Husband Or His Relatives (crlty_husbnd_relatives)" in missing_cols:
        if "Cruelty By Husband Or His Relatives (crlty_husb_relatives)" in ipc_df.columns:
            selected_features[4] = "Cruelty By Husband Or His Relatives (crlty_husb_relatives)"
            print("Warning: Substituted 'crlty_husb_relatives' column name.")
        else:
            print("Could not find a valid 'Cruelty' column. Exiting.")
            exit()
    else:
         exit()
         
# Re-run check
missing_cols = [col for col in selected_features if col not in ipc_df.columns]
if missing_cols:
     print(f"Error: Still missing columns: {missing_cols}")
     exit()

X_raw = ipc_df[selected_features]

# --- 2. Apply Transformations ---
# We use the same transformed data for a fair comparison with linear models
y_log = np.log1p(y_raw)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
print("\nTarget transformed (log1p) and Features scaled (StandardScaler).")

# --- 3. Split the Data ---
X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X_scaled, y_log, y_raw, test_size=0.2, random_state=42
)
print("Data split into training and testing sets (80/20).")

# --- 4. Train the RandomForestRegressor Model ---
print("\nTraining RandomForestRegressor model...")
# n_estimators=100 means we are building 100 trees
# random_state=42 ensures our results are reproducible
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

# Fit the model
rf.fit(X_train, y_train_log)

# --- 5. Evaluate the Model ---
print("Evaluating model...")

# Predict on the LOG scale
y_pred_log = rf.predict(X_test)

# Calculate R2 on the LOG scale
r2_log_scale = r2_score(y_test_log, y_pred_log)

# Reverse-transform predictions to ORIGINAL scale
y_pred_orig = np.expm1(y_pred_log)
y_pred_orig[y_pred_orig < 0] = 0 # Correct for potential negative predictions

# Calculate MSE and RMSE on the ORIGINAL scale
mse_orig_scale = mean_squared_error(y_test_raw, y_pred_orig)
rmse_orig_scale = np.sqrt(mse_orig_scale)

print("\n--- Model Evaluation Results (Random Forest) ---")
print(f"  R-squared (on log-scale): {r2_log_scale:.4f}")
print(f"  RMSE (on original scale): {rmse_orig_scale:.2f} crimes")
print("\nNote: Compare these results to Practicals 7 & 8.")
print("This model likely has the highest R2 and lowest RMSE so far.")

# --- 6. Feature Importances ---
print("\n--- Feature Importances (from Random Forest) ---")
importances = rf.feature_importances_
feature_imp_series = pd.Series(importances, index=selected_features).sort_values(ascending=False)
print(feature_imp_series.to_string())
print("\nNote: This shows which features the model found 'most important' for making predictions.")

print("\n--- Practical 9 Complete ---")